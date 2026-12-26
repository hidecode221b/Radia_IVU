#!/usr/bin/env python3
#############################################################################
# RADIA Steering (Corrector) Coil Design and Feed-Forward Tables for Undulators
# v 0.01a (2026-10-17)
#
# Designs the air-coil steering correctors at both ends of an undulator and writes their feed-forward table vs gap.
# Inputs are the outputs of the field codes (PREFIX_summary.csv of RADIA_PPMParallel32*/RADIA_HybParallel19*: I1z, I1x,
# I2z, I2x vs gap) and, optionally, the magic finger layout of RADIA_MagicFinger_c.py (OUT_layout.json), whose on-axis
# contribution is recomputed at every gap (the finger units move with the jaws).
#
# Usage:
#   python RADIA_SteeringCoils_a.py --data HybT_49_A --dev-length 980                       (undulator only)
#   python RADIA_SteeringCoils_a.py --data HybT_49_A --mf-layout <OUT>_layout.json  (undulator + magic fingers)
#   python RADIA_SteeringCoils_a.py --data PPMT_M4_49_A --dev-length 980 --coil-opt none --set-h ly=30 zc=30
#   python RADIA_SteeringCoils_a.py --write-config sc_config.json                        (coil defaults to edit)
#
# Model:
#   - Correctors (per end, at y = -+(L/2 + coil-dist + half coil length)): horizontal-kick corrector 'H' = two racetrack
#     coils above and below the beam (axis z, at z = +-zc; vertical field Bz, horizontal kick), vertical-kick corrector 'V' =
#     two racetrack coils beside the beam (axis x, at x = +-xc; horizontal field Bx, vertical kick). Radia ObjRaceTrk, air
#     coils (no iron; the interaction with the undulator poles is neglected), fixed in space (not moving with the gap).
#   - Geometry of one racetrack (mm): straight lengths la (across: x for H, y-direction... see below), inner corner radius rmin,
#     radial build t, height h; H: straight lengths [lx (x), ly (y)], V: [ly (y), lz (z)]. Ampere-turns per coil NI = J*t*h.
#   - Response (per ampere-turn of each coil of a pair): on-axis first integral I1 = int B dy (FldInt, infinite line) and
#     centre-referenced second integral I2c = -int y B dy (numerically on a long line), and the uniformity of I1 over the
#     good-field region (|x| <= --x-gfr and |z| <= --z-gfr).
#   - Feed-forward: per gap, the upstream and downstream ampere-turns (NIu, NId) solve, for each plane,
#         [I1u I1d; I2u I2d] (NIu, NId)^T = -(I1_tot, I2_tot)^T     (exact cancellation of I1 and I2 on axis)
#     with I1_tot, I2_tot = undulator (+ magic fingers). Currents I = NI/N for N turns (--turns or from the wire, --wire).
#   - Design (--coil-opt compact, default; or power): bounded Nelder-Mead over the coil geometry (lx, ly, rmin, t, h, zc for H;
#     ly, lz, rmin, t, h, xc for V) minimizing the copper volume (compact) or the copper power (power) at the peak ampere-turns (max over gaps x --margin, at least
#     --min-kick), with penalties for J > --jmax, uniformity worse than --uniformity, coils inside the chamber clearance
#     (zc - h/2 < --zmin, xc - h/2 < --xmin) and outer sizes above --coil-ymax / --coil-xmax / --coil-zmax.
#     Copper power of one coil: P = rho*J^2*V/f (V = mean turn length * t * h, fill factor f, rho = 1.72e-8 Ohm.m).
#
# Outputs (OUT = --out, default PREFIX_SC):
#   OUT_design.json       - coil geometry, ampere-turns, J, power, turns, current, voltage, uniformity, response
#   OUT_feedforward.csv   - per gap (fine grid --ff-step): required I1, I2 (undulator, fingers, total) per plane,
#                           NI and currents of H-up, H-down, V-up, V-down, kicks [urad]
#   OUT_feedforward_at_data.csv - the same at the gaps of the data (no interpolation)
#   OUT_report.png        - integrals vs gap, feed-forward currents, coil field profile and uniformity
#############################################################################

from __future__ import print_function
import argparse, copy, csv, json, os, sys, time
from math import pi, sqrt
import numpy as np
#Radia module: installed (pip install radia), on PYTHONPATH, or found through RADIA_PATH or the current folder (radia-id-template)
for _rp in (os.environ.get('RADIA_PATH'), os.getcwd()):
    if(_rp and os.path.isdir(_rp) and _rp not in sys.path): sys.path.append(_rp)

RHO_CU = 1.72e-5 #copper resistivity [Ohm.mm]

DEFAULT_CONFIG = {
    'H': {'lx': 60., 'ly': 20., 'rmin': 5., 't': 10., 'h': 10., 'zc': 25.}, #horizontal-kick corrector (field Bz), coils at z = +-zc
    'V': {'ly': 20., 'lz': 30., 'rmin': 5., 't': 10., 'h': 10., 'xc': 45.}, #vertical-kick corrector (field Bx), coils at x = +-xc
    'nseg': 6,           #segments of the racetrack corners
    'jmax': 2.0,         #maximum current density [A/mm^2] (air or conduction cooled)
    'fill': 0.7,         #copper fill factor of the winding
    'wire': 1.0,         #copper cross-section of one turn [mm^2] (sets the turns: N = fill*t*h/wire)
    'turns': 0,          #number of turns per coil (0: from the wire)
    'zmin': 15.,         #H coils: minimum distance of the coil surface from the beam axis in z (chamber + clearance) [mm]
    'xmin': 35.,         #V coils: minimum distance of the coil surface from the beam axis in x [mm]
    'coil_ymax': 120.,   #maximum outer length of a coil along the beam [mm]
    'coil_xmax': 200.,   #maximum outer size across the beam (H: x; V: thickness check) [mm]
    'coil_zmax': 150.,   #V coils: maximum outer size in z [mm]
    'x_gfr': 10., 'z_gfr': 3.,   #good-field region of the corrector [mm]
    'uniformity': 0.01,  #allowed relative deviation of I1 over the good-field region
    'margin': 1.5,       #design margin on the peak ampere-turns
    'min_kick': 0.3,     #minimum design strength per corrector [T.mm] (also if the data need less)
}
H_VARS = [('lx', 10., 250.), ('ly', 5., 150.), ('rmin', 2., 30.), ('t', 2., 40.), ('h', 2., 40.), ('zc', 5., 120.)]
V_VARS = [('ly', 5., 150.), ('lz', 10., 250.), ('rmin', 2., 30.), ('t', 2., 40.), ('h', 2., 40.), ('xc', 10., 150.)]

def deep_update(_d, _u):
    for k, v in _u.items():
        if(isinstance(v, dict) and isinstance(_d.get(k), dict)): deep_update(_d[k], v)
        else: _d[k] = v

#*********************************Inputs
def read_csv(_fn):
    with open(_fn) as f:
        r = list(csv.reader(f))
    return r[0], r[1:]

def num(_s):
    try: return float(_s)
    except Exception: return None

def load_undulator(_prefix, _select):
    """Gap list and on-axis integrals (I1z, I1x [T.mm], I2z, I2x [T.mm^2], centre-referenced) from PREFIX_summary.csv."""
    fn = _prefix + '_summary.csv'
    if(not os.path.exists(fn)): raise IOError('file not found: %s (run a field code version >= d first)' % fn)
    hdr, rows = read_csv(fn)
    for s in _select or []: #e.g. magBr=1.24 for a dimension scan
        k, v = s.split('=')
        if(k not in hdr): raise ValueError('column %s not in %s' % (k, fn))
        rows = [r for r in rows if num(r[hdr.index(k)]) is not None and abs(num(r[hdr.index(k)]) - float(v)) < 1.e-9]
    col = lambda name: [num(r[hdr.index(name)]) if name in hdr else 0. for r in rows]
    g = np.array(col('gap_mm'))
    if(len(set(g.tolist())) != len(g)): raise ValueError('several rows per gap in %s (dimension scan?): choose one with --select NAME=VALUE' % fn)
    o = np.argsort(g)
    out = {'gap':g[o]}
    for k, name in [('I1z', 'I1z_Tmm'), ('I1x', 'I1x_Tmm'), ('I2z', 'I2z_centre_Tmm2'), ('I2x', 'I2x_centre_Tmm2')]:
        out[k] = np.nan_to_num(np.array([v if v is not None else 0. for v in col(name)])[o])
    out['file'] = fn
    return out

def load_mf_module():
    here = os.path.dirname(os.path.abspath(__file__))
    fn = os.path.join(here, 'RADIA_MagicFinger_d.py')    # template: d (build_slots, slot_key, AXES identical to c)
    import importlib.util
    spec = importlib.util.spec_from_file_location('mf_c', fn); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def fingers_vs_gap(_layout, _gaps, _L):
    """On-axis I1z, I1x [T.mm] and I2z, I2x [T.mm^2] of the magic finger layout at every gap (Radia, magnets only,
    superposition as in RADIA_MagicFinger_c; the finger units move with the jaws: positions from build_slots(gap))."""
    import radia as rad
    mf = load_mf_module()
    lay = json.load(open(_layout)); cfg = lay['config']; L = _L or lay.get('device_length_mm')
    m = cfg['magnet']; res = {k:[] for k in ['I1z', 'I1x', 'I2z', 'I2x']}
    for g in _gaps:
        slots = mf.build_slots(cfg, g, L); idx = {mf.slot_key(s):s for s in slots}
        I = np.zeros(4)
        for mg in lay['magnets']:
            s = idx.get((mg['end'], mg['jaw'], mg['ix'], mg['iy'], mg['iz']))
            if(s is None): raise ValueError('finger slot %s not in the grid of the layout config' % mg)
            rad.UtiDelAll()
            M = [0., 0., 0.]; M[mf.AXES[mg['orient'][1]]] = (1. if mg['orient'][0] == '+' else -1.)*m['Br']
            if(m['shape'] == 'box'): o = rad.ObjRecMag([s['x'], s['y'], s['z']], list(m['box']), M)
            else: o = rad.ObjCylMag([s['x'], s['y'], s['z']], m['diameter']/2., m['height'], int(m['nseg']), m['axis'], M)
            i1z = rad.FldInt(o, 'inf', 'ibz', [0, -1, 0], [0, 1, 0]); i1x = rad.FldInt(o, 'inf', 'ibx', [0, -1, 0], [0, 1, 0])
            I += [i1z, i1x, -s['y']*i1z, -s['y']*i1x] #thin magnet: I2c = -y_c*I1 (as the magic finger code)
        for k, v in zip(['I1z', 'I1x', 'I2z', 'I2x'], I): res[k].append(float(v))
    return {k:np.array(v) for k, v in res.items()}, L, lay

#*********************************Coils
def coil_y_extent(_c, _kind):
    """Outer length of a coil along the beam [mm]."""
    return _c['ly'] + 2.*(_c['rmin'] + _c['t'])

def build_pair(_kind, _c, _yc, _J, _nseg):
    """One corrector = a pair of racetrack coils at y = _yc (current density _J [A/mm^2] in both, same sense)."""
    import radia as rad
    R = [_c['rmin'], _c['rmin'] + _c['t']]
    if(_kind == 'H'):
        a = rad.ObjRaceTrk([0., _yc, _c['zc']], R, [_c['lx'], _c['ly']], _c['h'], _nseg, _J, 'man', 'z')
        b = rad.ObjRaceTrk([0., _yc, -_c['zc']], R, [_c['lx'], _c['ly']], _c['h'], _nseg, _J, 'man', 'z')
    else:
        a = rad.ObjRaceTrk([_c['xc'], _yc, 0.], R, [_c['ly'], _c['lz']], _c['h'], _nseg, _J, 'man', 'x')
        b = rad.ObjRaceTrk([-_c['xc'], _yc, 0.], R, [_c['ly'], _c['lz']], _c['h'], _nseg, _J, 'man', 'x')
    return rad.ObjCnt([a, b])

def coil_response(_kind, _c, _yc, _cfg, _profile=False):
    """Per ampere-turn (of each coil of the pair): on-axis I1 [T.mm/At], I2c [T.mm^2/At] and the relative non-uniformity of I1
    over the good-field region; with _profile also B(y) on axis and I1(x), I1(z) [T.mm/At]."""
    import radia as rad
    rad.UtiDelAll()
    NI = _c['t']*_c['h'] #ampere-turns per coil at J = 1 A/mm^2
    o = build_pair(_kind, _c, _yc, 1., int(_cfg['nseg']))
    comp = 'ibz' if _kind == 'H' else 'ibx'
    I1 = rad.FldInt(o, 'inf', comp, [0, -1, 0], [0, 1, 0])/NI
    ys = np.linspace(_yc - 2000., _yc + 2000., 8001)
    B = np.array(rad.Fld(o, 'bz' if _kind == 'H' else 'bx', [[0., float(y), 0.] for y in ys]))/NI
    I2 = -float(np.trapezoid(ys*B, ys))
    xs = np.linspace(-_cfg['x_gfr'], _cfg['x_gfr'], 9); zs = np.linspace(-_cfg['z_gfr'], _cfg['z_gfr'], 5)
    Ix = np.array([rad.FldInt(o, 'inf', comp, [x, -1, 0], [x, 1, 0]) for x in xs])/NI
    Iz = np.array([rad.FldInt(o, 'inf', comp, [0, -1, z], [0, 1, z]) for z in zs])/NI
    dev = float(max(np.max(np.abs(Ix/I1 - 1.)), np.max(np.abs(Iz/I1 - 1.)))) if abs(I1) > 0 else 1.
    r = {'I1':I1, 'I2':I2, 'dev':dev}
    if(_profile): r.update(y=ys.tolist(), B=B.tolist(), x=xs.tolist(), Ix=Ix.tolist(), z=zs.tolist(), Iz=Iz.tolist())
    return r

def coil_power(_c, _NI, _cfg):
    """Copper power [W], current density [A/mm^2], turns, current [A], resistance [Ohm], voltage [V] of one coil at _NI."""
    A = _c['t']*_c['h']; J = abs(_NI)/A
    lmean = 2.*(_c['lx'] if 'lx' in _c else _c['lz']) + 2.*_c['ly'] + 2.*pi*(_c['rmin'] + 0.5*_c['t'])
    P = RHO_CU*J**2*lmean*A/_cfg['fill']
    N = int(_cfg['turns']) if _cfg['turns'] > 0 else max(1, int(_cfg['fill']*A/_cfg['wire']))
    awire = _cfg['fill']*A/N; R = RHO_CU*N*lmean/awire; I = abs(_NI)/N
    return {'P':P, 'J':J, 'N':N, 'I':I, 'R':R, 'U':I*R, 'lmean':lmean, 'awire':awire}

def coil_positions(_L, _kind, _c, _cfg, _dist):
    """Centres of the upstream and downstream correctors: y = -+(L/2 + dist + half coil length)."""
    y = 0.5*_L + _dist + 0.5*coil_y_extent(_c, _kind)
    return -y, y

def solve_ff(_I1, _I2, _ru, _rd):
    """Ampere-turns (NIu, NId) per gap cancelling I1 and I2 on axis: [[I1u, I1d], [I2u, I2d]] NI = -(I1, I2)."""
    A = np.array([[_ru['I1'], _rd['I1']], [_ru['I2'], _rd['I2']]])
    if(abs(np.linalg.det(A)) < 1.e-30): raise ValueError('singular corrector matrix (coils at the same y?)')
    sol = np.linalg.solve(A, -np.vstack([_I1, _I2]))
    return sol[0], sol[1]

def design_eval(_kind, _c, _need, _L, _cfg, _dist, _obj='compact'):
    """Objective of the coil design for the design ampere-turns, plus penalties: 'power' = copper power of the 4 coils (2 per end) [W];
    'compact' = copper volume of the 4 coils [cm^3] (J then rises to the --jmax limit)."""
    yu, yd = coil_positions(_L, _kind, _c, _cfg, _dist)
    ru = coil_response(_kind, _c, yu, _cfg); rd = coil_response(_kind, _c, yd, _cfg)
    NIu, NId = solve_ff(_need['I1'], _need['I2'], ru, rd)
    NIpk = max(np.max(np.abs(NIu)), np.max(np.abs(NId)))*_cfg['margin']
    NIpk = max(NIpk, _cfg['min_kick']/max(abs(ru['I1']), 1.e-30)) #at least min_kick on its own
    pw = coil_power(_c, NIpk, _cfg)
    pen = 0.
    if(pw['J'] > _cfg['jmax']): pen += (pw['J']/_cfg['jmax'] - 1.)**2
    if(ru['dev'] > _cfg['uniformity']): pen += (ru['dev']/_cfg['uniformity'] - 1.)**2
    if(coil_y_extent(_c, _kind) > _cfg['coil_ymax']): pen += (coil_y_extent(_c, _kind)/_cfg['coil_ymax'] - 1.)**2
    if(_kind == 'H'):
        if(_c['zc'] - 0.5*_c['h'] < _cfg['zmin']): pen += ((_cfg['zmin'] - _c['zc'] + 0.5*_c['h'])/_cfg['zmin'])**2*10.
        wx = _c['lx'] + 2.*(_c['rmin'] + _c['t'])
        if(wx > _cfg['coil_xmax']): pen += (wx/_cfg['coil_xmax'] - 1.)**2
    else:
        if(_c['xc'] - 0.5*_c['h'] < _cfg['xmin']): pen += ((_cfg['xmin'] - _c['xc'] + 0.5*_c['h'])/_cfg['xmin'])**2*10.
        hz = _c['lz'] + 2.*(_c['rmin'] + _c['t'])
        if(hz > _cfg['coil_zmax']): pen += (hz/_cfg['coil_zmax'] - 1.)**2
    vol = 4.*pw['lmean']*_c['t']*_c['h']*_cfg['fill']*1.e-3 #copper volume of the 4 coils [cm^3]
    pw['Vcu_cm3'] = vol/4.; pw['mass_kg'] = 8.96e-3*vol/4. #per coil
    f = (4.*pw['P'] if _obj == 'power' else vol)
    return f*(1. + 1.e3*pen), {'ru':ru, 'rd':rd, 'NIu':NIu, 'NId':NId, 'NIpk':NIpk, 'pw':pw, 'pen':pen}

def nelder_mead(_f, _x0, _lo, _hi, _maxeval=200, _tol=1.e-5):
    """Bounded Nelder-Mead on normalized variables (as in the field codes)."""
    lo = np.array(_lo, dtype=float); hi = np.array(_hi, dtype=float); n = len(lo)
    toX = lambda u: lo + np.clip(u, 0., 1.)*(hi - lo)
    hist = []
    def F(u):
        v = float(_f(toX(u))); hist.append(v); return v
    u0 = np.clip((np.array(_x0, dtype=float) - lo)/(hi - lo), 0., 1.)
    S = [u0] + [u0 + np.eye(n)[i]*(0.2 if u0[i] + 0.2 <= 1. else -0.2) for i in range(n)]
    fs = [F(u) for u in S]
    while(len(hist) < _maxeval):
        o = np.argsort(fs); S = [S[i] for i in o]; fs = [fs[i] for i in o]
        if(abs(fs[-1] - fs[0]) <= _tol*max(abs(fs[0]), 1.e-12) and max(np.max(np.abs(u - S[0])) for u in S) < 1.e-3): break
        c = np.mean(S[:-1], axis=0)
        ur = np.clip(2.*c - S[-1], 0., 1.); fr = F(ur)
        if(fr < fs[0]):
            ue = np.clip(3.*c - 2.*S[-1], 0., 1.); fe = F(ue)
            S[-1], fs[-1] = (ue, fe) if fe < fr else (ur, fr)
        elif(fr < fs[-2]): S[-1], fs[-1] = ur, fr
        else:
            uc = np.clip(c + 0.5*(S[-1] - c), 0., 1.); fc = F(uc)
            if(fc < fs[-1]): S[-1], fs[-1] = uc, fc
            else:
                for i in range(1, len(S)): S[i] = S[0] + 0.5*(S[i] - S[0]); fs[i] = F(S[i])
    k = int(np.argmin(fs))
    return toX(S[k]), fs[k], len(hist)

def design_coil(_kind, _cfg, _need, _L, _dist, _opt, _maxeval):
    vars_ = H_VARS if _kind == 'H' else V_VARS
    c0 = dict(_cfg[_kind])
    if(_opt == 'none'):
        f, info = design_eval(_kind, c0, _need, _L, _cfg, _dist); return c0, f, info, 0 #(objective irrelevant)
    names = [v[0] for v in vars_]; lo = [v[1] for v in vars_]; hi = [v[2] for v in vars_]
    def obj(x):
        c = dict(c0); c.update({n:float(v) for n, v in zip(names, x)})
        return design_eval(_kind, c, _need, _L, _cfg, _dist, _opt)[0]
    x, f, ne = nelder_mead(obj, [c0[n] for n in names], lo, hi, _maxeval)
    c = dict(c0); c.update({n:float(v) for n, v in zip(names, x)})
    f, info = design_eval(_kind, c, _need, _L, _cfg, _dist, _opt)
    return c, f, info, ne

#*********************************Feed-forward table
def interp(_g, _v, _gq, _how):
    if(_how == 'pchip' and len(_g) >= 3):
        try:
            from scipy.interpolate import PchipInterpolator
            return PchipInterpolator(_g, _v, extrapolate=False)(_gq)
        except Exception: pass
    return np.interp(_gq, _g, _v)

def main():
    p = argparse.ArgumentParser(description='Steering coil design and feed-forward tables from the undulator (and magic finger) field integrals.')
    p.add_argument('--data', help='field-code prefix (PREFIX_summary.csv with I1z, I1x, I2z, I2x vs gap)')
    p.add_argument('--select', nargs='+', metavar='NAME=VALUE', help='choose one value of a dimension scan in the summary (e.g. magBr=1.24)')
    p.add_argument('--mf-layout', help='magic finger layout (OUT_layout.json of RADIA_MagicFinger_c.py), recomputed at every gap')
    p.add_argument('--dev-length', type=float, default=None, help='magnetic length L of the undulator [mm] (default: from the finger layout)')
    p.add_argument('--per', type=float, default=None); p.add_argument('--nper', type=int, default=None)
    p.add_argument('--coil-dist', type=float, default=50., help='distance between the undulator end (y = L/2) and the corrector [mm] (default 50)')
    p.add_argument('--planes', nargs='+', choices=['H', 'V'], default=['H', 'V'], help='correctors to design: H (horizontal kick, Bz), V (vertical kick, Bx)')
    p.add_argument('--coil-opt', choices=['compact', 'power', 'none'], default='compact', help='optimize the coil geometry: compact = smallest copper volume within --set jmax (default), power = smallest power, none = use the config as is')
    p.add_argument('--maxeval', type=int, default=600, help='Nelder-Mead evaluations per corrector (default 600; demanding cases need 600-800)')
    p.add_argument('--config', help='JSON configuration (coil geometry, limits); see --write-config')
    p.add_argument('--write-config', metavar='FILE', help='write the default configuration and exit')
    p.add_argument('--set-h', nargs='+', metavar='KEY=VALUE', help='H corrector geometry, e.g. lx=80 ly=30 zc=30')
    p.add_argument('--set-v', nargs='+', metavar='KEY=VALUE', help='V corrector geometry, e.g. lz=40 xc=50')
    p.add_argument('--set', nargs='+', metavar='KEY=VALUE', help='limits and settings, e.g. jmax=1.5 zmin=12 uniformity=0.005 margin=2')
    p.add_argument('--ff-step', type=float, default=0.1, help='gap step of the feed-forward table [mm] (default 0.1)')
    p.add_argument('--ff-interp', choices=['pchip', 'linear'], default='pchip', help='interpolation between the data gaps (default pchip; linear without SciPy)')
    p.add_argument('--energy', type=float, default=3.0, help='electron energy [GeV] for the kick angles (default 3)')
    p.add_argument('--out', default=None, help='output prefix (default PREFIX_SC)')
    p.add_argument('--no-plot', action='store_true', help='do not open the plot window (PNG still saved)')
    a = p.parse_args()

    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if(a.write_config):
        json.dump(cfg, open(a.write_config, 'w'), indent=1); print('Default configuration written to', a.write_config); return
    if(not a.data): p.error('--data is required')
    if(a.config): deep_update(cfg, json.load(open(a.config)))
    for key, sets in [('H', a.set_h), ('V', a.set_v), (None, a.set)]:
        for s in sets or []:
            k, v = s.split('='); tgt = cfg[key] if key else cfg
            if(k not in tgt): raise SystemExit('unknown key %s (choose from %s)' % (k, ', '.join(tgt)))
            tgt[k] = float(v)

    U = load_undulator(a.data, a.select)
    gaps = U['gap']
    L = a.dev_length or ((a.per*a.nper) if (a.per and a.nper) else None)
    F = None; lay = None
    if(a.mf_layout):
        F, L, lay = fingers_vs_gap(a.mf_layout, gaps, L)
    if(not L): raise SystemExit('give the undulator length: --dev-length L (or --per and --nper, or --mf-layout)')
    Brho = 3.33564*a.energy
    out = a.out or a.data + '_SC'
    print('Steering coil design (RADIA_SteeringCoils_a v0.01a)')
    print('Undulator data: %s, %d gaps %.4g..%.4g mm; L = %g mm%s' % (U['file'], len(gaps), gaps[0], gaps[-1], L,
          ('; magic fingers: %s (%d magnets, recomputed at every gap)' % (a.mf_layout, len(lay['magnets']))) if lay else ''))

    tot = {k:U[k] + (F[k] if F else 0.) for k in ['I1z', 'I1x', 'I2z', 'I2x']}
    print('')
    print('%7s %10s %10s %10s %10s | %10s %10s %10s %10s   (I1 [T.mm], I2 [T.mm^2], on axis, before the correctors)' %
          ('gap[mm]', 'I1z_und', 'I1z_mf', 'I2z_und', 'I2z_mf', 'I1z_tot', 'I2z_tot', 'I1x_tot', 'I2x_tot'))
    for i, g in enumerate(gaps):
        print('%7.2f %10.4g %10.4g %10.4g %10.4g | %10.4g %10.4g %10.4g %10.4g' % (g, U['I1z'][i], F['I1z'][i] if F else 0., U['I2z'][i], F['I2z'][i] if F else 0.,
              tot['I1z'][i], tot['I2z'][i], tot['I1x'][i], tot['I2x'][i]))

    need = {'H':{'I1':tot['I1z'], 'I2':tot['I2z']}, 'V':{'I1':tot['I1x'], 'I2':tot['I2x']}}
    designs = {}
    for kind in a.planes:
        t0 = time.time()
        c, f, info, ne = design_coil(kind, cfg, need[kind], L, a.coil_dist, a.coil_opt, a.maxeval)
        yu, yd = coil_positions(L, kind, c, cfg, a.coil_dist)
        prof = coil_response(kind, c, yd, cfg, True)
        designs[kind] = {'geometry':c, 'y_up':yu, 'y_down':yd, 'response':{k:info['ru'][k] for k in ['I1', 'I2', 'dev']},
                         'response_down':{k:info['rd'][k] for k in ['I1', 'I2', 'dev']}, 'NI_design':info['NIpk'], 'power':info['pw'],
                         'penalty':info['pen'], 'objective':f, 'evaluations':ne, 'time':time.time() - t0, 'profile':prof}
        pw = info['pw']
        print('')
        print('%s corrector (%s kick, field %s): %s geometry after %d evaluations (%.1f s)%s' % (kind, 'horizontal' if kind == 'H' else 'vertical',
              'Bz' if kind == 'H' else 'Bx', 'optimized' if a.coil_opt != 'none' else 'given', ne, time.time() - t0,
              '' if info['pen'] < 1.e-4 else '  WARNING: constraints violated (penalty %.3g; see the limits below)' % info['pen']))
        print('  coils at y = %.1f / %.1f mm; %s' % (yu, yd, ', '.join('%s = %.4g mm' % kv for kv in c.items())))
        print('  outer size: %.4g (y) x %.4g mm; inner aperture to the axis: %.4g mm (limit %.4g)' % (
              coil_y_extent(c, kind), (c['lx'] if kind == 'H' else c['lz']) + 2.*(c['rmin'] + c['t']),
              (c['zc'] - 0.5*c['h']) if kind == 'H' else (c['xc'] - 0.5*c['h']), cfg['zmin'] if kind == 'H' else cfg['xmin']))
        print('  response per ampere-turn and coil: I1 = %.4g T.mm/At, I2c = %.4g T.mm^2/At (downstream); I1 non-uniformity %.3g %% over |x| <= %g, |z| <= %g mm'
              % (info['rd']['I1'], info['rd']['I2'], 100.*info['ru']['dev'], cfg['x_gfr'], cfg['z_gfr']))
        print('  design: NI = %.4g At per coil (max over gaps x %.3g margin, >= %.3g T.mm), J = %.3g A/mm^2 (limit %.3g), %d turns of %.3g mm^2, '
              'I = %.4g A, R = %.3g Ohm, U = %.3g V, P = %.4g W per coil, %.4g W for the 4 coils; copper %.4g cm^3 = %.3g kg per coil'
              % (info['NIpk'], cfg['margin'], cfg['min_kick'], pw['J'], cfg['jmax'], pw['N'], pw['awire'], pw['I'], pw['R'], pw['U'], pw['P'], 4.*pw['P'], pw['Vcu_cm3'], pw['mass_kg']))
        print('  strength at the design current: %.4g T.mm per corrector = %.4g urad at %g GeV' % (info['NIpk']*abs(info['rd']['I1']), 1.e3*info['NIpk']*abs(info['rd']['I1'])/Brho, a.energy))

    #Feed-forward tables
    gq = np.round(np.arange(gaps[0], gaps[-1] + 0.5*a.ff_step, a.ff_step), 6)
    def table(_g, _src):
        cols = {'gap_mm':_g}
        for k in ['I1z', 'I2z', 'I1x', 'I2x']:
            cols[k + '_und'] = _src(U[k]); cols[k + '_mf'] = _src(F[k]) if F else np.zeros(len(_g)); cols[k + '_tot'] = cols[k + '_und'] + cols[k + '_mf']
        for kind in a.planes:
            d = designs[kind]; pw = d['power']
            I1, I2 = (cols['I1z_tot'], cols['I2z_tot']) if kind == 'H' else (cols['I1x_tot'], cols['I2x_tot'])
            NIu, NId = solve_ff(I1, I2, d['response'], d['response_down'])
            N = pw['N']
            cols[kind + '_up_NI_At'] = NIu; cols[kind + '_down_NI_At'] = NId
            cols[kind + '_up_I_A'] = NIu/N; cols[kind + '_down_I_A'] = NId/N
            sg = -1. if kind == 'H' else 1. #x' = -I1z/Brho, z' = +I1x/Brho
            cols[kind + '_up_kick_urad'] = sg*1.e3*NIu*d['response']['I1']/Brho; cols[kind + '_down_kick_urad'] = sg*1.e3*NId*d['response_down']['I1']/Brho
            cols[kind + '_util_pct'] = 100.*np.maximum(np.abs(NIu), np.abs(NId))/d['NI_design']
        return cols
    T = table(gq, lambda v: interp(gaps, v, gq, a.ff_interp))
    T0 = table(gaps, lambda v: np.array(v))
    for fn, tab in [(out + '_feedforward.csv', T), (out + '_feedforward_at_data.csv', T0)]:
        with open(fn, 'w', newline='') as f:
            w = csv.writer(f); keys = list(tab.keys()); w.writerow(keys)
            for i in range(len(tab['gap_mm'])): w.writerow(['%.6g' % tab[k][i] for k in keys])
    json.dump({'data':a.data, 'select':a.select, 'mf_layout':a.mf_layout, 'L_mm':L, 'coil_dist_mm':a.coil_dist, 'energy_GeV':a.energy,
               'config':cfg, 'designs':{k:{kk:vv for kk, vv in d.items() if kk != 'profile'} for k, d in designs.items()},
               'gaps':gaps.tolist()}, open(out + '_design.json', 'w'), indent=1, default=float)
    print('')
    print('Feed-forward table at the data gaps (ampere-turns per coil; currents [A] with the turns above):')
    hdr = '%7s' % 'gap[mm]' + ''.join(' %11s %11s %9s %9s' % (k + 'up[At]', k + 'down[At]', k + 'up[A]', k + 'dn[A]') for k in a.planes)
    print(hdr)
    for i, g in enumerate(gaps):
        print('%7.2f' % g + ''.join(' %11.4g %11.4g %9.4g %9.4g' % (T0[k + '_up_NI_At'][i], T0[k + '_down_NI_At'][i], T0[k + '_up_I_A'][i], T0[k + '_down_I_A'][i]) for k in a.planes))
    print('Saved: %s_design.json, %s_feedforward.csv (step %g mm, %s), %s_feedforward_at_data.csv' % (out, out, a.ff_step, a.ff_interp, out))

    #Plots
    import matplotlib
    if(a.no_plot): matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    for k, c_, lab in [('I1z', 'C0', 'I1z'), ('I1x', 'C1', 'I1x')]:
        ax[0, 0].plot(gaps, U[k], 'o-', color=c_, label=lab + ' undulator')
        if(F): ax[0, 0].plot(gaps, F[k], 's--', color=c_, label=lab + ' magic fingers'); ax[0, 0].plot(gaps, tot[k], '^:', color=c_, label=lab + ' total')
    ax[0, 0].set_xlabel('gap [mm]'); ax[0, 0].set_ylabel('I1 [T.mm]'); ax[0, 0].set_title('First integrals on axis (before correction)'); ax[0, 0].legend(fontsize=7)
    for k, c_, lab in [('I2z', 'C0', 'I2z'), ('I2x', 'C1', 'I2x')]:
        ax[0, 1].plot(gaps, U[k], 'o-', color=c_, label=lab + ' undulator')
        if(F): ax[0, 1].plot(gaps, F[k], 's--', color=c_, label=lab + ' magic fingers'); ax[0, 1].plot(gaps, tot[k], '^:', color=c_, label=lab + ' total')
    ax[0, 1].set_xlabel('gap [mm]'); ax[0, 1].set_ylabel('I2c [T.mm^2]'); ax[0, 1].set_title('Second integrals on axis (centre-referenced)'); ax[0, 1].legend(fontsize=7)
    for kind, c_ in [('H', 'C0'), ('V', 'C1')]:
        if(kind not in a.planes): continue
        ax[0, 2].plot(T['gap_mm'], T[kind + '_up_I_A'], '-', color=c_, label=kind + ' upstream')
        ax[0, 2].plot(T['gap_mm'], T[kind + '_down_I_A'], '--', color=c_, label=kind + ' downstream')
        ax[0, 2].plot(gaps, T0[kind + '_up_I_A'], 'o', color=c_, ms=4); ax[0, 2].plot(gaps, T0[kind + '_down_I_A'], 's', color=c_, ms=4)
    ax[0, 2].set_xlabel('gap [mm]'); ax[0, 2].set_ylabel('current [A]'); ax[0, 2].set_title('Feed-forward currents (lines: table, markers: data gaps)'); ax[0, 2].legend(fontsize=7)
    for kind, c_ in [('H', 'C0'), ('V', 'C1')]:
        if(kind not in a.planes): continue
        pr = designs[kind]['profile']; NI = designs[kind]['NI_design']
        ax[1, 0].plot(np.array(pr['y']) - designs[kind]['y_down'], np.array(pr['B'])*NI, color=c_, label='%s (B%s) at the design NI = %.0f At' % (kind, 'z' if kind == 'H' else 'x', NI))
        ax[1, 1].plot(pr['x'], 100.*(np.array(pr['Ix'])/designs[kind]['response_down']['I1'] - 1.), 'o-', color=c_, label=kind + ' vs x')
        ax[1, 1].plot(pr['z'], 100.*(np.array(pr['Iz'])/designs[kind]['response_down']['I1'] - 1.), 's--', color=c_, label=kind + ' vs z')
        ax[1, 2].plot(T['gap_mm'], T[kind + '_util_pct'], color=c_, label=kind)
    ax[1, 0].set_xlim(-150, 150); ax[1, 0].set_xlabel('y - y_coil [mm]'); ax[1, 0].set_ylabel('B [T]'); ax[1, 0].set_title('Corrector field on axis'); ax[1, 0].legend(fontsize=7)
    ax[1, 1].set_xlabel('x or z [mm]'); ax[1, 1].set_ylabel('I1 / I1(0) - 1 [%]'); ax[1, 1].set_title('Corrector field integral uniformity'); ax[1, 1].legend(fontsize=7)
    ax[1, 2].set_xlabel('gap [mm]'); ax[1, 2].set_ylabel('[%]'); ax[1, 2].set_title('Use of the design ampere-turns'); ax[1, 2].legend(fontsize=7)
    for b in ax.flat: b.grid(alpha=0.3)
    fig.suptitle('Steering coils for %s (L = %g mm, correctors %g mm from the ends)%s' % (a.data, L, a.coil_dist, ', with magic fingers' if F else ''))
    fig.tight_layout(); fig.savefig(out + '_report.png', dpi=120)
    print('Plot: %s_report.png' % out)
    if(not a.no_plot): plt.show()

if __name__ == '__main__':
    main()
