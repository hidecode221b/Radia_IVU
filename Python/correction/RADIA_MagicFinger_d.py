#!/usr/bin/env python3
#############################################################################
# RADIA Magic Finger Compensation of Undulator Field Integrals
# v 0.04d (2026-11-08; from RADIA_MagicFinger_c.py v 0.03c: deterministic MILP stop by a branch-and-bound node limit
#          (--milp-nodes / optimizer 'milp_nodes') so that the layout does not depend on the computer speed; the MILP
#          result line reports the dual bound, the relative optimality gap and the node count)
# v 0.03c (2026-10-11; from RADIA_MagicFinger_b.py v 0.02b: symmetry-constrained magnet groups and a mixed-integer (MILP)
#          solver for a balanced, symmetric compensation with up/down magnets)
#
# Compensates the first (and on-axis second) field integrals of an undulator, imported from the output files of
# the field simulation codes (RADIA_PPMParallel32{c..f}_mpi4py.py, RADIA_HybParallel19{c..f}_mpi4py.py), with small
# permanent "magic finger" magnets placed in finger units upstream and downstream of the upper and lower arrays.
# The compensation works on the MULTIPOLE COMPONENTS of the integrated field (normal B_n and skew A_n, n = 1..4,
# at the reference radius r0 of the dataset), not on the field integral profile itself.
#
# Usage:
#   python RADIA_MagicFinger_d.py --list                                  (datasets and cases found here)
#   python RADIA_MagicFinger_d.py --data PPMT_M4_49_A --case g5           (automatic compensation)
#   python RADIA_MagicFinger_d.py --data PPMT_M4_49_A --gap 10 --mode manual --layout my_layout.json
#   python RADIA_MagicFinger_d.py --data PPMT_M4_49_A --case g5 --mode manual+auto --add "down,upper,3,0,0,+z"
#   python RADIA_MagicFinger_d.py --write-config mf_config.json          (geometry/optimizer defaults to edit)
#   python RADIA_MagicFinger_d.py --data HybT_49_A --case g7 --config mf_config.json --pair both --max-magnets 12
#
# Imported files (PREFIX = --data):
#   PREFIX_I1x.csv        x [mm] and I1z(x) [T.mm] per case                 (versions c..f; required)
#   PREFIX_I1xBx.csv      x [mm] and I1x(x) [T.mm] per case                 (d..f; else I1x(x) = 0)
#   PREFIX_multipoles.csv circle B_n, A_n at r0 [T.mm] per case             (d..f; else fitted from I1(x) within r0)
#   PREFIX_summary.csv    I2z, I2x centre-referenced [T.mm^2] per case     (I2x from d..f; else 0)
#
# Model:
#   - Finger magnets: cylinders (axis z, default) or blocks with fixed magnetization Br along +z (up) or -z (down) only
#     (version b default; transverse +-x, +-y can still be enabled with --orients but are hard to mount in a finger unit);
#     no relaxation and no interaction with the undulator arrays (they sit outside the arrays): linear superposition.
#   - Grid of each finger unit (end = up/down, jaw = upper/lower): ix (x, transverse), iy (y rows, counted away from the
#     device), iz (levels counted away from the gap; a non-magnetic spacer of thickness 'spacer' separates levels).
#     Row layout 'stagger' (version b default, brick/checkerboard pattern in x-y): even rows have nx positions at
#     x = (ix - (nx-1)/2)*px, odd rows nx-1 positions shifted by half a pitch, x = (ix - (nx-2)/2)*px; both symmetric
#     about x = 0. Row layout 'square': all rows at x = (ix - (nx-1)/2)*px.
#     Optional extra checkerboard rule: slot allowed if (ix + iy [+ iz]) % 2 == parity ('xy', 'xyz'; default 'none').
#   - Positions: y = -/+ (L/2 + dist + sy/2 + iy*py) (up/down);
#     z = +/- (gap/2 + clear + sz/2 + iz*(sz + spacer)) (upper/lower); clear = minimum distance between the main-array
#     surface and the finger magnets (cover of the unit), default 2 mm in version c (--clear).
#   - Response of each magnet (Radia, straight lines along y, infinite integrals): I1z(x), I1x(x) on the dataset x grid
#     (z = 0), and B_n + i*A_n at r0 from the circle method (32 points), the same definition as the field codes:
#       Bz + i*Bx = sum_n (B_n + i*A_n)*((x + i*z)/r0)^(n-1)  (integrated).
#     Second integral (centre-referenced, I2c = -int y*B dy) of a short finger magnet at y_c: dI2c = -y_c*dI1.
#   - Objective: minimize  sum_n [w_n^2 (B_n,tot^2 + ws^2*A_n,tot^2)] + w2^2*[(I2z,tot/L2)^2 + (I2x,tot/L2)^2]
#     (+ penalty per magnet), with L2 = distance between the upstream and downstream units (I2 scaled to T.mm).
#     Upstream and downstream magnets act on I1 with the same sign and on I2c with opposite signs, so both are corrected.
#   - Symmetric magnet GROUPS are placed instead of single magnets (version c), so that the layout keeps the symmetry of
#     the device and does not create spurious multipoles that other magnets must then cancel:
#       jaw combination (--pair): U (upper only), L (lower only), M (upper + lower, same sign: normal terms only),
#                                 A (upper + lower, opposite sign: skew terms only); 'all' = U, L, M, A
#       x symmetry (--xsym):  even - same magnet at +x and -x (only b1, b3, a1, a3: the default, matching devices whose
#                                    I1(x) is even in x); odd - opposite signs at +x and -x (b2, b4, a2, a4);
#                             both - even and odd groups; none - single positions (as versions a, b)
#       ends (--ends):        free - upstream and downstream groups independent (corrects I1 and I2);
#                             same - identical layouts at both ends (I2 unchanged); opposite - downstream = -upstream
#     Each group is placed with sign +1 or -1 (all its magnets flipped).
#   - Solver (--solver): 'milp' minimizes the weighted L1 norm of the residual vector plus a cost per magnet as a
#     mixed-integer linear program (scipy.optimize.milp / HiGHS; slot occupancy and magnet-count constraints), then the
#     result is polished for the least-squares objective by the local search; 'heuristic' uses greedy, least-squares
#     rounding and simulated annealing on the groups; 'auto' (default) runs both when SciPy is available and keeps the best.
#     All moves keep the symmetry. A warning is printed when the target has odd-in-x components that 'even' cannot correct.
#
# Outputs (OUT = --out, default PREFIX_MF_<case>):
#   OUT_layout.json  - magnet list (edit and reuse with --mode manual --layout OUT_layout.json)
#   OUT_report.csv   - multipoles and I2 before / finger / after;  OUT_I1.csv - I1z(x), I1x(x) before / finger / after
#   OUT_compensation.png - integrals and multipoles before/after with magnet locations;  OUT_layout.png - finger maps
#############################################################################

from __future__ import print_function
import argparse
import copy
import csv
import glob
import json
import os
import sys
import time
from math import pi, sqrt, cos, sin

import numpy as np
#Radia module: installed (pip install radia), on PYTHONPATH, or found through RADIA_PATH or the current folder (radia-id-template)
for _rp in (os.environ.get('RADIA_PATH'), os.getcwd()):
    if(_rp and os.path.isdir(_rp) and _rp not in sys.path): sys.path.append(_rp)

#*********************************Dataset selection (edit here or use --data / --case / --gap)
DATASET = {
    'prefix': None,   #e.g. 'PPMT_M4_49_A' or '/path/to/HybT_49_A'
    'case': None,     #e.g. 'g5' (column tag in PREFIX_I1x.csv)
    'gap': None,      #alternative to 'case': gap in mm
}

#*********************************Default configuration (dump with --write-config, load with --config)
DEFAULT_CONFIG = {
    'magnet': {
        'shape': 'cyl',          #'cyl' (cylinder, axis along 'axis') or 'box'
        'diameter': 4.0,         #cylinder diameter [mm]
        'height': 4.0,           #cylinder height [mm] (along its axis)
        'axis': 'z',             #cylinder axis: 'x', 'y' or 'z'
        'box': [4.0, 4.0, 4.0],  #block size sx, sy, sz [mm] (shape 'box')
        'Br': 1.2,               #remanence [T]
        'nseg': 16,              #polygon segments of the cylinder
    },
    'grid': {
        'nx': 7, 'px': 10.0,     #transverse positions and pitch [mm]
        'ny': 3, 'py': 10.0,     #longitudinal rows per unit and pitch [mm] (row 0 nearest to the device)
        'nz': 3,                 #levels away from the gap
        'spacer': 4.0,           #non-magnetic spacer between levels [mm] (0: stacked magnets touch)
        'clear': 2.0,            #minimum distance between the main-array surface (z = gap/2) and the finger magnets,
                                 #e.g. for the cover of the finger unit [mm] (version c default 2 mm; a, b used 0.5 mm)
        'dist': 10.0,            #distance between the array end and row 0 of the unit [mm]
        'rows': 'stagger',       #'stagger' (odd rows shifted by px/2, nx-1 positions) or 'square'
        'checker': 'none',       #extra checkerboard rule: 'xy', 'xyz' or 'none'
        'parity': 0,             #allowed slots: (ix + iy [+ iz]) % 2 == parity
        'ends': ['up', 'down'],
        'jaws': ['upper', 'lower'],
    },
    'orients': ['+z', '-z'],     #allowed magnetizations: up/down only (add '+x', '-x', '+y', '-y' with --orients if wanted)
    'device_length': None,       #magnetic length L [mm]; None: from --dev-length or --per*--nper
    'optimizer': {
        'nmax': 4,               #highest multipole order (1 dipole .. 4 octupole)
        'w_normal': [1.0, 1.0, 1.0, 1.0],   #weights of B_1..B_4 (at r0, T.mm)
        'w_skew': 1.0,           #extra factor for the skew terms A_n
        'w_I2': 1.0,             #weight of I2z, I2x (scaled by 1/L2 to T.mm)
        'w_profile': 0.0,        #optional weight of I1z(x), I1x(x) inside |x| <= x_gfr (0: multipoles only)
        'x_gfr': 10.0,           #horizontal good-field region for the profile term and the diagnostics [mm]
        'penalty': 1.e-4,        #cost per magnet [(T.mm)^2]
        'max_magnets': 16,
        'pair': 'all',           #'single', 'mirror' (same-sign upper/lower pairs: normal only), 'anti' (opposite-sign pairs:
                                 #skew only), 'both' (single + mirror) or 'all' (single + mirror + anti)
        'tol': 1.e-6,            #stop when the relative improvement is below tol
        'xsym': 'even',          #x symmetry of the groups: 'even', 'odd', 'both' or 'none'
        'ends': 'free',          #'free', 'same' or 'opposite'
        'solver': 'auto',        #'auto', 'milp' or 'heuristic'
        'milp_time': 60.,        #time limit of the MILP solver [s] (a safety limit when milp_nodes is set)
        'milp_nodes': None,      #branch-and-bound node limit of the MILP (deterministic stop; None: time limit only)
    },
}

ME_GEV = 0.51099895e-3

#*********************************Utilities
def deep_update(_d, _u):
    for k, v in _u.items():
        if(isinstance(v, dict) and isinstance(_d.get(k), dict)): deep_update(_d[k], v)
        else: _d[k] = v
    return _d

def read_csv(_fn):
    with open(_fn, newline='') as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]

def num(_s):
    try: return float(_s)
    except Exception: return None

#*********************************Dataset import
def find_datasets(_dir='.'):
    """Prefixes of datasets in _dir (files ending with _I1x.csv) and their case tags."""
    out = []
    for fn in sorted(glob.glob(os.path.join(_dir, '*_I1x.csv'))):
        prefix = fn[:-len('_I1x.csv')]
        hdr, _ = read_csv(fn)
        out.append((prefix, hdr[1:]))
    return out

def gap_of_tag(_tag):
    """'g5', 'magHeight12_g10' -> gap in mm."""
    t = _tag.split('_')[-1]
    return float(t[1:]) if t.startswith('g') else None

def fit_multipoles(_x, _Iz, _Ix, _r0, _nmax, _order=6):
    """Fallback: B_n, A_n at r0 [T.mm] from polynomial fits of I1z(x), I1x(x) within |x| <= r0 (mid-plane method)."""
    x = np.array(_x); sel = np.where(np.abs(x) <= _r0 + 1.e-9)[0]
    if(len(sel) < _nmax + 2): sel = np.argsort(np.abs(x))[:_nmax + 3] #too few points inside r0: use the nearest ones
    order = int(min(_order, len(sel) - 2))
    pz = np.polyfit(x[sel], np.array(_Iz)[sel], order)[::-1]
    px = np.polyfit(x[sel], np.array(_Ix)[sel], order)[::-1]
    B = [float(pz[k])*_r0**k if k < len(pz) else 0. for k in range(_nmax)]
    A = [float(px[k])*_r0**k if k < len(px) else 0. for k in range(_nmax)]
    return B, A

def load_dataset(_prefix, _case=None, _gap=None, _nmax=4):
    """Read one case of a field-simulation dataset. Returns a dict with x, I1z(x), I1x(x), B_n, A_n at r0, I2z, I2x."""
    fnI = _prefix + '_I1x.csv'
    if(not os.path.exists(fnI)): raise IOError('dataset file not found: %s (run a c..f field code first)' % fnI)
    hdr, rows = read_csv(fnI)
    tags = hdr[1:]
    if(_case is None and _gap is not None):
        cand = [t for t in tags if gap_of_tag(t) is not None and abs(gap_of_tag(t) - _gap) < 1.e-9]
        if(not cand): raise ValueError('gap %g not in dataset (cases: %s)' % (_gap, ', '.join(tags)))
        _case = cand[0]
    if(_case is None): _case = tags[0]
    if(_case not in tags): raise ValueError('case %s not in dataset (cases: %s)' % (_case, ', '.join(tags)))
    k = tags.index(_case)
    D = {'prefix':_prefix, 'case':_case, 'cases':tags, 'index':k, 'gap':gap_of_tag(_case), 'files':[fnI]}
    D['x'] = [float(r[0]) for r in rows]
    D['I1z_x'] = [float(r[1 + k]) for r in rows]
    fnB = _prefix + '_I1xBx.csv'
    if(os.path.exists(fnB)):
        h2, r2 = read_csv(fnB); D['I1x_x'] = [float(r[1 + h2[1:].index(_case)]) for r in r2]; D['files'].append(fnB)
    else: D['I1x_x'] = [0.]*len(D['x'])
    #Summary: I1 and I2 on axis
    D['I2z'] = 0.; D['I2x'] = 0.; D['I1z0'] = None; D['I1x0'] = None
    fnS = _prefix + '_summary.csv'
    if(os.path.exists(fnS)):
        hs, rs = read_csv(fnS); D['files'].append(fnS)
        row = rs[k] if k < len(rs) else None
        if(row is not None):
            def col(name): return num(row[hs.index(name)]) if name in hs else None
            if(col('gap_mm') is not None): D['gap'] = col('gap_mm')
            D['I2z'] = col('I2z_centre_Tmm2') or 0.; D['I2x'] = col('I2x_centre_Tmm2') or 0.
            D['I1z0'] = col('I1z_Tmm'); D['I1x0'] = col('I1x_Tmm')
    if(D['gap'] is None): raise ValueError('cannot determine the gap of case %s' % _case)
    #Multipoles: circle method from the dataset (preferred), else fit
    fnM = _prefix + '_multipoles.csv'
    D['r0'] = 0.4*D['gap']; D['mpSource'] = 'fit of I1(x) within r0 (no _multipoles.csv)'
    B = None
    if(os.path.exists(fnM)):
        hm, rm = read_csv(fnM)
        circ = [r for r in rm if r[hm.index('method')] == 'circle']
        nPerCase = len(set(int(r[hm.index('n')]) for r in circ)) or 4
        blk = circ[k*nPerCase:(k + 1)*nPerCase]
        if(blk and abs(float(blk[0][hm.index('gap_mm')]) - D['gap']) < 1.e-9):
            D['r0'] = float(blk[0][hm.index('r0_mm')])
            B = [0.]*_nmax; A = [0.]*_nmax
            for r in blk:
                n = int(r[hm.index('n')])
                if(n <= _nmax): B[n-1] = float(r[hm.index('B_n_at_r0_Tmm')]); A[n-1] = float(r[hm.index('A_n_at_r0_Tmm')])
            D['mpSource'] = 'circle method of the field code (%s)' % os.path.basename(fnM); D['files'].append(fnM)
    if(B is None): B, A = fit_multipoles(D['x'], D['I1z_x'], D['I1x_x'], D['r0'], _nmax)
    D['B'] = B; D['A'] = A
    return D

#*********************************Magic finger grid
def slot_allowed(_g, _ix, _iy, _iz):
    c = _g['checker']
    if(c == 'none'): return True
    s = _ix + _iy + (_iz if c == 'xyz' else 0)
    return (s % 2) == int(_g['parity'])

def magnet_size(_m):
    """Bounding size (sx, sy, sz) of one magnet [mm]."""
    if(_m['shape'] == 'box'): return list(_m['box'])
    d, h = _m['diameter'], _m['height']
    return {'x':[h, d, d], 'y':[d, h, d], 'z':[d, d, h]}[_m['axis']]

def build_slots(_cfg, _gap, _L):
    g = _cfg['grid']; sx, sy, sz = magnet_size(_cfg['magnet'])
    slots = []
    for end in g['ends']:
        se = -1. if end == 'up' else 1.
        for jaw in g['jaws']:
            sj = 1. if jaw == 'upper' else -1.
            for iy in range(g['ny']):
                odd = (g.get('rows', 'square') == 'stagger') and (iy % 2 == 1)
                nxr = g['nx'] - 1 if odd else g['nx']
                for ix in range(nxr):
                    for iz in range(g['nz']):
                        if(not slot_allowed(g, ix, iy, iz)): continue
                        x = (ix - (nxr - 1)/2.)*g['px']
                        y = se*(_L/2. + g['dist'] + sy/2. + iy*g['py'])
                        z = sj*(_gap/2. + g['clear'] + sz/2. + iz*(sz + g['spacer']))
                        slots.append({'end':end, 'jaw':jaw, 'ix':ix, 'iy':iy, 'iz':iz, 'x':x, 'y':y, 'z':z})
    return slots

def slot_key(_s): return (_s['end'], _s['jaw'], _s['ix'], _s['iy'], _s['iz'])

#*********************************Response library (Radia)
AXES = {'x':0, 'y':1, 'z':2}

def compute_library(_slots, _cfg, _D, _axes):
    """For every slot and magnetization axis (unit +axis, Br): I1z(x), I1x(x) on the dataset grid and B_n + i*A_n at r0."""
    import radia as rad
    m = _cfg['magnet']; nmax = _cfg['optimizer']['nmax']
    xs = _D['x']; r0 = _D['r0']; N = 32
    th = [2*pi*k/N for k in range(N)]
    nS, nA = len(_slots), len(_axes)
    Pz = np.zeros((nS, nA, len(xs))); Px = np.zeros((nS, nA, len(xs)))
    MP = np.zeros((nS, nA, nmax), dtype=complex)
    t0 = time.time()
    for i, s in enumerate(_slots):
        for j, a in enumerate(_axes):
            rad.UtiDelAll()
            M = [0., 0., 0.]; M[AXES[a]] = m['Br']
            if(m['shape'] == 'box'): obj = rad.ObjRecMag([s['x'], s['y'], s['z']], list(m['box']), M)
            else: obj = rad.ObjCylMag([s['x'], s['y'], s['z']], m['diameter']/2., m['height'], int(m['nseg']), m['axis'], M)
            Pz[i, j] = [rad.FldInt(obj, 'inf', 'ibz', [x, -1, 0], [x, 1, 0]) for x in xs]
            Px[i, j] = [rad.FldInt(obj, 'inf', 'ibx', [x, -1, 0], [x, 1, 0]) for x in xs]
            F = np.array([complex(rad.FldInt(obj, 'inf', 'ibz', [r0*cos(t), -1, r0*sin(t)], [r0*cos(t), 1, r0*sin(t)]),
                                  rad.FldInt(obj, 'inf', 'ibx', [r0*cos(t), -1, r0*sin(t)], [r0*cos(t), 1, r0*sin(t)])) for t in th])
            for n in range(nmax): MP[i, j, n] = np.mean(F*np.exp(-1j*n*np.array(th)))
    return {'Pz':Pz, 'Px':Px, 'MP':MP, 'axes':_axes, 'time':time.time() - t0}

def library_cache_name(_cfg, _D, _L):
    import hashlib
    key = json.dumps({'m':_cfg['magnet'], 'g':_cfg['grid'], 'orients':sorted(set(o[1] for o in _cfg['orients'])), 'gap':_D['gap'],
                      'r0':_D['r0'], 'x':_D['x'], 'L':_L, 'nmax':_cfg['optimizer']['nmax']}, sort_keys=True)
    return '.mf_cache_' + hashlib.md5(key.encode()).hexdigest()[:12] + '.npz'

#*********************************Objective vector
def response_vector(_mp, _y, _cfg, _L2):
    """Vector [w_n*Re, w_n*ws*Im (n = 1..nmax), w2*I2z/L2, w2*I2x/L2] of complex B_n + i*A_n at r0 and position y."""
    o = _cfg['optimizer']; nmax = o['nmax']
    w = np.array(o['w_normal'][:nmax]); ws = o['w_skew']
    I2z = -_y*_mp[0].real; I2x = -_y*_mp[0].imag  #thin magnet: dI2c = -y_c*dI1 (dipole terms on axis)
    return np.concatenate([w*_mp.real, w*ws*_mp.imag, [o['w_I2']*I2z/_L2, o['w_I2']*I2x/_L2]])

def gfr_index(_D, _cfg):
    """Indices of the dataset x grid inside the horizontal good-field region |x| <= x_gfr."""
    return [k for k, x in enumerate(_D['x']) if abs(x) <= _cfg['optimizer']['x_gfr'] + 1.e-9]

def profile_part(_Pz, _Px, _D, _cfg):
    """Optional profile term: w_profile * I1z(x_k), I1x(x_k) for |x_k| <= x_gfr, normalized by sqrt(number of points)."""
    o = _cfg['optimizer']
    if(o['w_profile'] <= 0): return np.zeros(0)
    k = gfr_index(_D, _cfg); f = o['w_profile']/sqrt(max(1, len(k)))
    return np.concatenate([f*np.asarray(_Pz)[k], f*o['w_skew']*np.asarray(_Px)[k]])

def target_vector(_D, _cfg, _L2):
    o = _cfg['optimizer']; nmax = o['nmax']
    w = np.array(o['w_normal'][:nmax]); ws = o['w_skew']
    B = np.array(_D['B'][:nmax]); A = np.array(_D['A'][:nmax])
    return np.concatenate([w*B, w*ws*A, [o['w_I2']*_D['I2z']/_L2, o['w_I2']*_D['I2x']/_L2],
                           profile_part(_D['I1z_x'], _D['I1x_x'], _D, _cfg)])

def build_vectors(_lib, _slots, _cfg, _L2, _D):
    """Full objective vectors of every slot and unit (+) magnetization axis: multipoles, I2 and the optional profile term."""
    nS, nA = _lib['MP'].shape[:2]
    VA = [[np.concatenate([response_vector(_lib['MP'][i, j], _slots[i]['y'], _cfg, _L2),
                           profile_part(_lib['Pz'][i, j], _lib['Px'][i, j], _D, _cfg)]) for j in range(nA)] for i in range(nS)]
    return np.array(VA)

ORIENT_SIGN = {'+':1., '-':-1.}
MIRROR = {'x':-1., 'y':-1., 'z':1.} #upper -> lower mirror (field parallel to the mid-plane zero): Mz kept, Mx, My flipped

def build_candidates(_slots, _lib, _cfg, _L2, _modes):
    """Candidates: single magnets and/or upper/lower mirror pairs. Each: list of (slot index, orient) and its vector."""
    idx = {slot_key(s):i for i, s in enumerate(_slots)}
    axes = _lib['axes']
    cands = []
    for i, s in enumerate(_slots):
        for o in _cfg['orients']:
            sg, a = ORIENT_SIGN[o[0]], o[1]; j = axes.index(a)
            v = sg*_lib['VA'][i, j]
            if('single' in _modes): cands.append({'mags':[(i, o)], 'v':v})
            if(s['jaw'] == 'upper' and ('mirror' in _modes or 'anti' in _modes)):
                i2 = idx.get((s['end'], 'lower') + slot_key(s)[2:])
                if(i2 is None): continue
                for kind, fac in [('mirror', 1.), ('anti', -1.)]:
                    if(kind not in _modes): continue
                    o2 = ('+' if fac*sg*MIRROR[a] > 0 else '-') + a
                    if(o2 not in _cfg['orients']): continue
                    v2 = ORIENT_SIGN[o2[0]]*_lib['VA'][i2, j]
                    cands.append({'mags':[(i, o), (i2, o2)], 'v':v + v2, 'kind':kind})
    return cands

#*********************************Optimizer
def cost(_R, _n, _pen): return float(np.dot(_R, _R)) + _pen*_n

def optimize(_t, _cands, _slots, _lib, _cfg, _L2, _fixed, _init=()):
    """Discrete optimization on the finger grid: greedy placement (best single magnet or mirror pair per step), each
    step followed by a local search over the placed groups: remove a group, or swap it for any other candidate on free
    slots (this includes flipping / re-orienting in place and moving to another slot). _fixed (manual) magnets are kept."""
    o = _cfg['optimizer']; pen = o['penalty']; nMax = o['max_magnets']
    V = np.array([c['v'] for c in _cands]) if _cands else np.zeros((0, len(_t)))
    sizes = np.array([len(c['mags']) for c in _cands])
    cslots = [[i for i, _ in c['mags']] for c in _cands]
    occupied = set(i for i, _ in _fixed)
    R = _t.copy()
    axes = _lib['axes']
    for i, ori in _fixed: R = R + ORIENT_SIGN[ori[0]]*_lib['VA'][i, axes.index(ori[1])]
    groups = []  #indices into _cands placed by the optimizer
    for g in _init: groups.append(g); R = R + V[g]
    nAuto = lambda: int(sum(sizes[g] for g in groups))
    def f_all(Rb, nBase):
        return np.sum((Rb[None, :] + V)**2, axis=1) + pen*(nBase + sizes)
    def free_mask(excl=()):
        occ = occupied.union(*[set(cslots[g]) for g in groups if g not in excl]) if groups else set(occupied)
        return np.array([not any(i in occ for i in cs) for cs in cslots])
    history = [float(np.dot(R, R)) + pen*(len(_fixed) + nAuto())]
    first = True
    while(True):
        fcur = float(np.dot(R, R)) + pen*(len(_fixed) + nAuto())
        f = f_all(R, len(_fixed) + nAuto())
        ok = free_mask() & (nAuto() + sizes <= nMax)
        if(not ok.any()): break
        f[~ok] = np.inf; b = int(np.argmin(f))
        if(not (f[b] < fcur*(1. - o['tol']))):
            if(not first or not groups): break
            b = None #an initial layout is given: run the local search once before stopping
        first = False
        if(b is not None): R = R + V[b]; groups.append(b); history.append(float(f[b]))
        #Local search: remove or swap placed groups while the objective improves
        improved = True; guard = 0
        while(improved and guard < 200):
            improved = False; guard += 1
            for g in list(groups):
                fcur = float(np.dot(R, R)) + pen*(len(_fixed) + nAuto())
                Rm = R - V[g]; nRest = len(_fixed) + nAuto() - sizes[g]
                frem = float(np.dot(Rm, Rm)) + pen*nRest
                fs = f_all(Rm, nRest)
                okS = free_mask(excl=(g,)) & (nAuto() - sizes[g] + sizes <= nMax); okS[g] = False
                fs[~okS] = np.inf; c = int(np.argmin(fs)) if okS.any() else None
                best = min([(frem, 'remove')] + ([(float(fs[c]), c)] if c is not None else []), key=lambda t: t[0])
                if(best[0] < fcur*(1. - o['tol'])):
                    groups.remove(g); R = Rm
                    if(best[1] != 'remove'): groups.append(best[1]); R = R + V[best[1]]
                    history.append(best[0]); improved = True
                    break
    placed = {i:ori for i, ori in _fixed}
    for g in groups:
        for i, ori in _cands[g]['mags']: placed[i] = ori
    return placed, R, history, list(groups)

def anneal(_t, _cands, _slots, _lib, _cfg, _L2, _fixed, _start, _iters, _seed):
    """Simulated annealing over discrete layouts (lists of candidate indices). Moves: add a free candidate, remove a group,
    swap a group for another candidate. Metropolis acceptance with a geometric temperature schedule; returns the best
    layout found (as a list of candidate indices)."""
    o = _cfg['optimizer']; pen = o['penalty']; nMax = o['max_magnets']; axes = _lib['axes']
    rng = np.random.default_rng(_seed)
    V = np.array([c['v'] for c in _cands]); sizes = np.array([len(c['mags']) for c in _cands])
    cslots = [[i for i, _ in c['mags']] for c in _cands]
    R0 = _t.copy()
    for i, ori in _fixed: R0 = R0 + ORIENT_SIGN[ori[0]]*_lib['VA'][i, axes.index(ori[1])]
    fixedSlots = set(i for i, _ in _fixed)
    cur = list(_start); occ = set(fixedSlots).union(*[set(cslots[g]) for g in cur]) if cur else set(fixedSlots)
    R = R0 + (V[cur].sum(axis=0) if cur else 0.)
    def F(Rv, groups): return float(np.dot(Rv, Rv)) + pen*(len(_fixed) + int(sum(sizes[g] for g in groups)))
    fcur = F(R, cur); best = (fcur, list(cur))
    T0 = max(fcur, 1.e-6)*0.05; T1 = T0*1.e-4
    nC = len(_cands)
    for it in range(int(_iters)):
        T = T0*(T1/T0)**(it/float(_iters))
        nAuto = int(sum(sizes[g] for g in cur))
        mv = rng.integers(3) if cur else 0
        if(mv == 0): #add
            c = int(rng.integers(nC))
            if(any(i in occ for i in cslots[c]) or nAuto + sizes[c] > nMax): continue
            Rn = R + V[c]; new = cur + [c]
        elif(mv == 1): #remove
            k = int(rng.integers(len(cur))); g = cur[k]; Rn = R - V[g]; new = cur[:k] + cur[k+1:]
        else: #swap
            k = int(rng.integers(len(cur))); g = cur[k]; c = int(rng.integers(nC))
            occ2 = occ.difference(cslots[g])
            if(any(i in occ2 for i in cslots[c]) or nAuto - sizes[g] + sizes[c] > nMax): continue
            Rn = R - V[g] + V[c]; new = cur[:k] + cur[k+1:] + [c]
        fn = F(Rn, new)
        if(fn < fcur or rng.random() < np.exp(-(fn - fcur)/T)):
            cur = new; R = Rn; fcur = fn
            occ = set(fixedSlots).union(*[set(cslots[g]) for g in cur]) if cur else set(fixedSlots)
            if(fcur < best[0]): best = (fcur, list(cur))
    return best[1]

def lsq_initial_layouts(_t, _cands, _slots, _lib, _cfg, _L2, _fixed, _thresholds=(0.3, 0.5, 0.7)):
    """Continuous start: minimize |t + A s|^2 + mu |s|^2 with every slot/axis strength s in [-1, 1] (projected coordinate
    descent; A = unit responses of all free slots and axes), then round to discrete magnets: per slot the axis with the
    largest |s|, kept if |s| >= threshold, at most max_magnets (largest |s| first). Returns lists of candidate indices."""
    o = _cfg['optimizer']; axes = _lib['axes']
    single = {}
    for k, c in enumerate(_cands):
        if(len(c['mags']) == 1): single[c['mags'][0]] = k
    if(not single): return []
    fixedSlots = set(i for i, _ in _fixed)
    t = _t.copy()
    for i, ori in _fixed: t = t + ORIENT_SIGN[ori[0]]*_lib['VA'][i, axes.index(ori[1])]
    cols = [(i, a) for i in range(len(_slots)) if i not in fixedSlots for a in axes
            if (i, '+' + a) in single or (i, '-' + a) in single]
    A = np.array([_lib['VA'][i, axes.index(a)] for i, a in cols]).T
    if(A.size == 0): return []
    nrm = np.sum(A**2, axis=0); mu = 1.e-3*float(np.mean(nrm))
    sv = np.zeros(len(cols)); r = t.copy()
    for sweep in range(400):
        for j in range(len(cols)):
            g = float(np.dot(A[:, j], r)) + mu*sv[j]
            new = min(1., max(-1., sv[j] - g/(nrm[j] + mu)))
            if(new != sv[j]): r += A[:, j]*(new - sv[j]); sv[j] = new
    best = {}
    for (i, a), v in zip(cols, sv):
        if(i not in best or abs(v) > abs(best[i][1])): best[i] = (a, v)
    layouts = []
    for th in _thresholds:
        pick = sorted([(abs(v), i, a, v) for i, (a, v) in best.items() if abs(v) >= th], reverse=True)
        groups = []; n = 0
        for _, i, a, v in pick:
            ori = ('+' if v > 0 else '-') + a
            if((i, ori) not in single or n >= o['max_magnets']): continue
            groups.append(single[(i, ori)]); n += 1
        layouts.append(groups)
    return layouts

#*********************************Symmetric groups and solvers (version c)
def build_groups(_slots, _lib, _cfg, _fixedSlots):
    """Symmetric magnet groups (base sign +). Each: {'mags': [(slot, orient), ...], 'v': objective vector, 'desc': str}."""
    o = _cfg['optimizer']; axes = _lib['axes']
    pairKinds = {'single':['U', 'L'], 'mirror':['M'], 'anti':['A'], 'both':['U', 'L', 'M'], 'all':['U', 'L', 'M', 'A']}[o['pair']]
    xs = o['xsym']; ends = o['ends']
    idx = {(s['end'], s['jaw'], s['iy'], s['iz'], round(s['x'], 6)):i for i, s in enumerate(_slots)}
    flip = lambda ori: ('-' if ori[0] == '+' else '+') + ori[1]
    endList = ['up', 'down'] if ends == 'free' else ['up']
    groups = []; seen = set()
    for s in _slots:
        if(s['jaw'] != 'upper' or s['end'] not in endList): continue
        x = round(s['x'], 6)
        if(xs != 'none' and x < 0): continue
        xKinds = {'even':['even'], 'odd':['odd'], 'both':['even', 'odd'], 'none':['none']}[xs]
        for xk in xKinds:
            if(xk == 'odd' and x == 0): continue
            for a in axes:
                base = '+' + a
                if(base not in _cfg['orients']): continue
                mir = base if MIRROR[a] > 0 else flip(base)
                for pk in pairKinds:
                    def end_members(end):
                        def at(jaw, xx):
                            return idx.get((end, jaw, s['iy'], s['iz'], round(xx, 6)))
                        mem = []
                        for xx, sg in ([(x, 1)] + ([(-x, 1 if xk == 'even' else -1)] if (xk in ['even', 'odd'] and x != 0) else [])):
                            u = at('upper', xx); l = at('lower', xx)
                            ou = base if sg > 0 else flip(base); om = mir if sg > 0 else flip(mir)
                            if(pk == 'U'): parts = [(u, ou)]
                            elif(pk == 'L'): parts = [(l, ou)]
                            elif(pk == 'M'): parts = [(u, ou), (l, om)]
                            else: parts = [(u, ou), (l, flip(om))]
                            if(any(i is None for i, _ in parts)): return None
                            mem += parts
                        return mem
                    mem = end_members(s['end'])
                    if(mem is None): continue
                    if(ends in ['same', 'opposite']):
                        m2 = end_members('down')
                        if(m2 is None): continue
                        if(ends == 'opposite'): m2 = [(i, flip(ori)) for i, ori in m2]
                        mem = mem + m2
                    if(any(i in _fixedSlots for i, _ in mem) or any(ori not in _cfg['orients'] for _, ori in mem)): continue
                    key = tuple(sorted(mem))
                    if(key in seen): continue
                    seen.add(key)
                    v = sum(ORIENT_SIGN[ori[0]]*_lib['VA'][i, axes.index(ori[1])] for i, ori in mem)
                    groups.append({'mags':mem, 'v':v, 'desc':'%s %s x=%g iy=%d iz=%d %s' % (s['end'] if ends == 'free' else 'both ends', pk, abs(x), s['iy'], s['iz'], xk)})
    return groups

def groups_to_candidates(_groups):
    """Every group with sign +1 and -1 (all magnets flipped)."""
    flip = lambda ori: ('-' if ori[0] == '+' else '+') + ori[1]
    cands = []
    for g, G in enumerate(_groups):
        cands.append({'mags':list(G['mags']), 'v':G['v'], 'gid':g, 'sgn':1})
        cands.append({'mags':[(i, flip(ori)) for i, ori in G['mags']], 'v':-G['v'], 'gid':g, 'sgn':-1})
    return cands

def effective_target(_t, _fixed, _lib):
    axes = _lib['axes']; t = _t.copy()
    for i, ori in _fixed: t = t + ORIENT_SIGN[ori[0]]*_lib['VA'][i, axes.index(ori[1])]
    return t

def milp_l1(_t, _groups, _cfg, _nSlots, _fixed, _lib, _timeLimit, _nodeLimit=None):
    """Mixed-integer LP: minimize sum_k e_k + c1*N  with  -e <= t + V(p - n) <= e,  p, n binary (sign of each group),
    slot occupancy <= 1, number of magnets <= max_magnets. Returns candidate indices (2*g for +, 2*g+1 for -) or None."""
    try:
        from scipy.optimize import milp, LinearConstraint, Bounds
        from scipy.sparse import lil_matrix
    except Exception:
        return None, 'SciPy not available (install it in this Python environment to use the MILP solver)'
    o = _cfg['optimizer']
    t = effective_target(_t, _fixed, _lib)
    G = len(_groups); m = len(t)
    if(G == 0): return [], 'no groups'
    V = np.array([g['v'] for g in _groups]).T #m x G
    size = np.array([len(g['mags']) for g in _groups], dtype=float)
    c1 = sqrt(max(o['penalty'], 1.e-12))
    c = np.concatenate([c1*size, c1*size, np.ones(m)])
    nv = 2*G + m
    rows = []; lo = []; hi = []
    A = lil_matrix((2*m + _nSlots + 1, nv))
    r = 0
    for k in range(m):
        A[r, :G] = V[k]; A[r, G:2*G] = -V[k]; A[r, 2*G + k] = -1.; lo.append(-np.inf); hi.append(-t[k]); r += 1
        A[r, :G] = -V[k]; A[r, G:2*G] = V[k]; A[r, 2*G + k] = -1.; lo.append(-np.inf); hi.append(t[k]); r += 1
    cover = {}
    for g, G_ in enumerate(_groups):
        for i, _ in G_['mags']: cover.setdefault(i, []).append(g)
    for i, gl in cover.items():
        for g in gl: A[r, g] = 1.; A[r, G + g] = 1.
        lo.append(-np.inf); hi.append(1.); r += 1
    A[r, :G] = size; A[r, G:2*G] = size; lo.append(-np.inf); hi.append(float(o['max_magnets'])); r += 1
    A = A[:r].tocsr()
    integ = np.concatenate([np.ones(2*G), np.zeros(m)])
    lb = np.zeros(nv); ub = np.concatenate([np.ones(2*G), np.full(m, np.inf)])
    res = milp(c, constraints=LinearConstraint(A, np.array(lo), np.array(hi)), integrality=integ, bounds=Bounds(lb, ub),
               options=dict({'time_limit':float(_timeLimit), 'disp':False}, **({'node_limit':int(_nodeLimit)} if _nodeLimit else {})))
    if(res.x is None): return None, 'MILP failed: %s' % res.message
    x = res.x
    sol = [2*g for g in range(G) if x[g] > 0.5] + [2*g + 1 for g in range(G) if x[G + g] > 0.5]
    bound = getattr(res, 'mip_dual_bound', None); gap = getattr(res, 'mip_gap', None); nodes = getattr(res, 'mip_node_count', None)
    why = 'optimal' if res.status == 0 else ('stopped at the node limit' if (_nodeLimit and nodes is not None and nodes >= int(_nodeLimit)) or 'Status 16' in str(res.message)
                                           else 'stopped: ' + str(res.message))
    return sol, 'MILP %s (L1 objective %.4g; dual bound %s, gap %s, %s nodes)' % (why, res.fun,
        '%.4g' % bound if bound is not None else '?', '%.1f %%' % (100.*gap) if gap is not None else '?', nodes if nodes is not None else '?')

def lsq_group_inits(_t, _groups, _cfg, _fixed, _lib, _thresholds=(0.3, 0.5, 0.7)):
    """Continuous start on the groups: s_g in [-1, 1] minimizing |t + V s|^2 + mu |s|^2, rounded at several thresholds
    (largest |s| first, skipping groups whose slots are taken). Returns lists of candidate indices."""
    o = _cfg['optimizer']
    t = effective_target(_t, _fixed, _lib)
    if(not _groups): return []
    A = np.array([g['v'] for g in _groups]).T
    nrm = np.sum(A**2, axis=0); mu = 1.e-3*float(np.mean(nrm))
    sv = np.zeros(len(_groups)); r = t.copy()
    for sweep in range(300):
        for j in range(len(_groups)):
            new = min(1., max(-1., sv[j] - (float(np.dot(A[:, j], r)) + mu*sv[j])/(nrm[j] + mu)))
            if(new != sv[j]): r += A[:, j]*(new - sv[j]); sv[j] = new
    out = []
    for th in _thresholds:
        used = set(); n = 0; sel = []
        for j in np.argsort(-np.abs(sv)):
            if(abs(sv[j]) < th): break
            sl = [i for i, _ in _groups[j]['mags']]
            if(any(i in used for i in sl) or n + len(sl) > o['max_magnets']): continue
            sel.append(2*int(j) + (0 if sv[j] > 0 else 1)); used.update(sl); n += len(sl)
        out.append(sel)
    return out

def symmetry_report(_D, _cfg):
    """Fraction of the target (multipoles at r0) that is odd in x (b2, b4, a2, a4): not correctable with xsym 'even'."""
    nmax = _cfg['optimizer']['nmax']
    B = np.array(_D['B'][:nmax]); A = np.array(_D['A'][:nmax])
    odd = [B[k] for k in range(nmax) if k % 2 == 1] + [A[k] for k in range(nmax) if k % 2 == 1]
    tot = float(np.sqrt(np.sum(B**2) + np.sum(A**2)))
    return (float(np.sqrt(np.sum(np.square(odd))))/tot) if tot > 0 else 0.

#*********************************Layout I/O
def layout_from_json(_fn):
    with open(_fn) as f: L = json.load(f)
    return L['magnets'] if isinstance(L, dict) else L

def parse_add(_s):
    """'end,jaw,ix,iy,iz,orient' -> dict."""
    p = [q.strip() for q in _s.split(',')]
    if(len(p) != 6): raise ValueError('--add needs "end,jaw,ix,iy,iz,orient", got: %s' % _s)
    return {'end':p[0], 'jaw':p[1], 'ix':int(p[2]), 'iy':int(p[3]), 'iz':int(p[4]), 'orient':p[5]}

def manual_to_fixed(_mags, _slots, _cfg):
    idx = {slot_key(s):i for i, s in enumerate(_slots)}
    out = []
    for mg in _mags:
        k = (mg['end'], mg['jaw'], int(mg['ix']), int(mg['iy']), int(mg['iz']))
        if(k not in idx):
            raise ValueError('manual magnet %s is not on an allowed grid slot (check nx/ny/nz and the checkerboard rule %s, parity %d)'
                             % (str(k), _cfg['grid']['checker'], _cfg['grid']['parity']))
        if(mg['orient'] not in _cfg['orients']): raise ValueError('orientation %s not in the allowed set %s' % (mg['orient'], _cfg['orients']))
        out.append((idx[k], mg['orient']))
    return out

#*********************************Evaluation and output
def evaluate(_D, _placed, _slots, _lib, _cfg):
    """Finger contributions (profiles, multipoles, I2) and totals for the placed magnets."""
    axes = _lib['axes']; nmax = _cfg['optimizer']['nmax']
    nx = len(_D['x'])
    dPz = np.zeros(nx); dPx = np.zeros(nx); dMP = np.zeros(nmax, dtype=complex); dI2z = 0.; dI2x = 0.; dI2z_x = np.zeros(nx)
    for i, ori in _placed.items():
        sg = ORIENT_SIGN[ori[0]]; j = axes.index(ori[1]); y = _slots[i]['y']
        dPz += sg*_lib['Pz'][i, j]; dPx += sg*_lib['Px'][i, j]; dMP += sg*_lib['MP'][i, j]
        dI2z += -y*sg*_lib['MP'][i, j, 0].real; dI2x += -y*sg*_lib['MP'][i, j, 0].imag
        dI2z_x += -y*sg*_lib['Pz'][i, j]
    B0 = np.array(_D['B'][:nmax]) + 1j*np.array(_D['A'][:nmax])
    return {'dPz':dPz, 'dPx':dPx, 'dMP':dMP, 'dI2z':dI2z, 'dI2x':dI2x, 'dI2z_x':dI2z_x,
            'Pz':np.array(_D['I1z_x']) + dPz, 'Px':np.array(_D['I1x_x']) + dPx, 'MP0':B0, 'MP':B0 + dMP,
            'I2z':_D['I2z'] + dI2z, 'I2x':_D['I2x'] + dI2x}

MP_NAMES = ['dipole', 'quadrupole', 'sextupole', 'octupole', 'decapole', 'dodecapole']

def save_outputs(_out, _D, _E, _placed, _slots, _cfg, _L, _L2, _mode, _hist):
    nmax = _cfg['optimizer']['nmax']
    mags = []
    for i, ori in sorted(_placed.items(), key=lambda t: slot_key(_slots[t[0]])):
        s = _slots[i]
        mags.append({'end':s['end'], 'jaw':s['jaw'], 'ix':s['ix'], 'iy':s['iy'], 'iz':s['iz'], 'orient':ori,
                     'x_mm':round(s['x'], 4), 'y_mm':round(s['y'], 4), 'z_mm':round(s['z'], 4)})
    with open(_out + '_layout.json', 'w') as f:
        json.dump({'dataset':_D['prefix'], 'case':_D['case'], 'gap_mm':_D['gap'], 'mode':_mode, 'device_length_mm':_L,
                   'config':_cfg, 'magnets':mags}, f, indent=1)
    with open(_out + '_report.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['quantity', 'unit', 'before', 'magic_finger', 'after'])
        for n in range(nmax):
            w.writerow(['normal B%d (%s) at r0=%g mm' % (n + 1, MP_NAMES[n], _D['r0']), 'T.mm', _E['MP0'][n].real, _E['dMP'][n].real, _E['MP'][n].real])
        for n in range(nmax):
            w.writerow(['skew A%d (%s) at r0=%g mm' % (n + 1, MP_NAMES[n], _D['r0']), 'T.mm', _E['MP0'][n].imag, _E['dMP'][n].imag, _E['MP'][n].imag])
        w.writerow(['I2z centre-referenced', 'T.mm^2', _D['I2z'], _E['dI2z'], _E['I2z']])
        w.writerow(['I2x centre-referenced', 'T.mm^2', _D['I2x'], _E['dI2x'], _E['I2x']])
        gk = [k for k, x in enumerate(_D['x']) if abs(x) <= _cfg['optimizer']['x_gfr'] + 1.e-9]
        for nm_, b_, a_ in [('I1z', _D['I1z_x'], _E['Pz']), ('I1x', _D['I1x_x'], _E['Px'])]:
            b_ = np.asarray(b_)[gk]; a_ = np.asarray(a_)[gk]
            w.writerow(['%s rms in |x|<=%g mm' % (nm_, _cfg['optimizer']['x_gfr']), 'T.mm', float(np.sqrt(np.mean(b_**2))), '', float(np.sqrt(np.mean(a_**2)))])
            w.writerow(['%s max in |x|<=%g mm' % (nm_, _cfg['optimizer']['x_gfr']), 'T.mm', float(np.max(np.abs(b_))), '', float(np.max(np.abs(a_)))])
        w.writerow(['number of magnets', '', 0, len(_placed), len(_placed)])
    with open(_out + '_I1.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['x_mm', 'I1z_before_Tmm', 'I1z_finger_Tmm', 'I1z_after_Tmm', 'I1x_before_Tmm', 'I1x_finger_Tmm', 'I1x_after_Tmm', 'I2z_finger_Tmm2'])
        for k, x in enumerate(_D['x']):
            w.writerow([x, _D['I1z_x'][k], _E['dPz'][k], _E['Pz'][k], _D['I1x_x'][k], _E['dPx'][k], _E['Px'][k], _E['dI2z_x'][k]])
    return mags

ORIENT_MARK = {'+z':'^', '-z':'v', '+x':'>', '-x':'<', '+y':'P', '-y':'X'}
END_COLOR = {'up':'C0', 'down':'C3'}

def plot_all(_out, _D, _E, _placed, _slots, _cfg, _L, _energy, _show):
    import matplotlib
    if(not _show): matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    nmax = _cfg['optimizer']['nmax']
    x = np.array(_D['x'])
    Brho = 3.33564095*sqrt(_energy**2 - ME_GEV**2); BrhoMM = 1.e3*Brho
    title = '%s, case %s (gap %g mm): magic finger compensation, %d magnets' % (os.path.basename(_D['prefix']), _D['case'], _D['gap'], len(_placed))

    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5))
    def marks(a_, ylo):
        """Magnet locations along x on an integral plot (marker = orientation, colour = end, filled = upper jaw)."""
        for i, ori in _placed.items():
            s = _slots[i]
            a_.plot(s['x'], ylo, ORIENT_MARK.get(ori, 'o'), ms=9, color=END_COLOR[s['end']],
                    mfc=END_COLOR[s['end']] if s['jaw'] == 'upper' else 'white', mew=1.5, clip_on=False, zorder=5)
            a_.axvline(s['x'], color=END_COLOR[s['end']], lw=0.4, alpha=0.4)
    for a_, key, dkey, lab in [(ax[0,0], 'I1z_x', 'dPz', 'I1z (normal)'), (ax[0,1], 'I1x_x', 'dPx', 'I1x (skew)')]:
        before = np.array(_D[key]); after = before + _E[dkey]
        a_.plot(x, before, 'k-o', ms=3, label='before (dataset)')
        a_.plot(x, _E[dkey], '--', color='C2', label='magic fingers')
        a_.plot(x, after, '-s', color='C1', ms=3, label='after')
        a_.axhline(0, color='gray', lw=0.6); a_.axvspan(-_D['r0'], _D['r0'], color='gray', alpha=0.15)
        g_ = _cfg['optimizer']['x_gfr']; a_.axvline(-g_, color='C2', ls=':', lw=1); a_.axvline(g_, color='C2', ls=':', lw=1)
        a_.set_xlabel('x [mm]'); a_.set_ylabel(lab + ' [T.mm]'); a_.set_title('First field integral %s' % lab)
        lo = a_.get_ylim()[0]; marks(a_, lo)
        a_.grid(alpha=0.3)
    h = [Line2D([], [], color='k', marker='o', ms=3, label='before (dataset)'), Line2D([], [], color='C2', ls='--', label='magic fingers'),
         Line2D([], [], color='C1', marker='s', ms=3, label='after')]
    for o in _cfg['orients']: h.append(Line2D([], [], ls='', marker=ORIENT_MARK.get(o, 'o'), color='k', mfc='white', label='magnet %s' % o))
    h += [Line2D([], [], ls='', marker='s', color=END_COLOR['up'], label='upstream'), Line2D([], [], ls='', marker='s', color=END_COLOR['down'], label='downstream'),
          Line2D([], [], ls='', marker='s', color='gray', mfc='gray', label='filled: upper jaw'), Line2D([], [], ls='', marker='s', color='gray', mfc='white', label='open: lower jaw')]
    h += [Line2D([], [], color='0.5', lw=6, alpha=0.3, label='|x| <= r0 (multipoles)'), Line2D([], [], color='C2', ls=':', label='good-field region')]
    ax[0,0].legend(handles=h, fontsize=6.5, ncol=2, loc='upper center', bbox_to_anchor=(1.1, -0.13), framealpha=0.9)

    #Multipoles before/after
    idx = np.arange(nmax); wdt = 0.2
    a_ = ax[0,2]
    a_.bar(idx - 1.5*wdt, _E['MP0'].real, wdt, color='0.3', label='normal B_n before')
    a_.bar(idx - 0.5*wdt, _E['MP'].real, wdt, color='C1', label='normal B_n after')
    a_.bar(idx + 0.5*wdt, _E['MP0'].imag, wdt, color='0.7', label='skew A_n before')
    a_.bar(idx + 1.5*wdt, _E['MP'].imag, wdt, color='C0', label='skew A_n after')
    a_.set_xticks(idx); a_.set_xticklabels(['%d %s' % (n + 1, MP_NAMES[n]) for n in range(nmax)])
    a_.set_ylabel('integrated multipole at r0 = %g mm [T.mm]' % _D['r0']); a_.set_title('Multipole components (%s)' % ('dataset circle' if 'circle' in _D['mpSource'] else 'fit'))
    a_.axhline(0, color='gray', lw=0.6); a_.legend(fontsize=7); a_.grid(alpha=0.3, axis='y')

    #Second integrals on axis
    a_ = ax[1,0]
    vals = [(_D['I2z'], _E['I2z']), (_D['I2x'], _E['I2x'])]
    a_.bar([0 - 0.18, 1 - 0.18], [v[0] for v in vals], 0.36, color='0.4', label='before')
    a_.bar([0 + 0.18, 1 + 0.18], [v[1] for v in vals], 0.36, color='C1', label='after')
    a_.set_xticks([0, 1]); a_.set_xticklabels(['I2z (normal)', 'I2x (skew)'])
    a_.set_ylabel('I2 centre-referenced [T.mm^2]'); a_.set_title('Second field integral on axis')
    a_.axhline(0, color='gray', lw=0.6); a_.grid(alpha=0.3, axis='y'); a_.legend(fontsize=7)
    I1b = _E['MP0'][0]; I1a = _E['MP'][0]
    txt = ('E = %g GeV: x\' = -I1z/Brho, z\' = +I1x/Brho, offset = -I2/Brho\n'
           'before: x\' = %.2f urad, z\' = %.2f urad, dx = %.3f um, dz = %.3f um\n'
           'after:  x\' = %.2f urad, z\' = %.2f urad, dx = %.3f um, dz = %.3f um' %
           (_energy, -1.e6*I1b.real/BrhoMM, 1.e6*I1b.imag/BrhoMM, -1.e3*_D['I2z']/BrhoMM, 1.e3*_D['I2x']/BrhoMM,
            -1.e6*I1a.real/BrhoMM, 1.e6*I1a.imag/BrhoMM, -1.e3*_E['I2z']/BrhoMM, 1.e3*_E['I2x']/BrhoMM))
    a_.text(0.02, 0.02, txt, transform=a_.transAxes, fontsize=7, family='monospace', va='bottom',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='0.7'))

    #Magic finger I2 profile and layout maps (x-z) of both ends
    for a_, end in [(ax[1,1], 'up'), (ax[1,2], 'down')]:
        draw_unit(a_, end, _placed, _slots, _cfg, _D['gap'])
    fig.suptitle(title); fig.tight_layout(); fig.savefig(_out + '_compensation.png', dpi=130)

    #Separate layout figure: x-y (top view) per end and jaw
    g = _cfg['grid']
    fig2, bx = plt.subplots(len(g['jaws']), len(g['ends']), figsize=(7*len(g['ends']), 3.6*len(g['jaws'])), squeeze=False)
    for r_, jaw in enumerate(g['jaws']):
        for c_, end in enumerate(g['ends']):
            draw_topview(bx[r_, c_], end, jaw, _placed, _slots, _cfg)
    fig2.suptitle(title + ' - finger units, top view (x-y), level index next to each magnet'); fig2.tight_layout()
    fig2.savefig(_out + '_layout.png', dpi=130)
    return plt

def draw_unit(_a, _end, _placed, _slots, _cfg, _gap):
    """Side view of one finger unit (x horizontal, z vertical): all allowed slots, placed magnets with orientation."""
    import matplotlib.patches as mpatches
    sx, sy, sz = magnet_size(_cfg['magnet']); g = _cfg['grid']
    used = {i:o for i, o in _placed.items() if _slots[i]['end'] == _end}
    ny = g['ny']; off = lambda iy: (iy - (ny - 1)/2.)*min(sx, g['px'])/max(ny, 1)*0.9
    for i, s in enumerate(_slots):
        if(s['end'] != _end): continue
        xx = s['x'] + off(s['iy'])
        face = 'none'; ec = '0.75'; lw = 0.6
        if(i in used): face = END_COLOR[_end]; ec = 'k'; lw = 1.0
        _a.add_patch(mpatches.Rectangle((xx - sx/(2*ny), s['z'] - sz/2), sx/ny, sz, facecolor=face, edgecolor=ec, lw=lw, alpha=0.85 if i in used else 1))
        if(i in used):
            o = used[i]; d = {'+z':(0, 1), '-z':(0, -1), '+x':(1, 0), '-x':(-1, 0)}.get(o)
            if(d): _a.annotate('', xy=(xx + 0.35*sx/ny*d[0], s['z'] + 0.35*sz*d[1]), xytext=(xx - 0.35*sx/ny*d[0], s['z'] - 0.35*sz*d[1]),
                               arrowprops=dict(arrowstyle='->', color='white', lw=1.4))
            else: _a.text(xx, s['z'], 'o' if o == '+y' else 'x', ha='center', va='center', color='white', fontsize=8)
    _a.axhspan(-_gap/2, _gap/2, color='C2', alpha=0.08); _a.axhline(0, color='C2', lw=0.8, ls='--')
    _a.text(0.01, 0.52, 'gap %g mm (beam axis dashed)' % _gap, transform=_a.transAxes, fontsize=7, color='C2')
    _a.set_xlim(-(g['nx'] - 1)/2*g['px'] - sx, (g['nx'] - 1)/2*g['px'] + sx)
    zmax = _gap/2 + g['clear'] + g['nz']*(sz + g['spacer']) + 1
    _a.set_ylim(-zmax, zmax); _a.set_aspect('auto')
    _a.set_xlabel('x [mm]'); _a.set_ylabel('z [mm]')
    _a.set_title('%s unit, side view x-z (%d magnets)' % ('Upstream' if _end == 'up' else 'Downstream', len(used)))
    _a.text(0.99, 0.01, 'rows iy drawn side by side', transform=_a.transAxes, ha='right', fontsize=7, color='0.4')
    _a.grid(alpha=0.2)

def draw_topview(_a, _end, _jaw, _placed, _slots, _cfg):
    import matplotlib.patches as mpatches
    sx, sy, sz = magnet_size(_cfg['magnet']); g = _cfg['grid']
    cells = {}
    for i, s in enumerate(_slots):
        if(s['end'] != _end or s['jaw'] != _jaw): continue
        cells.setdefault((s['ix'], s['iy']), []).append(i)
    for (ix, iy), lst in cells.items():
        s = _slots[lst[0]]
        _a.add_patch(mpatches.Rectangle((s['x'] - sx/2, s['y'] - sy/2), sx, sy, facecolor='none', edgecolor='0.7', lw=0.6))
        pl = [(i, _placed[i]) for i in lst if i in _placed]
        if(pl):
            _a.add_patch(mpatches.Rectangle((s['x'] - sx/2, s['y'] - sy/2), sx, sy, facecolor=END_COLOR[_end], edgecolor='k', lw=1, alpha=0.8))
            _a.text(s['x'], s['y'], '\n'.join('%s L%d' % (o, _slots[i]['iz']) for i, o in pl), ha='center', va='center', fontsize=6, color='white')
    xs = [_slots[l[0]]['x'] for l in cells.values()] or [0]; ys = [_slots[l[0]]['y'] for l in cells.values()] or [0]
    _a.set_xlim(min(xs) - sx, max(xs) + sx); _a.set_ylim(min(ys) - sy, max(ys) + sy)
    _a.set_xlabel('x [mm]'); _a.set_ylabel('y [mm]')
    _a.set_title('%s, %s jaw (allowed cells outlined)' % ('Upstream' if _end == 'up' else 'Downstream', _jaw)); _a.grid(alpha=0.2)

#*********************************Main
def make_parser():
    p = argparse.ArgumentParser(description='Magic finger compensation of undulator field integrals (multipole based), using the outputs of the Radia field codes.')
    p.add_argument('--data', default=None, help='dataset prefix, e.g. PPMT_M4_49_A (files PREFIX_I1x.csv etc.)')
    p.add_argument('--case', default=None, help='case tag (column of PREFIX_I1x.csv), e.g. g5')
    p.add_argument('--gap', type=float, default=None, help='select the case by gap [mm] (alternative to --case)')
    p.add_argument('--list', action='store_true', help='list the datasets and cases in the current folder (or --dir) and exit')
    p.add_argument('--dir', default='.', help='folder searched by --list / interactive selection')
    p.add_argument('--config', default=None, help='JSON configuration (geometry, magnets, optimizer); see --write-config')
    p.add_argument('--write-config', default=None, metavar='FILE', help='write the default configuration to FILE and exit')
    p.add_argument('--mode', choices=['auto', 'manual', 'manual+auto'], default='auto', help='compensation mode (default auto)')
    p.add_argument('--layout', default=None, help='manual layout JSON (list of magnets or an OUT_layout.json file)')
    p.add_argument('--add', action='append', default=[], metavar='"end,jaw,ix,iy,iz,orient"', help='add a manual magnet, e.g. "down,upper,3,0,0,+z" (repeatable)')
    p.add_argument('--dev-length', type=float, default=None, help='magnetic length of the undulator L [mm] (sets the finger y positions)')
    p.add_argument('--per', type=float, default=None, help='period [mm] (with --nper gives L = per*nper)')
    p.add_argument('--nper', type=int, default=None, help='number of periods')
    p.add_argument('--max-magnets', type=int, default=None, help='maximum number of automatically placed magnets')
    p.add_argument('--pair', choices=['single', 'mirror', 'anti', 'both', 'all'], default=None,
                   help='candidates: single magnets, same-sign upper/lower pairs (normal), opposite-sign pairs (skew), both = single+mirror, all (default)')
    p.add_argument('--xsym', choices=['even', 'odd', 'both', 'none'], default=None, help='x symmetry of the magnet groups (default even)')
    p.add_argument('--ends', choices=['free', 'same', 'opposite'], default=None, help='relation of the upstream and downstream layouts (default free)')
    p.add_argument('--solver', choices=['auto', 'milp', 'heuristic'], default=None, help='optimizer (default auto: MILP if SciPy is available, plus heuristics)')
    p.add_argument('--milp-time', type=float, default=None, help='time limit of the MILP solver [s] (default 60)')
    p.add_argument('--milp-nodes', type=int, default=None, help='branch-and-bound node limit of the MILP: deterministic, the same layout on every computer (default: none, time limit only)')
    p.add_argument('--rows', choices=['stagger', 'square'], default=None, help='row layout in x-y: stagger (odd rows shifted by px/2, default) or square')
    p.add_argument('--orients', default=None, help='allowed orientations, e.g. "+z,-z,+x,-x"')
    p.add_argument('--checker', choices=['xy', 'xyz', 'none'], default=None, help='checkerboard rule for allowed slots')
    p.add_argument('--parity', type=int, choices=[0, 1], default=None, help='checkerboard parity')
    p.add_argument('--nx', type=int, default=None); p.add_argument('--px', type=float, default=None)
    p.add_argument('--ny', type=int, default=None); p.add_argument('--py', type=float, default=None)
    p.add_argument('--nz', type=int, default=None); p.add_argument('--spacer', type=float, default=None)
    p.add_argument('--clear', type=float, default=None, help='minimum distance between the main-array surface (z = gap/2) and the finger magnets [mm] (default 2)')
    p.add_argument('--br', type=float, default=None, help='finger magnet remanence [T]')
    p.add_argument('--anneal', type=int, default=50000, help='simulated annealing iterations after the greedy/least-squares runs (0: off; default 200000)')
    p.add_argument('--seed', type=int, default=1, help='random seed of the annealing (default 1)')
    p.add_argument('--w-profile', type=float, default=None, help='weight of the optional I1(x) profile term inside |x| <= x_gfr (default 0: multipoles only)')
    p.add_argument('--x-gfr', type=float, default=None, help='horizontal good-field region for the profile term and diagnostics [mm] (default 10)')
    p.add_argument('--energy', type=float, default=3.0, help='electron energy [GeV] for the exit angle/offset shown (default 3.0)')
    p.add_argument('--out', default=None, help='output prefix (default PREFIX_MF_<case>)')
    p.add_argument('--no-cache', action='store_true', help='recompute the response library even if a cache exists')
    p.add_argument('--no-plot', action='store_true', help='do not open plot windows (PNG files are still saved)')
    return p

def select_dataset(_args):
    prefix = _args.data or DATASET['prefix']; case = _args.case or DATASET['case']; gap = _args.gap if _args.gap is not None else DATASET['gap']
    if(prefix is None):
        ds = find_datasets(_args.dir)
        if(not ds): raise SystemExit('No dataset (*_I1x.csv) found in %s; give --data PREFIX' % _args.dir)
        print('Datasets found in %s:' % _args.dir)
        for i, (p, tags) in enumerate(ds): print('  [%d] %s : cases %s' % (i, os.path.basename(p), ', '.join(tags)))
        if(sys.stdin.isatty()):
            k = input('Select dataset number [0]: ').strip(); prefix = ds[int(k) if k else 0][0]
        else: prefix = ds[0][0]; print('Using', prefix)
    if(case is None and gap is None):
        hdr, _ = read_csv(prefix + '_I1x.csv'); tags = hdr[1:]
        if(len(tags) > 1 and sys.stdin.isatty()):
            print('Cases:', ', '.join('[%d] %s' % (i, t) for i, t in enumerate(tags)))
            k = input('Select case number [0]: ').strip(); case = tags[int(k) if k else 0]
        else: case = tags[0]
    return prefix, case, gap

def main():
    args = make_parser().parse_args()
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if(args.write_config):
        with open(args.write_config, 'w') as f: json.dump(cfg, f, indent=1)
        print('Default configuration written to', args.write_config); return
    if(args.list):
        for p, tags in find_datasets(args.dir): print('%s : cases %s' % (p, ', '.join(tags)))
        return
    if(args.config):
        with open(args.config) as f: deep_update(cfg, json.load(f))
    g = cfg['grid']; o = cfg['optimizer']
    for k in ['nx', 'px', 'ny', 'py', 'nz', 'spacer', 'checker', 'parity', 'rows', 'clear']:
        if(getattr(args, k) is not None): g[k] = getattr(args, k)
    if(args.br is not None): cfg['magnet']['Br'] = args.br
    if(args.max_magnets is not None): o['max_magnets'] = args.max_magnets
    if(args.pair is not None): o['pair'] = args.pair
    if(args.w_profile is not None): o['w_profile'] = args.w_profile
    if(args.xsym is not None): o['xsym'] = args.xsym
    if(args.ends is not None): o['ends'] = args.ends
    if(args.x_gfr is not None): o['x_gfr'] = args.x_gfr
    if(args.orients): cfg['orients'] = [s.strip() for s in args.orients.split(',')]

    prefix, case, gap = select_dataset(args)
    D = load_dataset(prefix, case, gap, o['nmax'])
    #Device length (finger y positions)
    L = args.dev_length or cfg['device_length']
    if(L is None and args.per and args.nper): L = args.per*args.nper
    if(L is None):
        base = os.path.basename(prefix)
        L = (32. if base.startswith('PPM32') else 19. if base.startswith('Hyb19') else 20.)*15
        print('Note: device length not given (--dev-length or --per/--nper); assuming L = %g mm (15 periods of the default period)' % L)
    out = args.out or '%s_MF_%s' % (prefix, D['case'])

    print('Magic finger compensation (multipole based)')
    print('Dataset: %s, case %s, gap %g mm; files: %s' % (prefix, D['case'], D['gap'], ', '.join(os.path.basename(f) for f in D['files'])))
    print('Multipoles: %s; r0 = %g mm' % (D['mpSource'], D['r0']))
    print('Device length L = %g mm; mode %s; candidates: %s' % (L, args.mode, o['pair']))

    slots = build_slots(cfg, D['gap'], L)
    ys = sorted(set(round(s['y'], 6) for s in slots))
    L2 = (max(ys) - min(ys)) if len(ys) > 1 else L
    axes = sorted(set(ori[1] for ori in cfg['orients']))
    print('Finger grid: %d allowed slots (%d ends x %d jaws; rows %s, nx %d, ny %d, nz %d; clearance %g mm, spacer %g mm; extra checkerboard %s, parity %d); magnet %s, Br %g T; orientations %s'
          % (len(slots), len(g['ends']), len(g['jaws']), g.get('rows', 'square'), g['nx'], g['ny'], g['nz'], g['clear'], g['spacer'], g['checker'], g['parity'],
             cfg['magnet']['shape'], cfg['magnet']['Br'], ', '.join(cfg['orients'])))

    #Response library (cached)
    cache = os.path.join(os.path.dirname(os.path.abspath(out)), library_cache_name(cfg, D, L))
    lib = None
    if(os.path.exists(cache) and not args.no_cache):
        z = np.load(cache, allow_pickle=False)
        if(list(z['axes']) == axes): lib = {'Pz':z['Pz'], 'Px':z['Px'], 'MP':z['MP'], 'axes':axes, 'time':0.}; print('Response library loaded from cache', os.path.basename(cache))
    if(lib is None):
        print('Computing the response library with Radia (%d slots x %d axes) ...' % (len(slots), len(axes)), flush=True)
        lib = compute_library(slots, cfg, D, axes)
        np.savez(cache, Pz=lib['Pz'], Px=lib['Px'], MP=lib['MP'], axes=np.array(axes))
        print('  done in %.1f s (cached as %s)' % (lib['time'], os.path.basename(cache)))

    #Manual magnets
    manual = []
    if(args.layout): manual += layout_from_json(args.layout)
    manual += [parse_add(s) for s in args.add]
    if(args.mode in ['manual', 'manual+auto'] and not manual): raise SystemExit('mode %s needs --layout and/or --add' % args.mode)
    fixed = manual_to_fixed(manual, slots, cfg)

    lib['VA'] = build_vectors(lib, slots, cfg, L2, D)
    t = target_vector(D, cfg, L2)
    if(args.mode == 'manual'):
        placed = {i:ori for i, ori in fixed}; hist = []
    else:
        fixedSlots = set(i for i, _ in fixed)
        oddFrac = symmetry_report(D, cfg)
        print('Target: %.1f %% of the multipole vector is odd in x (b2, b4, a2, a4)' % (100.*oddFrac))
        if(o['xsym'] == 'even' and oddFrac > 0.05):
            print('Warning: --xsym even cannot correct odd-in-x components; consider --xsym both or none')
        groups = build_groups(slots, lib, cfg, fixedSlots)
        cands = groups_to_candidates(groups)
        print('Optimizing over %d symmetric groups (xsym %s, pair %s, ends %s; %d candidates incl. sign; max %d magnets, penalty %g) ...'
              % (len(groups), o['xsym'], o['pair'], o['ends'], len(cands), o['max_magnets'], o['penalty']), flush=True)
        runs = []
        solver = args.solver or o['solver']
        if(solver in ['auto', 'milp']):
            t0_ = time.time()
            sol, msg = milp_l1(t, groups, cfg, len(slots), fixed, lib, args.milp_time or o['milp_time'], args.milp_nodes or o.get('milp_nodes'))
            print('  %s (%.1f s)' % (msg, time.time() - t0_))
            if(sol is not None): runs.append(('MILP (L1) + local search', sol))
            elif(solver == 'milp'): raise SystemExit('the MILP solver needs SciPy: e.g. conda install scipy (or use --solver heuristic)')
        if(solver in ['auto', 'heuristic'] or not runs):
            runs += [('greedy from empty', [])] + [('least-squares start (threshold %g)' % th, init) for th, init in
                     zip((0.3, 0.5, 0.7), lsq_group_inits(t, groups, cfg, fixed, lib))]
        best = None
        for name, init in runs:
            res = optimize(t, cands, slots, lib, cfg, L2, fixed, init)
            print('  %-38s objective %.4g with %d magnets' % (name, res[2][-1], len(res[0])))
            if(best is None or res[2][-1] < best[1][2][-1]): best = (name, res)
        if(args.anneal > 0 and solver != 'milp'):
            print('  simulated annealing: %d iterations from the best layout (seed %d) ...' % (args.anneal, args.seed), flush=True)
            sa = anneal(t, cands, slots, lib, cfg, L2, fixed, best[1][3], args.anneal, args.seed)
            res = optimize(t, cands, slots, lib, cfg, L2, fixed, sa)
            print('  %-38s objective %.4g with %d magnets' % ('annealing + local search', res[2][-1], len(res[0])))
            if(res[2][-1] < best[1][2][-1]): best = ('annealing + local search', res)
        print('  -> best: %s' % best[0])
        placed, R, hist = best[1][:3]
    E = evaluate(D, placed, slots, lib, cfg)
    mags = save_outputs(out, D, E, placed, slots, cfg, L, L2, args.mode, hist)

    #Report
    nmax = o['nmax']
    print('')
    print('%-34s %14s %14s %14s' % ('quantity [T.mm at r0; I2 T.mm^2]', 'before', 'fingers', 'after'))
    for n in range(nmax): print('%-34s %14.5g %14.5g %14.5g' % ('normal B%d %s' % (n + 1, MP_NAMES[n]), E['MP0'][n].real, E['dMP'][n].real, E['MP'][n].real))
    for n in range(nmax): print('%-34s %14.5g %14.5g %14.5g' % ('skew   A%d %s' % (n + 1, MP_NAMES[n]), E['MP0'][n].imag, E['dMP'][n].imag, E['MP'][n].imag))
    print('%-34s %14.5g %14.5g %14.5g' % ('I2z (centre-referenced)', D['I2z'], E['dI2z'], E['I2z']))
    print('%-34s %14.5g %14.5g %14.5g' % ('I2x (centre-referenced)', D['I2x'], E['dI2x'], E['I2x']))
    gk = gfr_index(D, cfg)
    def rms(v): v = np.asarray(v)[gk]; return float(np.sqrt(np.mean(v**2))) if len(v) else float('nan')
    def mx(v): v = np.asarray(v)[gk]; return float(np.max(np.abs(v))) if len(v) else float('nan')
    print('%-34s %14.5g %14s %14.5g' % ('I1z rms in |x|<=%g mm [T.mm]' % o['x_gfr'], rms(D['I1z_x']), '', rms(E['Pz'])))
    print('%-34s %14.5g %14s %14.5g' % ('I1z max in |x|<=%g mm [T.mm]' % o['x_gfr'], mx(D['I1z_x']), '', mx(E['Pz'])))
    print('%-34s %14.5g %14s %14.5g' % ('I1x rms in |x|<=%g mm [T.mm]' % o['x_gfr'], rms(D['I1x_x']), '', rms(E['Px'])))
    print('%-34s %14.5g %14s %14.5g' % ('I1x max in |x|<=%g mm [T.mm]' % o['x_gfr'], mx(D['I1x_x']), '', mx(E['Px'])))
    if(o['w_profile'] <= 0 and (mx(E['Pz']) > 1.5*mx(D['I1z_x']) or mx(E['Px']) > max(1.5*mx(D['I1x_x']), 0.5*mx(D['I1z_x'])))):
        print('Note: the multipoles at r0 are compensated, but I1(x) inside |x| <= %g mm got worse (the multipole expansion converges only '
              'within ~gap/2 of the fingers). Add the profile term, e.g. --w-profile 0.5, or place the fingers further from the gap.' % o['x_gfr'])
    if(hist): print('Objective: %.4g -> %.4g (%d steps)' % (hist[0], hist[-1], len(hist) - 1))
    print('Magnets (%d):' % len(mags))
    for m_ in mags: print('  %-4s %-5s ix=%d iy=%d iz=%d %s  at x=%7.2f y=%8.2f z=%6.2f mm' % (m_['end'], m_['jaw'], m_['ix'], m_['iy'], m_['iz'], m_['orient'], m_['x_mm'], m_['y_mm'], m_['z_mm']))
    print('Saved: %s_layout.json (editable; reuse with --mode manual --layout), %s_report.csv, %s_I1.csv' % (out, out, out))
    plt = plot_all(out, D, E, placed, slots, cfg, L, args.energy, not args.no_plot)
    print('Plots: %s_compensation.png, %s_layout.png' % (out, out))
    if(not args.no_plot): plt.show()

if __name__ == '__main__':
    main()
