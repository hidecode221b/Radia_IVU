#!/usr/bin/env python3
#############################################################################
# RADIA ID Field-Integral Correction: effective target, magic fingers, steering correctors, feed-forward
# v 0.02b (2026-11-08; from RADIA_IDCorrection_b.py v 0.01a: RADIA_MagicFinger_d.py with a deterministic MILP node limit,
#          solver status and gap in the summary)
# v 0.01a (2026-11-07)
#
# One command per insertion device runs the whole field-integral correction chain on the outputs of the field codes
# (RADIA_PPMParallel32*/RADIA_HybParallel19*) and of RADIA_ScaleLength_b.py, and writes everything the specification
# report needs into one folder:
#   1 target    effective first integral seen by the beam, at the target gaps (= gaps of the kick maps):
#                   I1z_eff(x) = I1z_static(x) - D(x)  [optional model offset]  - Brho*dx'(x, z=0)  [dynamic, kick map]
#               written as a dataset in the field-code format (PREFIX_I1x/_I1xBx/_summary/_multipoles.csv), so that
#               RADIA_MagicFinger_d.py and RADIA_SteeringCoils_a.py read it unchanged
#   2 fingers   magic finger layout optimized at --opt-gap (RADIA_MagicFinger_d.py), then the same layout evaluated
#               at the other target gaps (--mode manual)
#   3 coils     steering corrector design and feed-forward table vs gap (RADIA_SteeringCoils_a.py), with the finger
#               contribution recomputed at every gap of the static data
#   4 summary   IDcorr_<name>_summary.json and _shape.csv, _magnets.csv (tables of the report), three figures, run log
# The two correction tools are imported and run unchanged (their main() with the arguments listed in the log).
#
# Usage (in radia_python, after the runs A and C of the field code and the scaling of run C):
#   python RADIA_IDCorrection_b.py --static PPMT_M4_49_A --kick PPMT_M4_49_C --opt-gap 6 --dev-length 980 --outdir MF_SC/PPMT
#   python RADIA_IDCorrection_b.py --static HybT_49_A --kick HybT_49_C --offset-ref HybT_9_E --offset-base HybT_9_E0 \
#                                  --opt-gap 6 --dev-length 980 --outdir MF_SC/HybT      (compensated device: offset of runs E - E0)
#   python RADIA_IDCorrection_b.py ... --dipole coils        (fingers correct the shape only; the coils take the on-axis dipole)
#   python RADIA_IDCorrection_b.py ... --steps summary       (redo only the tables and figures from the existing outputs)
#   python RADIA_IDCorrection_b.py --write-config mf.json    (finger defaults of this tool, to edit and pass with --mf-config)
# Documentation: Claude doc "Radia ID Field-Integral Correction - Workflow and Usage" (https://claude.ai/artifact/StVkHXu2w7psRJmQcQLtZv)
# The finger MILP stops after a fixed number of branch-and-bound nodes (milp_nodes), so the layout is the same on every computer;
# its status, dual bound and gap are written to the summary.
#
# Inputs (PREFIX = path prefix of the field-code output files):
#   --static PREFIX       PREFIX_I1x.csv, _I1xBx.csv, _summary.csv: static integrals vs x and gap (run A, or measured data
#                         converted to the same format). The target gaps must be columns of PREFIX_I1x.csv.
#   --kick PREFIX         PREFIX_kick_g<gap>_kx.csv: horizontal kick map [T^2 m^2] of the full device (run C scaled by
#                         RADIA_ScaleLength_b.py); dx' = K/Brho^2, equivalent integral -Brho*dx' at z = 0.
#                         Without --kick the target is the static integral only. The target gaps are --opt-gap and
#                         --eval-gaps (default: the other gaps of PREFIX_summary.csv of the kick run, so stale kick files
#                         of earlier runs are ignored).
#   --offset-ref PREFIX   optional model correction: full-relaxation reference (PREFIX_I1x.csv, _summary.csv) and
#   --offset-base P1 ..   the --relax-from runs it is compared with (the first base that has the gap is used):
#                             D(x, g) = I1z_base(x, g) - I1z_ref(x, g)   at the gaps of the reference
#                         On axis, D(0, g) is interpolated linearly in g between the reference gaps (constant outside);
#                         a target gap without a reference profile uses the profile of the nearest reference gap scaled
#                         to D(0, g). Leave out for measured data or fully relaxed models.
#
# Outputs (in --outdir; name = --name, default the --static prefix without a trailing _A):
#   targets/<name>_eff_*.csv            effective target dataset (field-code format; --dipole coils: on-axis value removed)
#   targets/<name>_onaxis_summary.csv   static summary at all gaps with I1z corrected by the offset (input of the coils)
#   targets/<name>_offset.csv           D(0, g) per gap and its source; targets/<name>_offset_I1x.csv D(x, g) at the target gaps
#   targets/<name>_dynamic_I1x.csv      dynamic part -Brho*dx'(x) at the target gaps
#   mf_config_used.json                 finger configuration passed to RADIA_MagicFinger_d.py
#   MF_<name>_g<opt>_*                  finger layout (_layout.json), _report.csv, _I1.csv, _compensation.png, _layout.png
#   MF_<name>_g<opt>_at_g<gap>_*        the same layout evaluated at the other target gaps
#   SC_<name>_*                         _design.json, _feedforward.csv (0.1 mm steps), _feedforward_at_data.csv, _report.png
#   IDcorr_<name>_summary.json          all numbers for the report (settings, shape before/after, magnets, coils, feed-forward)
#   IDcorr_<name>_shape.csv             max |I1z_eff(x) - I1z_eff(0)| within |x| <= x_gfr before/after per target gap
#   IDcorr_<name>_magnets.csv           finger magnet table (end, jaw, row, level, x, y, z, magnetization)
#   IDcorr_<name>_layout.png, _profile.png, _feedforward.png   report figures
#   IDcorr_<name>_log.txt               command, tool versions, input files (size, date, md5) and the console output
#############################################################################

from __future__ import print_function
import argparse, contextlib, copy, csv, datetime, hashlib, importlib.util, io, json, os, sys, time
import numpy as np

VERSION = 'RADIA_IDCorrection_b v0.02b'
HERE = os.path.dirname(os.path.abspath(__file__))
MF_FILE = 'RADIA_MagicFinger_d.py'
SC_FILE = 'RADIA_SteeringCoils_a.py'

#Default finger settings (finger units of the SPS-II study, 2026-11-07); every key can be changed with --mf-config or --mf-set
#milp_nodes: deterministic stop of the MILP (same layout on every computer); milp_time is only a safety limit
MF_DEFAULTS = {'optimizer': {'xsym': 'both', 'x_gfr': 12.5, 'w_profile': 2.0, 'penalty': 1.e-6, 'max_magnets': 24, 'milp_nodes': 2000, 'milp_time': 3600.}}

#*********************************Small helpers
def read_table(_fn):
    with open(_fn) as f: r = list(csv.reader(f))
    return r[0], r[1:]

def read_dicts(_fn):
    with open(_fn) as f:
        rd = csv.DictReader(f); return rd.fieldnames, list(rd)

def write_dicts(_fn, _fields, _rows):
    with open(_fn, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=_fields); w.writeheader(); w.writerows(_rows)

def write_columns(_fn, _hdr, _cols):
    with open(_fn, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(_hdr); w.writerows(np.column_stack(_cols).tolist())

def gtag(_g): return 'g%g' % _g

def load_profiles(_prefix, _file='I1x'):
    """{gap: I1(x)} and x from PREFIX_I1x.csv (or _I1xBx.csv); columns g<gap>."""
    fn = '%s_%s.csv' % (_prefix, _file)
    if(not os.path.exists(fn)): raise SystemExit('file not found: %s' % fn)
    h, rows = read_table(fn)
    x = np.array([float(r[0]) for r in rows])
    P = {}
    for j, t in enumerate(h[1:]):
        try: P[float(t.lstrip('g'))] = np.array([float(r[1 + j]) for r in rows])
        except ValueError: pass
    return x, P

def load_onaxis(_prefix):
    """{gap: I1z_Tmm} from PREFIX_summary.csv."""
    fn = _prefix + '_summary.csv'
    if(not os.path.exists(fn)): raise SystemExit('file not found: %s' % fn)
    _, rows = read_dicts(fn)
    return {float(r['gap_mm']): float(r['I1z_Tmm']) for r in rows}

def load_kick(_prefix, _g, _x, _brho):
    """Dynamic equivalent integral -Brho*dx'(x, z=0) [T.mm] from the scaled kick map PREFIX_kick_g<gap>_kx.csv [T^2 m^2]."""
    fn = '%s_kick_g%g_kx.csv' % (_prefix, _g)
    if(not os.path.exists(fn)): raise SystemExit('kick map not found: %s (scale run C with RADIA_ScaleLength_b.py first)' % fn)
    with open(fn) as f: r = list(csv.reader(f))
    xk = np.array([float(v) for v in r[0][1:]]); zk = np.array([float(q[0]) for q in r[1:]])
    K = np.array([[float(v) for v in q[1:]] for q in r[1:]])
    if(_x.min() < xk.min() - 1e-9 or _x.max() > xk.max() + 1e-9):
        print('  note: kick map %s covers x = %g..%g mm only; the dynamic term is held constant outside' % (os.path.basename(fn), xk.min(), xk.max()))
    return -np.interp(_x, xk, K[int(np.argmin(abs(zk)))])/_brho*1.e3

def file_info(_fn):
    if(not os.path.exists(_fn)): return None
    with open(_fn, 'rb') as f: md5 = hashlib.md5(f.read()).hexdigest()
    st = os.stat(_fn)
    return {'file': os.path.relpath(_fn), 'bytes': st.st_size, 'modified': datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec='seconds'), 'md5': md5}

def load_module(_file, _name):
    spec = importlib.util.spec_from_file_location(_name, os.path.join(HERE, _file)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

class Tee(object):
    """Console output to the screen and the run log."""
    def __init__(self, *_s): self.s = _s
    def write(self, _t):
        for s in self.s: s.write(_t)
    def flush(self):
        for s in self.s: s.flush()

def run_tool(_module, _argv, _log):
    """Run the main() of a correction tool with the given arguments (as on the command line)."""
    print('\n$ python %s %s' % (_module.__file__ and os.path.basename(_module.__file__), ' '.join(_argv)), flush=True)
    old = sys.argv; sys.argv = [_module.__name__] + list(_argv)
    try: _module.main()
    finally: sys.argv = old
    import matplotlib.pyplot as plt; plt.close('all')

#*********************************1 Target
def model_offset(_a, _x, _gaps_all, _gaps_t):
    """Offset of the --relax-from model: on-axis D(0, g) at all gaps and D(x, g) at the target gaps."""
    xr, Pr = load_profiles(_a.offset_ref); Sr = load_onaxis(_a.offset_ref)
    bases = [(b, load_profiles(b)[1], load_onaxis(b), load_profiles(b)[0]) for b in _a.offset_base]
    ref = []   #(gap, D0, D(x) or None, source)
    for g in sorted(Sr):
        for b, Pb, Sb, xb in bases:
            if(g in Sb):
                D0 = Sb[g] - Sr[g]
                Dx = None
                if(g in Pb and g in Pr):
                    if(not np.allclose(xb, xr)): raise SystemExit('x grids of %s and %s differ' % (b, _a.offset_ref))
                    Dx = np.interp(_x, xr, Pb[g] - Pr[g])
                ref.append((g, D0, Dx, '%s - %s' % (os.path.basename(b), os.path.basename(_a.offset_ref)))); break
        else: print('  note: reference gap %g mm has no base run; skipped' % g)
    if(not ref): raise SystemExit('no common gap between --offset-ref and --offset-base')
    rg = np.array([r[0] for r in ref]); r0 = np.array([r[1] for r in ref])
    on = {}
    for g in _gaps_all:
        hit = [r for r in ref if abs(r[0] - g) < 1e-9]
        if(hit): on[g] = (hit[0][1], hit[0][3])
        else: on[g] = (float(np.interp(g, rg, r0)), 'interpolated' if rg.min() < g < rg.max() else 'held constant (outside %g..%g mm)' % (rg.min(), rg.max()))
    prof = {}
    withx = [r for r in ref if r[2] is not None]
    for g in _gaps_t:
        hit = [r for r in withx if abs(r[0] - g) < 1e-9]
        if(hit): prof[g] = (hit[0][2], 'reference profile')
        else:
            n = min(withx, key=lambda r: abs(r[0] - g))
            prof[g] = (n[2]*on[g][0]/n[1], 'profile of %g mm scaled to the on-axis offset' % n[0])
    return on, prof

def build_target(_a, _name, _tdir, _brho):
    x, Ps = load_profiles(_a.static); _, Bs = load_profiles(_a.static, 'I1xBx')
    fS, rS = read_dicts(_a.static + '_summary.csv')
    gaps_all = [float(r['gap_mm']) for r in rS]
    gaps_t = sorted(set([_a.opt_gap] + list(_a.eval_gaps or [])))
    for g in gaps_t:
        if(g not in Ps): raise SystemExit('target gap %g mm is not a column of %s_I1x.csv (gaps %s)' % (g, _a.static, ', '.join('%g' % v for v in sorted(Ps))))
    print('Target gaps: %s mm (fingers optimized at %g mm); static data: %d gaps %g..%g mm' % (', '.join('%g' % g for g in gaps_t), _a.opt_gap, len(gaps_all), min(gaps_all), max(gaps_all)))
    #Offset of the model
    on, prof = ({g: (0., 'none') for g in gaps_all}, {g: (np.zeros(len(x)), 'none') for g in gaps_t})
    if(_a.offset_ref):
        on, prof = model_offset(_a, x, gaps_all, gaps_t)
        print('Model offset D(0, g) [T.mm] (relax-from minus full relaxation):')
        for g in gaps_all: print('  %6g mm  %+.5f  (%s)' % (g, on[g][0], on[g][1]))
    write_dicts(os.path.join(_tdir, _name + '_offset.csv'), ['gap_mm', 'dI1z_Tmm', 'source'],
                [{'gap_mm': '%g' % g, 'dI1z_Tmm': '%.6g' % on[g][0], 'source': on[g][1]} for g in gaps_all])
    write_columns(os.path.join(_tdir, _name + '_offset_I1x.csv'), ['x_mm'] + [gtag(g) for g in gaps_t], [x] + [prof[g][0] for g in gaps_t])
    #Dynamic term
    dyn = {g: (load_kick(_a.kick, g, x, _brho) if _a.kick else np.zeros(len(x))) for g in gaps_t}
    write_columns(os.path.join(_tdir, _name + '_dynamic_I1x.csv'), ['x_mm'] + [gtag(g) for g in gaps_t], [x] + [dyn[g] for g in gaps_t])
    #Effective target
    eff = {}; rows = []; mrows = []
    i0 = int(np.argmin(abs(x))); sg = abs(x) <= _a.x_gfr + 1e-9
    print('%8s %10s %10s %10s %10s %12s   [T.mm]' % ('gap[mm]', 'static(0)', 'offset(0)', 'eff(0)', 'eff(-xg)', 'eff(+xg)'))
    for g in gaps_t:
        stat = Ps[g] - prof[g][0]
        e = stat + dyn[g]
        if(_a.dipole == 'coils'): e = e - e[i0]
        eff[g] = e
        row = dict(next(r for r in rS if abs(float(r['gap_mm']) - g) < 1e-9))
        row['I1z_Tmm'] = '0' if _a.dipole == 'coils' else repr(float(row['I1z_Tmm']) - on[g][0])
        rows.append(row)
        #normal multipoles B_n at r0 = 0.4*gap from a degree-6 fit of the effective profile within |x| <= x_gfr (skew 0)
        r0 = 0.4*g; c = np.polyfit(x[sg], e[sg], 6)[::-1]
        for n in range(1, 5):
            mrows.append({'gap_mm': g, 'method': 'circle', 'n': n, 'multipole': ['dipole', 'quadrupole', 'sextupole', 'octupole'][n-1],
                          'normal_b': '', 'skew_a': '', 'unit': '', 'r0_mm': r0, 'B_n_at_r0_Tmm': 0. if (n == 1 and _a.dipole == 'coils') else c[n-1]*r0**(n-1), 'A_n_at_r0_Tmm': 0.})
        xi = lambda v: e[int(np.argmin(abs(x - v)))]
        print('%8g %+10.4f %+10.4f %+10.4f %+10.4f %+12.4f' % (g, Ps[g][i0], prof[g][0][i0], e[i0], xi(-_a.x_gfr), xi(_a.x_gfr)))
    pre = os.path.join(_tdir, _name + '_eff')
    write_columns(pre + '_I1x.csv', ['x_mm'] + [gtag(g) for g in gaps_t], [x] + [eff[g] for g in gaps_t])
    write_columns(pre + '_I1xBx.csv', ['x_mm'] + [gtag(g) for g in gaps_t], [x] + [Bs[g] if g in Bs else np.zeros(len(x)) for g in gaps_t])
    write_dicts(pre + '_summary.csv', fS, rows)
    write_dicts(pre + '_multipoles.csv', list(mrows[0].keys()), mrows)
    #On-axis summary for the coils: static I1z minus the offset at all gaps (the dynamic kick vanishes on axis)
    rows2 = []
    for r in rS:
        q = dict(r); q['I1z_Tmm'] = repr(float(r['I1z_Tmm']) - on[float(r['gap_mm'])][0]); rows2.append(q)
    write_dicts(os.path.join(_tdir, _name + '_onaxis_summary.csv'), fS, rows2)
    print('Saved: %s_eff_{I1x,I1xBx,summary,multipoles}.csv, %s_onaxis_summary.csv, %s_offset.csv, %s_offset_I1x.csv, %s_dynamic_I1x.csv'
          % ((os.path.join('targets', _name),)*5))
    return gaps_t

#*********************************4 Summary, tables and figures
def shape_of(_fn, _xg):
    _, r = read_dicts(_fn)
    x = np.array([float(q['x_mm']) for q in r]); s = abs(x) <= _xg + 1e-9; i0 = int(np.argmin(abs(x)))
    b = np.array([float(q['I1z_before_Tmm']) for q in r]); a = np.array([float(q['I1z_after_Tmm']) for q in r])
    return x, b, a, float(abs(b - b[i0])[s].max()), float(abs(a - a[i0])[s].max()), float(b[i0]), float(a[i0])

CAPTURE = io.StringIO()   #console text of this run (solver lines for the summary)

def solver_info(_od, _name):
    """MILP status line and chosen solution of the latest automatic finger optimization (this run, else the log)."""
    txt = CAPTURE.getvalue()
    if('MILP ' not in txt):
        fn = os.path.join(_od, 'IDcorr_%s_log.txt' % _name)
        txt = open(fn).read() if os.path.exists(fn) else ''
    milp = [l.strip() for l in txt.splitlines() if l.strip().startswith('MILP ') and not l.strip().startswith('MILP (L1)')]
    best = [l.strip() for l in txt.splitlines() if l.strip().startswith('-> best:')]
    return {'milp': milp[-1] if milp else None, 'best': best[-1][len('-> best: '):] if best else None}

def summarize(_a, _name, _od, _gaps_t, _mfo, _sco, _cfg, _plot=True):
    lay = json.load(open(_mfo + '_layout.json'))
    des = json.load(open(_sco + '_design.json'))
    _, ff = read_dicts(_sco + '_feedforward_at_data.csv')
    shape = []
    for g in _gaps_t:
        fn = (_mfo if g == _a.opt_gap else '%s_at_%s' % (_mfo, gtag(g))) + '_I1.csv'
        _, _, _, sb, sa, b0, a0 = shape_of(fn, _a.x_gfr)
        shape.append({'gap_mm': g, 'optimization_gap': g == _a.opt_gap, 'shape_before_Tmm': sb, 'shape_after_Tmm': sa,
                      'onaxis_before_Tmm': b0, 'onaxis_after_fingers_Tmm': a0, 'file': os.path.basename(fn)})
    mags = [{'end': m['end'], 'jaw': m['jaw'], 'row': m['iy'] + 1, 'level': m['iz'] + 1, 'ix': m['ix'], 'x_mm': m['x_mm'], 'y_mm': m['y_mm'],
             'z_mm': m['z_mm'], 'magnetization': m['orient']} for m in lay['magnets']]
    mags.sort(key=lambda m: (m['end'] != 'up', m['jaw'] != 'upper', m['row'], m['level'], m['x_mm']))
    coils = {}
    for k, d in des['designs'].items():
        pw = d['power']; c = d['geometry']
        coils[k] = {'geometry_mm': c, 'y_up_mm': d['y_up'], 'y_down_mm': d['y_down'], 'turns': pw['N'], 'NI_design_At': d['NI_design'],
                    'I_design_A': pw['I'], 'J_A_per_mm2': pw['J'], 'P_per_coil_W': pw['P'], 'U_V': pw['U'], 'R_Ohm': pw['R'],
                    'copper_kg_per_coil': pw['mass_kg'], 'I1_per_At_Tmm': d['response_down']['I1'], 'nonuniformity': d['response']['dev'],
                    'strength_Tmm': d['NI_design']*abs(d['response_down']['I1']), 'constraint_penalty': d['penalty']}
    def col(k): return [float(r[k]) for r in ff] if ff and k in ff[0] else []
    S = {'tool': VERSION, 'date': datetime.datetime.now().isoformat(timespec='seconds'), 'name': _name,
         'inputs': {'static': _a.static, 'kick': _a.kick, 'offset_ref': _a.offset_ref, 'offset_base': _a.offset_base},
         'settings': {'energy_GeV': _a.energy, 'opt_gap_mm': _a.opt_gap, 'target_gaps_mm': _gaps_t, 'dipole': _a.dipole, 'x_gfr_mm': _a.x_gfr,
                      'dev_length_mm': _a.dev_length, 'coil_dist_mm': _a.coil_dist, 'finger_config': _cfg},
         'solver': solver_info(_od, _name),
         'fingers': {'n_magnets': len(mags), 'layout_file': os.path.basename(_mfo) + '_layout.json', 'magnets': mags},
         'shape': shape, 'coils': coils,
         'feedforward_at_data': {'gap_mm': col('gap_mm'), 'I1z_und_Tmm': col('I1z_und'), 'I1z_mf_Tmm': col('I1z_mf'), 'I1z_tot_Tmm': col('I1z_tot'),
                                 'I1x_tot_Tmm': col('I1x_tot'), 'H_up_A': col('H_up_I_A'), 'H_down_A': col('H_down_I_A'),
                                 'V_up_A': col('V_up_I_A'), 'V_down_A': col('V_down_I_A'), 'H_up_kick_urad': col('H_up_kick_urad'),
                                 'H_down_kick_urad': col('H_down_kick_urad')},
         'assumptions': ['corrector centre %g mm beyond the array ends' % _a.coil_dist, 'chamber clearances and coil limits: defaults of %s unless --sc-config/--sc-set' % SC_FILE,
                         'finger units directly at the array ends (finger grid of %s)' % MF_FILE, 'model data: final layouts and tables must be derived from the magnetic measurements']}
    pre = os.path.join(_od, 'IDcorr_' + _name)
    json.dump(S, open(pre + '_summary.json', 'w'), indent=1, default=float)
    write_dicts(pre + '_shape.csv', list(shape[0].keys()), shape)
    write_dicts(pre + '_magnets.csv', list(mags[0].keys()), mags)
    print('\nSummary (%s): %d finger magnets; %s; best: %s' % (_name, len(mags), S['solver']['milp'], S['solver']['best']))
    for s in shape: print('  gap %5g mm%s: max |I1z_eff(x) - I1z_eff(0)| in |x| <= %g mm  %.4f -> %.4f T.mm; on axis %+.4f -> %+.4f T.mm (fingers)'
                          % (s['gap_mm'], ' (opt)' if s['optimization_gap'] else '      ', _a.x_gfr, s['shape_before_Tmm'], s['shape_after_Tmm'], s['onaxis_before_Tmm'], s['onaxis_after_fingers_Tmm']))
    for k, c in coils.items(): print('  %s corrector: %d turns, %.4g At = %.3g A design, %.3g W per coil, %.3g T.mm' % (k, c['turns'], c['NI_design_At'], c['I_design_A'], c['P_per_coil_W'], c['strength_Tmm']))
    if(_plot): figures(_a, _name, pre, _gaps_t, _mfo, _sco, lay, ff)
    print('Saved: %s_summary.json, _shape.csv, _magnets.csv%s' % (os.path.relpath(pre), ', _layout.png, _profile.png, _feedforward.png' if _plot else ''))
    return S

def figures(_a, _name, _pre, _gaps_t, _mfo, _sco, _lay, _ff):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    INK, GRID = '#2b2b2b', '#cfcdc6'
    #Layout: x-z projection at both ends
    g = _lay['config']['grid']; m = _lay['config']['magnet']; gap = _lay['gap_mm']; d = m['diameter']; h = m['height']
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    shades = ['#1f4e79', '#4f81bd', '#9dc3e6']
    for k, end in enumerate(['up', 'down']):
        ax = axs[k]; ax.axhspan(-gap/2, gap/2, color='#f3f2ee', lw=0)
        for iy in range(g['ny']):
            nxr = g['nx'] - (1 if (g['rows'] == 'stagger' and iy % 2) else 0)
            for ix in range(nxr):
                for iz in range(g['nz']):
                    x = (ix - (nxr - 1)/2.)*g['px']
                    for sj in (1, -1):
                        z = sj*(gap/2 + g['clear'] + h/2 + iz*(h + g['spacer']))
                        ax.add_patch(plt.Rectangle((x - d/2, z - h/2), d, h, fill=False, ec=GRID, lw=0.5))
        for q in _lay['magnets']:
            if(q['end'] != end): continue
            ax.add_patch(plt.Rectangle((q['x_mm'] - d/2, q['z_mm'] - h/2), d, h, color=shades[min(q['iy'], 2)], ec=INK, lw=0.5))
            s = 1.6 if q['orient'] == '+z' else -1.6
            ax.annotate('', xy=(q['x_mm'], q['z_mm'] + s), xytext=(q['x_mm'], q['z_mm'] - s), arrowprops=dict(arrowstyle='-|>', color='white', lw=1.0, mutation_scale=7))
        ax.set_xlim(-(g['nx']/2.)*g['px'] - 3, (g['nx']/2.)*g['px'] + 3); ax.set_ylim(-gap/2 - g['clear'] - g['nz']*(h + g['spacer']) - 2, gap/2 + g['clear'] + g['nz']*(h + g['spacer']) + 2)
        ax.set_aspect('equal'); ax.set_xlabel('x (mm)'); ax.set_ylabel('z (mm)')
        ax.set_title('%s: %s end (%d magnets)' % (_name, 'upstream' if end == 'up' else 'downstream', sum(1 for q in _lay['magnets'] if q['end'] == end)))
        ax.text(0, 0, 'gap %g mm' % gap, ha='center', va='center', fontsize=7, color='#6b6b6b')
    from matplotlib.patches import Patch
    hs = [Patch(color=shades[i], label='row %d' % (i + 1)) for i in range(min(g['ny'], 3))] + [Patch(fill=False, ec=GRID, label='available slot')]
    fig.legend(handles=hs, loc='lower center', ncol=len(hs), fontsize=7.5); fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(_pre + '_layout.png', dpi=150); plt.close(fig)
    #Effective integral before / after
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    cols = plt.get_cmap('Blues')(np.linspace(0.5, 0.95, len(_gaps_t)))
    for gg, cc in zip(_gaps_t, cols):
        x, b, a, _, _, _, _ = shape_of((_mfo if gg == _a.opt_gap else '%s_at_%s' % (_mfo, gtag(gg))) + '_I1.csv', _a.x_gfr)
        i0 = int(np.argmin(abs(x))); s = abs(x) <= 17.5 + 1e-9
        ax.plot(x[s], b[s], ls='--', lw=1.1, color=cc); ax.plot(x[s], (a - a[i0])[s], 'o-', ms=3, color=cc, label='gap %g mm%s' % (gg, ' (opt.)' if gg == _a.opt_gap else ''))
    ax.axvspan(-_a.x_gfr, _a.x_gfr, color='#f3f2ee', zorder=0, lw=0); ax.axhline(0, color='#9a9a9a', lw=0.6)
    ax.set_xlabel('x (mm)'); ax.set_ylabel('effective I1z (T·mm)'); ax.set_title('%s: effective first integral' % _name)
    ax.legend(fontsize=7, title='dashed: uncorrected\nsolid: corrected, on-axis value\nremoved by the correctors', title_fontsize=6.5)
    fig.tight_layout(); fig.savefig(_pre + '_profile.png', dpi=150); plt.close(fig)
    #Feed-forward
    T = {k: np.array([float(r[k]) for r in _ff]) for k in _ff[0]}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    axs[0].plot(T['gap_mm'], T['I1z_und'], 'o-', ms=3, label='device (on-axis target)'); axs[0].plot(T['gap_mm'], T['I1z_mf'], 's:', ms=3, label='magic fingers')
    axs[0].plot(T['gap_mm'], T['I1z_tot'], '^-', ms=3, color=INK, label='total, cancelled by the correctors'); axs[0].axhline(0, color='#9a9a9a', lw=0.6)
    axs[0].set_xlabel('gap (mm)'); axs[0].set_ylabel('I1z (T·mm)'); axs[0].set_title('On-axis first integral'); axs[0].legend(fontsize=7)
    for k, c in [('H', 'C0'), ('V', 'C1')]:
        if(k + '_up_I_A' in T):
            axs[1].plot(T['gap_mm'], 1e3*T[k + '_up_I_A'], 'o-', ms=3, color=c, label=k + ' upstream'); axs[1].plot(T['gap_mm'], 1e3*T[k + '_down_I_A'], 's--', ms=3, color=c, label=k + ' downstream')
    axs[1].axhline(0, color='#9a9a9a', lw=0.6); axs[1].set_xlabel('gap (mm)'); axs[1].set_ylabel('current per coil (mA)'); axs[1].set_title('Feed-forward currents'); axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(_pre + '_feedforward.png', dpi=150); plt.close(fig)

#*********************************Main
def main():
    p = argparse.ArgumentParser(description='Field-integral correction of an insertion device: effective target, magic fingers, steering correctors, feed-forward, report tables.')
    p.add_argument('--static', help='field-code prefix of the static integrals (run A): PREFIX_I1x.csv, _I1xBx.csv, _summary.csv')
    p.add_argument('--kick', help='prefix of the scaled kick maps (run C): PREFIX_kick_g<gap>_kx.csv; omit for a static-only target')
    p.add_argument('--offset-ref', help='full-relaxation reference prefix (model offset of --relax-from runs); omit for measured data')
    p.add_argument('--offset-base', nargs='+', default=[], help='--relax-from run prefixes compared with --offset-ref (first one with the gap is used)')
    p.add_argument('--energy', type=float, default=3.0, help='electron energy [GeV] (Brho = 3.33564*E; default 3)')
    p.add_argument('--opt-gap', type=float, help='gap at which the fingers are optimized [mm] (operating gap)')
    p.add_argument('--eval-gaps', type=float, nargs='*', default=None, help='other target gaps where the fixed layout is checked (default: all other kick-map gaps of the static data)')
    p.add_argument('--dipole', choices=['fingers', 'coils'], default='fingers', help='fingers: the fingers also cancel the on-axis I1 at --opt-gap (default); coils: fingers correct the shape only')
    p.add_argument('--x-gfr', type=float, default=12.5, help='horizontal region corrected by the fingers and used for the shape figures [mm] (default 12.5)')
    p.add_argument('--dev-length', type=float, help='magnetic length of the device [mm] (finger and coil positions)')
    p.add_argument('--per', type=float); p.add_argument('--nper', type=int)
    p.add_argument('--coil-dist', type=float, default=300., help='distance from the array end to the corrector [mm] (default 300)')
    p.add_argument('--mf-config', help='JSON merged into the finger configuration (see --write-config)')
    p.add_argument('--mf-set', nargs='+', default=[], metavar='KEY=VALUE', help='optimizer settings, e.g. penalty=1e-5 max_magnets=16')
    p.add_argument('--mf-args', default='', help='further options passed to RADIA_MagicFinger_d.py, e.g. "--anneal 100000"')
    p.add_argument('--sc-config', help='JSON configuration of RADIA_SteeringCoils_a.py (coil geometry and limits)')
    p.add_argument('--sc-set', nargs='+', default=[], metavar='KEY=VALUE', help='coil limits, e.g. zmin=12 jmax=1.5')
    p.add_argument('--sc-args', default='', help='further options passed to RADIA_SteeringCoils_a.py, e.g. "--planes H"')
    p.add_argument('--steps', nargs='+', choices=['target', 'fingers', 'coils', 'summary'], default=['target', 'fingers', 'coils', 'summary'], help='steps to run (default all)')
    p.add_argument('--name', help='name of the outputs (default: --static prefix without a trailing _A)')
    p.add_argument('--outdir', help='output folder (default IDcorr_<name>)')
    p.add_argument('--no-figures', action='store_true', help='skip the report figures of step 4')
    p.add_argument('--write-config', metavar='FILE', help='write the finger configuration of this tool (RADIA_MagicFinger_d defaults + the default finger settings) and exit')
    a = p.parse_args()

    mf = load_module(MF_FILE, 'RADIA_MagicFinger_d')
    cfg = copy.deepcopy(mf.DEFAULT_CONFIG); mf.deep_update(cfg, copy.deepcopy(MF_DEFAULTS))
    if(a.mf_config): mf.deep_update(cfg, json.load(open(a.mf_config)))
    for s in a.mf_set:
        k, v = s.split('=', 1)
        if(k not in cfg['optimizer']): raise SystemExit('unknown optimizer key %s (choose from %s)' % (k, ', '.join(cfg['optimizer'])))
        try: cfg['optimizer'][k] = json.loads(v)
        except ValueError: cfg['optimizer'][k] = v
    cfg['optimizer']['x_gfr'] = a.x_gfr if not any(s.startswith('x_gfr=') for s in a.mf_set) else cfg['optimizer']['x_gfr']
    if(a.write_config): json.dump(cfg, open(a.write_config, 'w'), indent=1); print('Finger configuration written to', a.write_config); return
    if(not a.static or a.opt_gap is None): p.error('--static and --opt-gap are required')
    if(a.offset_ref and not a.offset_base): p.error('--offset-ref needs --offset-base')
    if(a.dev_length is None and a.per and a.nper): a.dev_length = a.per*a.nper
    if(a.dev_length is None): p.error('give the magnetic length: --dev-length L (or --per and --nper)')
    name = a.name or (os.path.basename(a.static)[:-2] if a.static.endswith('_A') else os.path.basename(a.static))
    od = a.outdir or 'IDcorr_' + name; tdir = os.path.join(od, 'targets')
    os.makedirs(tdir, exist_ok=True)
    if(a.eval_gaps is None):   #the other gaps of the kick-map run (its summary; stale kick files of other runs are ignored)
        _, Ps = load_profiles(a.static)
        kg = sorted(load_onaxis(a.kick)) if a.kick else sorted(Ps)
        a.eval_gaps = [g for g in kg if g != a.opt_gap and g in Ps]
    brho = 3.33564*a.energy

    logf = open(os.path.join(od, 'IDcorr_%s_log.txt' % name), 'a' if a.steps != p.get_default('steps') else 'w')
    out0 = sys.stdout; sys.stdout = Tee(out0, logf, CAPTURE)
    try:
        t0 = time.time()
        print('%s, %s' % (VERSION, datetime.datetime.now().isoformat(timespec='seconds')))
        print('$ python %s %s' % (os.path.basename(__file__), ' '.join(sys.argv[1:])))
        print('Correction tools: %s, %s (run unchanged)' % (MF_FILE, SC_FILE))
        files = [a.static + s for s in ('_I1x.csv', '_I1xBx.csv', '_summary.csv')]
        if(a.kick): files += ['%s_kick_g%g_kx.csv' % (a.kick, g) for g in sorted(set([a.opt_gap] + a.eval_gaps))]
        for b in ([a.offset_ref] if a.offset_ref else []) + a.offset_base: files += [b + '_I1x.csv', b + '_summary.csv']
        print('Input files:')
        for f in files:
            fi = file_info(f); print('  %-40s %s' % (f, ('%8d bytes  %s  md5 %s' % (fi['bytes'], fi['modified'], fi['md5'])) if fi else 'MISSING'))
        print('Device %s: L = %g mm, Brho = %.5g T.m (%g GeV); fingers correct %s within |x| <= %g mm'
              % (name, a.dev_length, brho, a.energy, 'shape and on-axis I1' if a.dipole == 'fingers' else 'the shape only', a.x_gfr))
        gaps_t = sorted(set([a.opt_gap] + a.eval_gaps))
        eff = os.path.join(tdir, name + '_eff')
        if('target' in a.steps):
            print('\n=== 1 Effective target ==='); gaps_t = build_target(a, name, tdir, brho)
        cfgfn = os.path.join(od, 'mf_config_used.json'); json.dump(cfg, open(cfgfn, 'w'), indent=1)
        mfo = os.path.join(od, 'MF_%s_%s' % (name, gtag(a.opt_gap)))
        common = ['--dev-length', '%g' % a.dev_length, '--config', cfgfn, '--energy', '%g' % a.energy, '--no-plot'] + a.mf_args.split()
        if('fingers' in a.steps):
            print('\n=== 2 Magic fingers: optimized at %g mm, evaluated at %s mm ===' % (a.opt_gap, ', '.join('%g' % g for g in a.eval_gaps)))
            run_tool(mf, ['--data', eff, '--case', gtag(a.opt_gap)] + common + ['--out', mfo], logf)
            for g in a.eval_gaps:
                run_tool(mf, ['--data', eff, '--case', gtag(g)] + common + ['--mode', 'manual', '--layout', mfo + '_layout.json', '--out', '%s_at_%s' % (mfo, gtag(g))], logf)
        sco = os.path.join(od, 'SC_' + name)
        if('coils' in a.steps):
            print('\n=== 3 Steering correctors and feed-forward ===')
            sc = load_module(SC_FILE, 'RADIA_SteeringCoils_a')
            argv = ['--data', os.path.join(tdir, name + '_onaxis'), '--mf-layout', mfo + '_layout.json', '--dev-length', '%g' % a.dev_length,
                    '--coil-dist', '%g' % a.coil_dist, '--energy', '%g' % a.energy, '--no-plot', '--out', sco]
            if(a.sc_config): argv += ['--config', a.sc_config]
            if(a.sc_set): argv += ['--set'] + a.sc_set
            run_tool(sc, argv + a.sc_args.split(), logf)
        if('summary' in a.steps):
            print('\n=== 4 Summary, tables and figures ===')
            summarize(a, name, od, gaps_t, mfo, sco, cfg, not a.no_figures)
        print('\nDone in %.1f s; outputs in %s' % (time.time() - t0, od))
    finally:
        sys.stdout = out0; logf.close()

if __name__ == '__main__':
    main()
