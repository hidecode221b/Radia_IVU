#!/usr/bin/env python3
"""
RADIA_U4OptPresets_b.py  (v0.02b, 2026-11-25; generic version of RADIA_U4OptPresets_a.py)

U4Opt v3 presets of insertion devices from the Radia gap scans (run A, PREFIX_summary.csv of the field codes).

For each device the field model of U4Opt,  B(g) = a exp[(g/lu)(b + c g/lu)]  (magnet 'Custom'),
is fitted (least squares in ln B) to the calculated field versus gap of the full-length Radia model:
  - undulators (field Beff): the effective field B_eff (K_eff = 0.09337 B_eff lu), so that U4Opt gives the harmonic
    energies of the Radia model;
  - wigglers (field Bz0): the peak field B_z0, so that the critical energy 0.665 E^2 B_z0 matches.
The preset is a U4Opt 'full' preset: ring parameters (a U4Opt ring preset, --ring, with optional overrides) + the device:
L = N lu exactly (U4Opt uses N = floor(L/lu)), gap range of the scan, validity window gl_min..gl_max of the fit,
target K at the minimum gap (K_auto), tuning from K_tune_min = max(K at the largest gap, --ktmin).
Each preset is read back with U4Opt (Params.load + model.field/target_K) and compared with the Radia data.

Devices (--dev, one or more):  NAME:PREFIX:PERIOD_MM:NPER:GAP_MIN:GAP_OP[:Beff|Bz0]
  PREFIX = run-A prefix (PREFIX_summary.csv), field Beff (undulator, default) or Bz0 (wiggler).
Outputs (--outdir, default U4Opt_presets):
  <RING>_<NAME>.json      U4Opt full preset (ring and ID names are taken from the file name by U4Opt)
  <NAME>_K_vs_gap.csv     Radia field / K versus gap and the U4Opt model values (check table)
  presets_check.csv       fit coefficients, largest relative field error, K at minimum gap, E1 / Ec
  README.txt              how to use the presets
Optional --copy-to <U4Opt Python/presets> copies the presets there so that the GUI lists them.

Usage:
  python RADIA_U4OptPresets_b.py --u4opt <U4Opt>/Python --ring <ring preset> \
         --dev HybT:HybT_49_A:20:49:5:6 PPMT:PPMT_M4_49_A:20:49:5:6 --outdir U4Opt_presets
  (beam and optics overrides: --energy --current --emit-x --coupling --sige --beta-x --beta-y --eta-x)
"""
import argparse, csv, os, shutil, sys, datetime
import numpy as np

VERSION = 'v0.02b'


def fit_exp(g, B, lu, w0):
    """Weighted least squares of ln B = ln a + b u + c u^2, u = g/lu (first point = minimum gap, weight w0)."""
    u = np.asarray(g) / lu
    w = np.ones_like(u); w[0] = w0
    A = np.column_stack([np.ones_like(u), u, u ** 2]) * w[:, None]
    coef, *_ = np.linalg.lstsq(A, np.log(B) * w, rcond=None)
    return float(np.exp(coef[0])), float(coef[1]), float(coef[2])


def parse_dev(s):
    f = s.split(':')
    if len(f) not in (6, 7): raise SystemExit('--dev %s: expected NAME:PREFIX:PERIOD_MM:NPER:GAP_MIN:GAP_OP[:Beff|Bz0]' % s)
    fld = f[6] if len(f) == 7 else 'Beff'
    if fld not in ('Beff', 'Bz0'): raise SystemExit('--dev %s: field must be Beff or Bz0' % s)
    return dict(name=f[0], pre=f[1], lu=float(f[2]), N=int(f[3]), gmin=float(f[4]), gop=float(f[5]), fld=fld)


def main():
    ap = argparse.ArgumentParser(description='U4Opt v3 presets of insertion devices from the Radia gap scans (run A)')
    ap.add_argument('--u4opt', required=True, help='U4Opt v3 Python folder (with the u4opt package)')
    ap.add_argument('--dev', nargs='+', required=True, help='NAME:PREFIX:PERIOD_MM:NPER:GAP_MIN:GAP_OP[:Beff|Bz0]')
    ap.add_argument('--ring', required=True, help='U4Opt ring preset (beam and optics; see u4opt.params.RING_PRESETS)')
    for k, h in (('energy', 'E [GeV]'), ('current', 'I [A]'), ('emit_x', 'horizontal emittance [m rad]'), ('coupling', 'emittance coupling'),
                 ('sige', 'relative energy spread'), ('beta_x', 'beta_x at the device [m]'), ('beta_y', 'beta_y at the device [m]'), ('eta_x', 'dispersion [m]')):
        ap.add_argument('--' + k.replace('_', '-'), type=float, default=None, help='override the ring preset: ' + h)
    ap.add_argument('--rp', default='.', help='folder with the Radia run-A summaries (default: current)')
    ap.add_argument('--outdir', default='U4Opt_presets')
    ap.add_argument('--copy-to', default=None, help='also copy the presets into this folder (e.g. <U4Opt>/Python/presets)')
    ap.add_argument('--phase-err', type=float, default=0.0, help='rms phase error written into the presets (deg, default 0 = ideal)')
    ap.add_argument('--ktmin', type=float, default=0.25, help='fit range and lowest tuning K: gaps with K >= KTMIN (default 0.25)')
    ap.add_argument('--w0', type=float, default=10.0, help='weight of the minimum-gap point in the fit (default 10)')
    a = ap.parse_args()
    sys.path.insert(0, a.u4opt)
    from u4opt import Params, model
    from u4opt.params import RING_PRESETS
    from u4opt import physics as ph
    if a.ring not in RING_PRESETS: raise SystemExit('ring preset %s not in U4Opt (%s)' % (a.ring, ', '.join(RING_PRESETS)))
    over = {'E': a.energy, 'I': a.current, 'emit_x': a.emit_x, 'coupling': a.coupling, 'sigE': a.sige,
            'beta_x': a.beta_x, 'beta_y': a.beta_y, 'eta_x': a.eta_x}
    os.makedirs(a.outdir, exist_ok=True)
    rows = []
    for d in map(parse_dev, a.dev):
        name, pre, lu, N, gmin, gop, fld = d['name'], d['pre'], d['lu'], d['N'], d['gmin'], d['gop'], d['fld']
        R = sorted(csv.DictReader(open(os.path.join(a.rp, pre + '_summary.csv'))), key=lambda r: float(r['gap_mm']))
        R = [r for r in R if float(r['gap_mm']) >= gmin - 1e-9]
        g = np.array([float(r['gap_mm']) for r in R]); B = np.array([abs(float(r['Beff_T' if fld == 'Beff' else 'Bz0_T'])) for r in R])
        keep = 0.09337 * B * lu >= a.ktmin; keep[0] = True; g, B = g[keep], B[keep]      # useful tuning range only
        A_, b_, c_ = fit_exp(g, B, lu, a.w0)
        p = Params()
        for k, v in RING_PRESETS[a.ring].items(): setattr(p, k, v)
        for k, v in over.items():
            if v is not None: setattr(p, k, v)
        p.ring, p.id_name = a.ring, name
        p.L = round(N * lu / 1000.0, 6); p.mode = 'planar'; p.photon_model = 'kim'; p.phase_err = a.phase_err
        p.magnet = 'Custom'; p.a, p.b, p.c = A_, b_, c_
        p.gl_min, p.gl_max = g.min() / lu * 0.999, g.max() / lu * 1.001
        p.gap_min, p.gap_max, p.gap_pts = float(gmin), float(g.max()), 4
        p.lu_t = lu; p.K_auto = True
        Kmin_gap = float(ph.K_from_B(B[0], lu)); Kmax_gap = float(ph.K_from_B(B[-1], lu))
        p.K_t = round(Kmin_gap, 4); p.K_tune_min = round(max(Kmax_gap, a.ktmin), 4); p.tune_pts = 201
        p.lu_min, p.lu_max, p.lu_pts = round(0.7 * lu, 1), round(1.3 * lu, 1), 71
        p.K_min, p.K_max, p.K_pts = round(max(0.1, p.K_tune_min), 2), round(Kmin_gap * 1.1, 2), 21
        wig = fld == 'Bz0'
        if wig:     # wiggler: show the multipole-wiggler (and BM) spectrum
            p.n_har, p.tune_und, p.tune_mpw, p.tune_bm = 7, False, True, True
            p.eph_min, p.eph_max = 1.0, 100.0
        else:
            p.n_har, p.tune_und, p.tune_mpw, p.tune_bm = 7, True, False, False
            p.eph_min, p.eph_max = (0.01, 10.0) if lu > 40 else (0.1, 50.0)
        fn = os.path.join(a.outdir, '%s_%s.json' % (a.ring, name))
        p.save(fn)
        q = Params.load(fn)                                  # read back with U4Opt and compare
        Bm = model.field(q, g, lu); err = np.max(np.abs(Bm / B - 1))
        Kt = model.target_K(q); n1 = 'Ec' if wig else 'E1'
        e1 = float(ph.critical_energy(q.E, ph.B_from_K(Kt, lu))) if wig else float(ph.photon_energy(lu, Kt, 1, q.E))
        with open(os.path.join(a.outdir, '%s_K_vs_gap.csv' % name), 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['gap_mm', 'B_radia_T (%s)' % fld, 'K_radia', 'B_u4opt_T', 'K_u4opt', 'rel_err'])
            for gi, bi, bm in zip(g, B, Bm):
                w.writerow(['%g' % gi, '%.5f' % bi, '%.4f' % (0.09337 * bi * lu), '%.5f' % bm, '%.4f' % (0.09337 * bm * lu), '%+.4f' % (bm / bi - 1)])
        rows.append(dict(file=os.path.basename(fn), id=name, source=pre, field=fld, period_mm=lu, N=N, L_m=q.L,
                         gap_min_mm=gmin, gap_op_mm=gop, gap_max_mm=float(g.max()), a=A_, b=b_, c=c_, max_rel_err=err,
                         K_at_gap_min=Kt, K_tune_min=q.K_tune_min, quantity=n1, value_keV=e1, N_u4opt=float(ph.n_periods(q.L, lu)),
                         E_GeV=q.E, beta_x=q.beta_x, beta_y=q.beta_y, eta_x=q.eta_x))
        print('%-10s %-5s a %.4f b %+.4f c %+.4f  max |dB/B| %.2f %%  K(%g mm) %.3f  %s %.4g keV  N %d' % (
            name, fld, A_, b_, c_, 100 * err, gmin, Kt, n1, e1, ph.n_periods(q.L, lu)))
    with open(os.path.join(a.outdir, 'presets_check.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
    write_readme(a, rows)
    if a.copy_to:
        for r in rows: shutil.copy(os.path.join(a.outdir, r['file']), os.path.join(a.copy_to, r['file']))
        print('Copied %d presets to %s' % (len(rows), a.copy_to))
    print('Saved: %d presets, *_K_vs_gap.csv, presets_check.csv and README.txt in %s' % (len(rows), a.outdir))


def write_readme(a, rows):
    r0 = rows[0]
    L = ['U4Opt v3 presets from Radia gap scans                       %s, RADIA_U4OptPresets_b.py %s' % (datetime.date.today().isoformat(), VERSION), '',
         'Use: open U4Opt v3 (python main.py --preset <file>, or File > Load preset in the GUI; the file name gives the ring and the',
         'device name). "python main.py --summary <file>" prints the device at its minimum gap.', '',
         'Contents of each preset (U4Opt "full" preset):',
         '  ring  : U4Opt ring preset "%s" with the overrides given on the command line (E %.3g GeV, beta_x/beta_y %.4g/%.4g m, eta_x %.4g m).' % (
             a.ring, r0['E_GeV'], r0['beta_x'], r0['beta_y'], r0['eta_x']),
         '  device: period lu_t, length L = N lu (U4Opt uses N = floor(L/lu)), planar.',
         '          Field model "Custom": B(g) = a exp[(g/lu)(b + c g/lu)], fitted to the Radia model of the full device over the',
         '          gaps with K >= %g (minimum gap weighted, so that K at the minimum gap is reproduced). Undulators: effective field' % a.ktmin,
         '          (K_eff, gives the harmonic energies); wigglers: peak field (gives the critical energy).',
         '          gap_min = minimum gap (target K = K at gap_min); gap_max = largest fitted gap;',
         '          gl_min..gl_max = range of the fit (outside it U4Opt marks the model as extrapolated).',
         '          Tuning curves from K_tune_min to K(gap_min). Phase error %g deg.' % a.phase_err, '',
         'Not included: magnetic errors other than the phase error, field-integral correction, force-compensation arrays',
         '(they do not change the field of the main arrays), operation limits of the gap drive.', '',
         '%-30s %-6s %4s %7s %9s %8s %8s %8s %9s' % ('File', 'Period', 'N', 'L [m]', 'gap [mm]', 'K(min)', 'E1/Ec', '[keV]', 'fit err')]
    for r in rows:
        L.append('%-30s %6g %4d %7.3f %4g-%-4g %8.3f %8s %8.4g %8.2f%%' % (r['file'], r['period_mm'], r['N'], r['L_m'], r['gap_min_mm'], r['gap_max_mm'],
                                                                     r['K_at_gap_min'], r['quantity'], r['value_keV'], 100 * r['max_rel_err']))
    L += ['', 'Check files: <NAME>_K_vs_gap.csv (Radia and U4Opt field and K versus gap), presets_check.csv (fit coefficients).']
    open(os.path.join(a.outdir, 'README.txt'), 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
