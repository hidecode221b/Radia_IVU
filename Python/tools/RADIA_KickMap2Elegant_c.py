#!/usr/bin/env python
# RADIA_KickMap2Elegant_c.py  (v0.03c, 2026-11-24)
#
# Convert the kick maps of the field codes (RADIA_HybTemplate_mpi4py.py, RADIA_PPMTemplate_mpi4py.py, and the SPS-II codes they
# come from; also the copies scaled by RADIA_ScaleLength_b) into SDDS files for the elegant element UKICKMAP, write a lattice snippet per device, and write a plain
# CSV + PNG copy of every map for inspection (in case an SDDS file is not read as expected).
#
# Changes from v0.02b: optional smoothing along x (--smooth-period P [mm], off by default) against the mesh ripple of the hybrid
# models. Radia magnetizes each pole cell uniformly, so with npx cells across a pole of width w the field near the pole surface
# carries a ripple of period P = w/(2 npx) (e.g. 46/12 = 3.83 mm for a 46 mm wide pole with npx = 6),
# decaying as exp(-2 pi d/P) with the distance d from the pole: about 0.5-1.5 urad in the map rows nearest the poles at small
# gaps, a few 0.01 urad on the mid-plane. The smoothing is a running mean over exactly one period P along x (exact average of the
# linear interpolant), which removes a ripple of period P and its harmonics completely and changes a smooth kick by about
# P^2/24 times its second derivative. It is applied identically to xpFactor, ypFactor and B2int (a linear filter along x
# commutes with d/dx and d/dy, so the two kicks stay derivatives of one smoothed potential), with full weight for
# |x| <= --smooth-xmax and a cosine taper to the raw map at --smooth-xmax + --smooth-taper, so the pole-edge field near
# |x| = w/2 is kept unchanged. The inspection plot shows the raw edge row for comparison; the check file gives the rms ripple
# removed and the estimated bias |B(f) - B(B(f))| within the BSC (B = running mean). Use --smooth-period poleWidth/(2 npx); a finer pole mesh (--set npx=12) in the field code halves P and
# removes the mid-plane ripple but not all of it near the poles (SPS-II hybrids: 0.07-0.5 urad rms left at the edge rows; the
# smoothed 6- and 12-cell maps agreed within 0.02-0.07 urad rms inside +-12 mm).
# Changes from v0.01a: inspection copies (--inspect-dir, default <outdir>/inspect); each SDDS file is read back and compared with
# the source map (sdds_readback_max_rel in the check file); grid checks (uniform, sorted, x fastest); optional --label written
# into the SDDS description and the lattice file. Output names are given by --name (e.g. HYBT, PPMT).
#
# Input:  PREFIX_kick_g<gap>.txt  - Radia / Elleaume kick-map text format: header (length [m], NX, NZ), then three START blocks:
#         horizontal kick [T^2 m^2], vertical kick [T^2 m^2], integrated squared field [T^2 m]; in each block the first line holds
#         the x grid [m] and every further line a z value [m] followed by NX values.
# Output (in --outdir):
#   <name>_g<gap>.sdds   ASCII SDDS, one page: columns x, y [m] (y = vertical), xpFactor, ypFactor [T^2 m^2] and B2int [T^2 m],
#                        rows ordered with x varying fastest; parameters Device, Label, Gap, Length, Periods, Source.
#   <name>.lte           UKICKMAP elements, one per gap (L, N_KICKS, PERIODS, INPUT_FILE); FIELD_FACTOR 1.
#   <name>_check.csv     per gap: grid, vertical focal length and horizontal kick at x = 10 / +-12 mm from the map (kick = F/(B rho)^2),
#                        to compare with the field-code summary (dyn_fz_m), and the SDDS read-back difference.
# Inspection copies (in --inspect-dir):
#   <name>_g<gap>.csv    the same rows as the SDDS file (x fastest), in mm and with the kick angles in urad at --energy.
#   <name>_g<gap>.png    (a) horizontal and (b) vertical kick maps, (c) horizontal kick vs x and (d) vertical kick vs y.
# The maps contain the second-order (wiggling) kick only. The static first integral of the device is cancelled by the steering
# correctors and the magic fingers (correction/) and is not part of the map.
#
# Example (with smoothing, separate folder):
#   python RADIA_KickMap2Elegant_c.py --in HybT_49_C --name HYBT --periods 49 --smooth-period 3.8333 --outdir kickmaps_smooth
# Example:
#   python RADIA_KickMap2Elegant_c.py --in PPMT_M4_49_C --name PPMT --periods 49 --label "<straight; device>" --outdir kickmaps
import argparse, glob, os, re, sys, csv
import numpy as np

VERSION = 'v0.03c'

def read_kick(fn):
    L = [l.rstrip('\n') for l in open(fn)]
    head = [l for l in L if l.startswith('#')]
    vals = [l for l in L if l.strip() and not l.startswith('#')]
    length = float(vals[0]); nx = int(vals[1]); nz = int(vals[2])
    blocks = []; i = 3
    while i < len(vals):
        if vals[i].strip() == 'START':
            x = np.array([float(v) for v in vals[i + 1].split()])
            rows = [[float(v) for v in vals[i + 2 + k].split()] for k in range(nz)]
            z = np.array([r[0] for r in rows]); d = np.array([r[1:] for r in rows])
            if d.shape != (nz, nx) or len(x) != nx: raise ValueError('%s: block shape %s, expected (%d, %d)' % (fn, d.shape, nz, nx))
            o = np.argsort(z); blocks.append((x, z[o], d[o])); i += 2 + nz
        else: i += 1
    if len(blocks) < 2: raise ValueError('%s: fewer than two START blocks' % fn)
    x = blocks[0][0]; o = np.argsort(x)
    sx = lambda a: a[:, o]
    return {'length': length, 'nx': nx, 'nz': nz, 'x': x[o], 'z': blocks[0][1], 'kx': sx(blocks[0][2]), 'kz': sx(blocks[1][2]),
            'b2': sx(blocks[2][2]) if len(blocks) > 2 else np.zeros((nz, nx)), 'title': head[1][1:].strip() if len(head) > 1 else ''}

def running_mean(x, f, P):
    """mean of the linear interpolant of f(x) over [x - P/2, x + P/2] (x uniform, rows of f along x); ends: window clipped."""
    F = np.concatenate([np.zeros((f.shape[0], 1)), np.cumsum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(x), axis=1)], axis=1)   # integral
    def I(xx):                                     # integral of the interpolant from x[0] to xx (vectorised over xx)
        xx = np.clip(xx, x[0], x[-1]); i = np.clip(np.searchsorted(x, xx) - 1, 0, len(x) - 2); t = xx - x[i]; h = x[i + 1] - x[i]
        fi, fj = f[:, i], f[:, i + 1]
        return F[:, i] + fi * t + 0.5 * (fj - fi) * t ** 2 / h
    lo = np.clip(x - P / 2, x[0], x[-1]); hi = np.clip(x + P / 2, x[0], x[-1])
    return (I(hi) - I(lo)) / (hi - lo)

def smooth_map(K, P_mm, xmax_mm, taper_mm):
    x = K['x'] * 1e3; ax = np.abs(x)
    w = np.where(ax <= xmax_mm, 1.0, np.where(ax >= xmax_mm + taper_mm, 0.0, 0.5 * (1 + np.cos(np.pi * (ax - xmax_mm) / max(taper_mm, 1e-9)))))
    S = dict(K); S['raw'] = {k: K[k] for k in ('kx', 'kz', 'b2')}
    for k in ('kx', 'kz', 'b2'):
        S[k] = w * running_mean(x, K[k], P_mm) + (1 - w) * K[k]
    return S

def smooth_stats(K, S, brho, P_mm, bsc=12.0):
    """rms of the removed part within |x| <= bsc at the mid-plane and the edge row (urad), and the largest bias of the smoothing on
    the smooth kick within the BSC, estimated as |B(f) - B(B(f))| (= P^2/24 f'' to leading order, B = running mean), any row."""
    x = K['x'] * 1e3; m = np.abs(x) <= bsc; iz0 = int(np.argmin(abs(K['z']))); ize = len(K['z']) - 1
    d = (S['raw']['kx'] - S['kx']) / brho ** 2 * 1e6
    b1 = running_mean(x, S['raw']['kx'], P_mm); bias = np.abs(b1 - running_mean(x, b1, P_mm)) / brho ** 2 * 1e6
    return float(np.std(d[iz0][m])), float(np.std(d[ize][m])), float(bias[:, m].max())

def grid_ok(v):
    d = np.diff(v)
    return bool(np.all(d > 0) and np.max(np.abs(d - d.mean())) < 1e-6 * max(abs(d.mean()), 1e-12))

def write_sdds(fn, K, dev, label, gap, periods, src):
    X, Z = np.meshgrid(K['x'], K['z'])          # rows: z; columns: x -> ravel gives x fastest
    with open(fn, 'w') as f:
        f.write('SDDS1\n')
        f.write('&description text="Kick map %s, gap %g mm (from %s)", contents="UKICKMAP input", &end\n' % (dev, gap, os.path.basename(src)))
        f.write('&parameter name=Device, type=string, fixed_value="%s", &end\n' % dev)
        f.write('&parameter name=Label, type=string, fixed_value="%s", &end\n' % label.replace('"', "'"))
        f.write('&parameter name=Gap, units=mm, type=double, fixed_value=%.6g, &end\n' % gap)
        f.write('&parameter name=Length, units=m, type=double, fixed_value=%.6g, &end\n' % K['length'])
        f.write('&parameter name=Periods, type=long, fixed_value=%d, &end\n' % periods)
        f.write('&parameter name=Source, type=string, fixed_value="%s", &end\n' % os.path.basename(src))
        f.write('&column name=x, units=m, type=double, &end\n')
        f.write('&column name=y, units=m, type=double, &end\n')
        f.write('&column name=xpFactor, units="T$a2$nm$a2$n", type=double, &end\n')
        f.write('&column name=ypFactor, units="T$a2$nm$a2$n", type=double, &end\n')
        f.write('&column name=B2int, units="T$a2$nm", type=double, &end\n')
        f.write('&data mode=ascii, &end\n')
        f.write('! page number 1\n%d\n' % X.size)
        for a, b, c, d, e in zip(X.ravel(), Z.ravel(), K['kx'].ravel(), K['kz'].ravel(), K['b2'].ravel()):
            f.write('%.8e %.8e %.8e %.8e %.8e\n' % (a, b, c, d, e))

def read_sdds(fn):
    """Minimal reader for the ASCII SDDS written above: returns the column names and the data array (rows in file order)."""
    L = open(fn).read().splitlines()
    if not L or L[0].strip() != 'SDDS1': raise ValueError('%s: not an SDDS1 file' % fn)
    cols = [re.search(r'name=([^,\s]+)', l).group(1) for l in L if l.startswith('&column')]
    i = next(k for k, l in enumerate(L) if l.startswith('&data')) + 1
    while L[i].startswith('!'): i += 1
    n = int(L[i]); rows = [[float(v) for v in L[i + 1 + k].split()] for k in range(n)]
    return cols, np.array(rows)

def readback(fn, K):
    cols, D = read_sdds(fn)
    if cols[:5] != ['x', 'y', 'xpFactor', 'ypFactor', 'B2int']: raise ValueError('%s: columns %s' % (fn, cols))
    nx, nz = len(K['x']), len(K['z'])
    if D.shape[0] != nx * nz: raise ValueError('%s: %d rows, expected %d' % (fn, D.shape[0], nx * nz))
    xs = D[:nx, 0]; ys = D[::nx, 1]
    if not (np.allclose(xs, K['x'], atol=1e-12) and np.allclose(ys, K['z'], atol=1e-12)): raise ValueError('%s: grid order is not x fastest' % fn)
    rel = 0.
    for j, key in [(2, 'kx'), (3, 'kz'), (4, 'b2')]:
        ref = K[key].ravel(); s = max(np.max(np.abs(ref)), 1e-30)
        rel = max(rel, float(np.max(np.abs(D[:, j] - ref)) / s))
    return rel

def check(K, brho):
    x, z = K['x'], K['z']; ix0 = int(np.argmin(abs(x))); iz0 = int(np.argmin(abs(z)))
    s = slice(max(iz0 - 2, 0), min(iz0 + 3, len(z)))
    g = np.polyfit(z[s], K['kz'][s, ix0], 1)[0]                      # d(ypFactor)/dy at the axis [T^2 m]
    fz = -brho**2 / g if g != 0 else np.inf                          # theta_y = F / brho^2 = -y / f
    kx = lambda xx: (K['kx'][iz0, int(np.argmin(abs(x - xx)))] - K['kx'][iz0, ix0]) / brho**2 * 1e6
    return fz, kx(10e-3), kx(12e-3), kx(-12e-3)

def write_inspect_csv(fn, K, brho):
    X, Z = np.meshgrid(K['x'], K['z'])
    with open(fn, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['x_mm', 'y_mm', 'xpFactor_T2m2', 'ypFactor_T2m2', 'B2int_T2m', 'dxp_urad', 'dyp_urad'])
        for a, b, c, d, e in zip(X.ravel(), Z.ravel(), K['kx'].ravel(), K['kz'].ravel(), K['b2'].ravel()):
            w.writerow(['%.4f' % (a * 1e3), '%.4f' % (b * 1e3), '%.8e' % c, '%.8e' % d, '%.8e' % e, '%.6g' % (c / brho**2 * 1e6), '%.6g' % (d / brho**2 * 1e6)])

def write_inspect_png(fn, K, brho, title, bsc=12.0):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    x = K['x'] * 1e3; z = K['z'] * 1e3; ax_ = K['kx'] / brho**2 * 1e6; az_ = K['kz'] / brho**2 * 1e6
    fig, A = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    ext = [x[0], x[-1], z[0], z[-1]]
    for a, M, lab in [(A[0, 0], ax_, '(a) horizontal kick Δx′ (µrad)'), (A[0, 1], az_, '(b) vertical kick Δy′ (µrad)')]:
        v = max(np.max(np.abs(M)), 1e-12)
        im = a.imshow(M, origin='lower', extent=ext, aspect='auto', cmap='RdBu_r', vmin=-v, vmax=v, interpolation='nearest')
        fig.colorbar(im, ax=a, shrink=0.9); a.set_title(lab, fontsize=10, loc='left')
        a.axvline(-bsc, color='0.3', lw=0.8, ls='--'); a.axvline(bsc, color='0.3', lw=0.8, ls='--')
        a.set_xlabel('x (mm)'); a.set_ylabel('y (mm)')
    iz0 = int(np.argmin(abs(z))); nz = len(z)
    a = A[1, 0]
    for k, c in [(iz0, '#1f4e79'), (iz0 + (nz - 1 - iz0) // 2, '#d9822b'), (nz - 1, '#7a3b8f')]:
        a.plot(x, ax_[k], color=c, lw=1.6, label='y = %+.2f mm' % z[k])
    if 'raw' in K:
        a.plot(x, K['raw']['kx'][nz - 1] / brho**2 * 1e6, color='#7a3b8f', lw=0.8, ls=':', label='y = %+.2f mm, before smoothing' % z[nz - 1])
    a.axvspan(-bsc, bsc, color='0.92', zorder=0); a.axhline(0, color='0.6', lw=0.6)
    a.set_xlabel('x (mm)'); a.set_ylabel('Δx′ (µrad)'); a.set_title('(c) horizontal kick vs x (shaded: BSC)', fontsize=10, loc='left'); a.legend(fontsize=8, frameon=False)
    a = A[1, 1]
    for xx, c in [(0., '#1f4e79'), (10., '#d9822b'), (20., '#7a3b8f')]:
        ix = int(np.argmin(abs(x - xx))); a.plot(z, az_[:, ix], color=c, lw=1.6, marker='o', ms=3, label='x = %g mm' % x[ix])
    a.axhline(0, color='0.6', lw=0.6)
    fz = check(K, brho)[0]
    a.set_xlabel('y (mm)'); a.set_ylabel('Δy′ (µrad)'); a.set_title('(d) vertical kick vs y  (f_y = %.0f m from the slope)' % fz, fontsize=10, loc='left'); a.legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.savefig(fn, dpi=110); plt.close(fig)

def main():
    p = argparse.ArgumentParser(description='Convert field-code kick maps (Radia text format) to elegant UKICKMAP SDDS files, with CSV/PNG inspection copies')
    p.add_argument('--in', dest='pre', required=True, help='prefix of the kick maps: PREFIX_kick_g<gap>.txt (e.g. HybT_49_C)')
    p.add_argument('--name', required=True, help='device name for the output files and the elegant elements (e.g. HYBT)')
    p.add_argument('--periods', type=int, required=True, help='number of periods of the device (N_KICKS default and SDDS parameter)')
    p.add_argument('--label', default='', help='free text (beamline, device) written into the SDDS files and the lattice file')
    p.add_argument('--gaps', type=float, nargs='*', help='gaps to convert [mm] (default: all maps found)')
    p.add_argument('--nkicks', type=int, help='N_KICKS of the UKICKMAP element (default: number of periods)')
    p.add_argument('--energy', type=float, default=3.0, help='electron energy for the check and the inspection copies [GeV] (default 3)')
    p.add_argument('--outdir', default='kickmaps', help='output folder (default kickmaps)')
    p.add_argument('--inspect-dir', default=None, help='folder of the CSV/PNG inspection copies (default <outdir>/inspect)')
    p.add_argument('--no-inspect', action='store_true', help='do not write the inspection copies')
    p.add_argument('--smooth-period', type=float, default=None, help='smooth along x over this period [mm] (mesh ripple poleWidth/(2 npx); off by default)')
    p.add_argument('--smooth-xmax', type=float, default=15.0, help='full smoothing for |x| <= this [mm] (default 15)')
    p.add_argument('--smooth-taper', type=float, default=3.0, help='cosine taper to the raw map beyond --smooth-xmax [mm] (default 3)')
    a = p.parse_args()
    gap_of = lambda s: float(re.search(r'_kick_g([0-9.]+)\.txt$', s).group(1))
    fns = sorted(glob.glob(glob.escape(a.pre) + '_kick_g*.txt'), key=gap_of)
    if a.gaps: fns = [f for f in fns if any(abs(gap_of(f) - g) < 1e-6 for g in a.gaps)]
    if not fns: sys.exit('no kick maps %s_kick_g*.txt found' % a.pre)
    idir = a.inspect_dir or os.path.join(a.outdir, 'inspect')
    os.makedirs(a.outdir, exist_ok=True)
    if not a.no_inspect: os.makedirs(idir, exist_ok=True)
    brho = 3.33564 * a.energy
    lte, chk = [], []
    print('RADIA_KickMap2Elegant_c %s: %s -> %s (%d map(s), B rho = %.4f T.m)%s' % (VERSION, a.pre, a.outdir, len(fns), brho,
          ('; smoothing over %g mm along x for |x| <= %g mm (taper %g mm)' % (a.smooth_period, a.smooth_xmax, a.smooth_taper)) if a.smooth_period else ''))
    for fn in fns:
        gap = gap_of(fn); K = read_kick(fn)
        if not (grid_ok(K['x']) and grid_ok(K['z'])): sys.exit('%s: the grid is not uniform' % fn)
        sm = (np.nan, np.nan, np.nan)
        if a.smooth_period:
            dx = (K['x'][1] - K['x'][0]) * 1e3
            if a.smooth_period < 2 * dx: print('  warning: smoothing period %g mm is less than two grid steps (%g mm): the ripple is not resolved' % (a.smooth_period, dx))
            S = smooth_map(K, a.smooth_period, a.smooth_xmax, a.smooth_taper); sm = smooth_stats(K, S, brho, a.smooth_period); K = S
        out = os.path.join(a.outdir, '%s_g%g.sdds' % (a.name, gap)); write_sdds(out, K, a.name, a.label, gap, a.periods, fn)
        rb = readback(out, K)
        fz, k10, k12, km12 = check(K, brho)
        chk.append([gap, K['length'], K['nx'], K['nz'], K['x'][0] * 1e3, K['x'][-1] * 1e3, K['z'][0] * 1e3, K['z'][-1] * 1e3, fz, k10, k12, km12, rb,
                    a.smooth_period or 0, sm[0], sm[1], sm[2]])
        el = '%s_G%s' % (a.name, ('%g' % gap).replace('.', 'P'))
        lte.append('%s: UKICKMAP, L=%.6g, INPUT_FILE="%s", N_KICKS=%d, PERIODS=%d, FIELD_FACTOR=1' % (el, K['length'], os.path.basename(out), a.nkicks or a.periods, a.periods))
        if not a.no_inspect:
            base = os.path.join(idir, '%s_g%g' % (a.name, gap))
            write_inspect_csv(base + '.csv', K, brho)
            write_inspect_png(base + '.png', K, brho, '%s%s, gap %g mm, L = %.3f m, %d periods, %g GeV (from %s)' % (
                a.name, (' (' + a.label + ')') if a.label else '', gap, K['length'], a.periods, a.energy, os.path.basename(fn)))
        print('  %-20s gap %5g mm  L %.4f m  grid %d x %d  x %+.0f..%+.0f mm  y %+.2f..%+.2f mm  f_y %.0f m  kick x=10/12 mm %+.2f / %+.2f urad  read-back %.1e' % (
            os.path.basename(out), gap, K['length'], K['nx'], K['nz'], chk[-1][4], chk[-1][5], chk[-1][6], chk[-1][7], fz, k10, k12, rb)
              + (('\n      smoothing: ripple removed (rms, |x| <= 12 mm) %.3f urad mid-plane, %.3f urad edge row; estimated bias on the smooth kick <= %.3f urad' % sm) if a.smooth_period else ''))
    with open(os.path.join(a.outdir, a.name + '.lte'), 'w') as f:
        f.write('! %s%s: elegant UKICKMAP elements from %s_kick_g*.txt (RADIA_KickMap2Elegant_c %s%s)\n' % (a.name, (' (' + a.label + ')') if a.label else '', a.pre, VERSION, ('; smoothed along x over %g mm' % a.smooth_period) if a.smooth_period else ''))
        f.write('! one element per gap; use the one for the gap being studied. Kick = factor / (B rho)^2; only the second-order kick.\n')
        f.write('\n'.join(lte) + '\n')
    with open(os.path.join(a.outdir, a.name + '_check.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['gap_mm', 'L_m', 'nx', 'ny', 'x_min_mm', 'x_max_mm', 'y_min_mm', 'y_max_mm', 'fy_map_m', 'kick_x10_urad', 'kick_x12_urad', 'kick_xm12_urad', 'sdds_readback_max_rel',
                    'smooth_period_mm', 'ripple_removed_mid_urad', 'ripple_removed_edge_urad', 'smoothing_bias_max_urad'])
        w.writerows(chk)
    print('Saved: %s.lte and %s_check.csv in %s%s' % (a.name, a.name, a.outdir, '' if a.no_inspect else '; CSV/PNG copies in ' + idir))

if __name__ == '__main__': main()
