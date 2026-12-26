#############################################################################
# RADIA_ScaleLength_b.py  (v0.02b, 2026-11-07; derived from RADIA_ScaleLength_a.py v0.01a: kick maps only for the gaps of
#   the run's summary (a stale _kick_g<gap> file of an earlier run in the same folder is skipped with a note); a note when
#   the model and the target differ in the parity of the number of periods (PPM: end-determined I1, I2, integrated
#   multipoles change sign; the scaled quantities are not affected); usage: quote {N} in PowerShell)
# Scale the length-proportional results of a shorter model (run C of the workflow in README.md: dynamic integrals, kick maps,
# magnetic force) to the full number of periods of the device. Reads the files written by RADIA_PPMParallel32* /
# RADIA_HybParallel19* (any version with --force / --kick / dynamic integrals) and writes scaled copies; the field codes
# are not changed.
#
# Methods
#   proportional (one run of n periods):          Q(N) = Q(n) * N/n
#   linear (two runs of n1 and n2 periods):        Q(N) = Q(n1) + (Q(n1) - Q(n2))/(n1 - n2) * (N - n1)
#     The linear method separates the contribution of the two ends, which does not grow with the length (it is about
#     one period's worth for the force and the vertical focusing), from the periodic part; the proportional method
#     scales the ends too (error about end/N * (N/n - 1), a few % from 21 to 87 periods).
#   Kick maps (Radia FldFocKickPer) are the central period times nper, so they are exactly proportional to N; they
#   are always scaled proportionally from the first run.
# Check (PPM32, 8 mm): from 9 and 7 periods to 15, the linear method matches a 15-period run to 0.01 % (force, G_x,
#   G_z, oscillation part); the proportional method from 9 periods is 3.7-4.8 % off; kick maps agree to 5e-5.
#
# What is scaled
#   _summary.csv   forces (Fx/Fy/Fz lower, Fz upper, main/comp/cross parts), focusing gradients dyn_Gx_T, dyn_Gz_T,
#                  dyn_Gx_osc_T, dynamic-minus-static and oscillation parts at x max, the dynamic parts of the
#                  quadrupole and sextupole terms (dyn_b2 - stat_b2, dyn_b3 - stat_b3); focal lengths recomputed
#                  f = B rho/G. All other columns are copied unchanged (they belong to the model length).
#   _dynint.csv    dynamic_minus_static, oscillation and walk-off parts; tracked and 2nd-order dynamic integrals
#                  rebuilt as I_static + scaled dynamic part. I_static (end-determined) is kept: take the full-length
#                  static integrals I1z(x) from the full-length run (run A, _I1x.csv).
#   _kick_g<gap>.txt and _kick_g<gap>_kx/_kz/_pot.csv   all kick values; the length in the .txt header set to N*per.
#   Figures (unless --no-plot): <out>_kick_g<gap>.png and <out>_dynint.png redrawn from the scaled data as in the field
#   codes, and <out>_scaled.png: force, focusing gradients and focal lengths vs gap (scaled, with the model runs).
#
# Usage
#   python RADIA_ScaleLength_b.py --in HybT_21_C:21 --nper 49 --out HybT_49_C
#   python RADIA_ScaleLength_b.py --in HybT_21_C:21 HybT_15_C:15 --nper 49 --out HybT_49_C   (linear, recommended)
#   python RADIA_ScaleLength_b.py --in PPMT_21_C:21 PPMT_15_C:15 --nper 49 98 --out 'PPMT_{N}_C'   (several targets)
#     some shells read an unquoted {N} specially: quote the prefix ('PPMT_{N}_C'), or give --out PPMT_C,
#     which writes PPMT_C_49 and PPMT_C_98
#############################################################################
import argparse, csv, glob, os, re, sys

FORCE_COLS = ['Fx_lower_N', 'Fy_lower_N', 'Fz_lower_N', 'Fz_upper_N', 'Fz_main_N', 'Fz_comp_N', 'Fz_cross_N', 'Fx_comp_N', 'Fy_comp_N']
DYN_COLS = ['dyn_Gx_T', 'dyn_Gz_T', 'dyn_Gx_osc_T', 'dyn_minus_static_at_xmax_Tmm', 'dyn_osc_part_at_xmax_Tmm']

def fnum(s):
    try: return float(s)
    except (TypeError, ValueError): return None

def scaler(_n, _N):
    """Return f(values per run) -> scaled value. _n: model period counts (1 or 2)."""
    if(len(_n) == 1): return lambda v: v[0]*_N/_n[0]
    n1, n2 = _n
    return lambda v: v[0] + (v[0] - v[1])/(n1 - n2)*(_N - n1)

def read_csv(_fn):
    with open(_fn, newline='') as f: return list(csv.DictReader(f))

def key_of(_r):
    return (_r.get('gap_mm', ''), _r.get('case', _r.get(next(iter(_r)), '')))

def scale_summary(_pre, _n, _N, _out, _method):
    runs = [read_csv(p + '_summary.csv') for p in _pre]
    S = scaler(_n, _N)
    rows = []
    for i, r in enumerate(runs[0]):
        others = []
        for R in runs[1:]:
            m = [q for q in R if fnum(q.get('gap_mm')) == fnum(r.get('gap_mm'))]
            if(not m): raise SystemExit('gap %s of %s has no counterpart in the other run' % (r.get('gap_mm'), _pre[0]))
            others.append(m[0])
        q = dict(r)
        def sc(col, val=None):
            vs = [fnum(x.get(col)) if val is None else val(x) for x in [r] + others]
            return None if any(v is None for v in vs) else S(vs)
        for c in FORCE_COLS + DYN_COLS:
            if(c in r):
                v = sc(c)
                if(v is not None): q[c] = v
        for k, u in (('2', 'T'), ('3', 'Tperm')):
            dc, sc_ = 'dyn_b%s_%s' % (k, u), 'stat_b%s_%s' % (k, u)
            if(dc in r and sc_ in r):
                v = sc(None, lambda x, dc=dc, sc_=sc_: (fnum(x.get(dc)) - fnum(x.get(sc_))) if (fnum(x.get(dc)) is not None and fnum(x.get(sc_)) is not None) else None)
                if(v is not None): q['dynpart_b%s_%s' % (k, u)] = v
        E = fnum(r.get('dyn_E_GeV'))
        if(E):
            brho = E/0.299792458 #[T m]
            #same convention as the field codes (f > 0: focusing): x' = -I_z/B rho, z' = +I_x/B rho
            g = fnum(q.get('dyn_Gx_T'))
            if(g): q['dyn_fx_m'] = brho/g
            g = fnum(q.get('dyn_Gz_T'))
            if(g): q['dyn_fz_m'] = -brho/g
        q['scaled_to_nper'] = _N; q['scaled_from_nper'] = ' '.join('%d' % v for v in _n); q['scale_method'] = _method
        rows.append(q)
    keys = list(rows[0].keys())
    with open(_out + '_summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    return _out + '_summary.csv', rows

def scale_dynint(_pre, _n, _N, _out):
    fns = [p + '_dynint.csv' for p in _pre]
    if(not all(os.path.exists(f) for f in fns)): return None
    runs = [read_csv(f) for f in fns]; S = scaler(_n, _N); out = []
    for r in runs[0]:
        m = [[q for q in R if q['case'] == r['case'] and q['scan'] == r['scan'] and fnum(q['offset_mm']) == fnum(r['offset_mm'])] for R in runs[1:]]
        if(any(not x for x in m)): raise SystemExit('dynamic-integral point %s %s %s missing in the other run' % (r['case'], r['scan'], r['offset_mm']))
        others = [x[0] for x in m]; q = dict(r)
        for c in ['dynamic_minus_static_Tmm', 'oscillation_part_Tmm', 'walkoff_part_Tmm']:
            q[c] = S([fnum(x[c]) for x in [r] + others])
        est = S([fnum(x['I_dynamic_2nd_order_estimate_Tmm']) - fnum(x['I_static_Tmm']) for x in [r] + others])
        q['I_dynamic_tracked_Tmm'] = fnum(r['I_static_Tmm']) + q['dynamic_minus_static_Tmm']
        q['I_dynamic_2nd_order_estimate_Tmm'] = fnum(r['I_static_Tmm']) + est
        out.append(q)
    with open(_out + '_dynint.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    return _out + '_dynint.csv'

def scale_grid_csv(_fns, S, _outfn):
    tabs = [list(csv.reader(open(f))) for f in _fns]
    out = [tabs[0][0]]
    for i, row in enumerate(tabs[0][1:], 1):
        out.append([row[0]] + ['%.10g' % S([float(t[i][j]) for t in tabs]) for j in range(1, len(row))])
    with open(_outfn, 'w', newline='') as f: csv.writer(f).writerows(out)

def scale_kick_txt(_fns, S, _N, _outfn):
    L = [open(f).read().split('\n') for f in _fns]
    out = []; inData = False; first = False
    per = None
    m = re.search(r'per ([0-9.]+) mm', L[0][1]) if len(L[0]) > 1 else None
    if(m): per = float(m.group(1))
    i = 0
    while(i < len(L[0])):
        line = L[0][i]
        if(line.startswith('#')):
            inData = False
            if(per and re.search(r'nper \d+', line)): line = re.sub(r'nper \d+', 'nper %d (scaled from the model)' % _N, line)
            out.append(line)
            if('Undulator Length' in line and per):
                out.append('%g' % (_N*per*1.e-3)); i += 2; continue
        elif(line.strip() == 'START'):
            out.append(line); inData = True; first = True
        elif(inData and line.strip()):
            if(first): out.append(line); first = False
            else:
                vals = [l_[i].split() for l_ in L]
                out.append('  '.join(['%13.5e' % float(vals[0][0])] + ['%13.5e' % S([float(v[j]) for v in vals]) for j in range(1, len(vals[0]))]))
        else: out.append(line)
        i += 1
    open(_outfn, 'w').write('\n'.join(out))

def scale_kicks(_pre, _n, _N, _out):
    """Kick maps are the central period times nper (FldFocKickPer): always proportional, from the first run."""
    _pre = _pre[:1]; _n = _n[:1]
    S = scaler(_n, _N); files = []
    gaps = set(fnum(r.get('gap_mm')) for r in read_csv(_pre[0] + '_summary.csv'))
    for fn in sorted(glob.glob(glob.escape(_pre[0]) + '_kick_g*.txt')):
        tag = fn[len(_pre[0]):-4] #_kick_g<gap>
        if(fnum(tag[len('_kick_g'):]) not in gaps):
            print('  note: %s skipped: gap not in %s_summary.csv (left over from an earlier run?)' % (os.path.basename(fn), _pre[0])); continue
        srcs = [p + tag for p in _pre]
        if(not all(os.path.exists(s + '.txt') for s in srcs)): raise SystemExit('kick map %s missing in one of the runs' % tag)
        scale_kick_txt([s + '.txt' for s in srcs], S, _N, _out + tag + '.txt'); files.append(_out + tag + '.txt')
        for comp in ('_kx', '_kz', '_pot'):
            if(all(os.path.exists(s + comp + '.csv') for s in srcs)):
                scale_grid_csv([s + comp + '.csv' for s in srcs], S, _out + tag + comp + '.csv'); files.append(_out + tag + comp + '.csv')
    return files


#**************************************************************************** Plots of the scaled results
def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt

def _grid(_fn):
    rows = list(csv.reader(open(_fn)))
    xs = [float(v) for v in rows[0][1:]]; zs = [float(r[0]) for r in rows[1:]]
    return xs, zs, [[float(v) for v in r[1:]] for r in rows[1:]]

def plot_kicks(_out, _title):
    """<out>_kick_g<gap>.png: horizontal and vertical kick and focusing potential, as in the field codes."""
    plt = _plt(); files = []
    for fn in sorted(glob.glob(glob.escape(_out) + '_kick_g*_kx.csv')):
        base = fn[:-len('_kx.csv')]; tag = base[len(_out) + 1:]
        units = 'T2m2'
        try:
            for line in open(base + '.txt'):
                m = re.match(r'# Horizontal Kick \[(.+)\]', line)
                if(m): units = m.group(1); break
        except OSError: pass
        fig, cx = plt.subplots(1, 3, figsize=(16, 4.2))
        for a_, key, ttl in [(cx[0], '_kx', 'Horizontal kick'), (cx[1], '_kz', 'Vertical kick'), (cx[2], '_pot', 'Focusing potential (integrated B^2)')]:
            if(not os.path.exists(base + key + '.csv')): a_.set_visible(False); continue
            xs, zs, K = _grid(base + key + '.csv')
            im = a_.imshow(K, extent=[xs[0], xs[-1], zs[0], zs[-1]], origin='lower', aspect='auto', cmap='RdBu_r' if key != '_pot' else 'viridis')
            fig.colorbar(im, ax=a_, label=(units if key != '_pot' else 'T^2.m'))
            a_.set_xlabel('x [mm]'); a_.set_ylabel('z [mm]'); a_.set_title(ttl)
        fig.suptitle('%s, %s (kickmap, periodic part)' % (_title, tag.replace('kick_', ''))); fig.tight_layout()
        fig.savefig(base + '.png', dpi=130); plt.close(fig); files.append(base + '.png')
    return files

def plot_dynint(_out, _title):
    """<out>_dynint.png: static vs dynamic integral, dynamic part, vertical dynamic integral (scaled), as in the field codes."""
    fn = _out + '_dynint.csv'
    if(not os.path.exists(fn)): return []
    plt = _plt(); R = read_csv(fn)
    cases = []
    for r in R:
        if(r['case'] not in cases): cases.append(r['case'])
    cmap = plt.get_cmap('viridis'); col = lambda i: cmap(i/max(1, len(cases) - 1))
    fig, dx = plt.subplots(1, 3, figsize=(17, 4.8))
    for i, c in enumerate(cases):
        X = [r for r in R if r['case'] == c and r['scan'].startswith('x')]; Z = [r for r in R if r['case'] == c and r['scan'].startswith('z')]
        lab = '%s mm' % X[0]['gap_mm'] if X else c; cc = col(i)
        if(X):
            xs = [fnum(r['offset_mm']) for r in X]
            dx[0].plot(xs, [fnum(r['I_static_Tmm']) for r in X], '--', color=cc, lw=1, label=lab + ' static (model ends)')
            dx[0].plot(xs, [fnum(r['I_dynamic_tracked_Tmm']) for r in X], 'o-', color=cc, ms=3, lw=1.2, label=lab + ' dynamic')
            dx[1].plot(xs, [fnum(r['dynamic_minus_static_Tmm']) for r in X], 'o-', color=cc, ms=3, label=lab + ' tracked')
            dx[1].plot(xs, [fnum(r['I_dynamic_2nd_order_estimate_Tmm']) - fnum(r['I_static_Tmm']) for r in X], ':', color=cc, lw=1.5, label=lab + ' oscillation part (2nd order)')
            dx[1].plot(xs, [fnum(r['walkoff_part_Tmm']) for r in X], '--', color=cc, lw=1, alpha=0.7, label=lab + ' walk-off part (I1 != 0)')
        if(Z):
            zs = [fnum(r['offset_mm']) for r in Z]
            dx[2].plot(zs, [fnum(r['I_dynamic_tracked_Tmm']) for r in Z], 'o-', color=cc, ms=3, label=lab + ' dynamic')
            dx[2].plot(zs, [fnum(r['I_dynamic_2nd_order_estimate_Tmm']) for r in Z], ':', color=cc, lw=1.5, label=lab + ' estimate')
    dx[0].set_xlabel('x0 [mm]'); dx[0].set_ylabel('I1z [T.mm]'); dx[0].set_title('Horizontal: static vs dynamic integral')
    dx[1].set_xlabel('x0 [mm]'); dx[1].set_ylabel('I_dyn,z - I1z [T.mm]'); dx[1].set_title('Dynamic part (horizontal), scaled')
    dx[2].set_xlabel('z0 [mm]'); dx[2].set_ylabel('I_dyn,x [T.mm]'); dx[2].set_title('Vertical: dynamic integral, scaled')
    for a_ in dx: a_.grid(alpha=0.3); a_.legend(fontsize=6)
    E = R[0].get('E_GeV', '')
    fig.suptitle('%s - dynamic field integrals, E = %s GeV (static I1z: from the model; full-length I1z(x) from run A)' % (_title, E))
    fig.tight_layout(); fig.savefig(_out + '_dynint.png', dpi=130); plt.close(fig)
    return [_out + '_dynint.png']

def plot_summary(_out, _rows, _pre, _n, _N, _title):
    """<out>_scaled.png: force, focusing gradients and focal lengths vs gap, scaled, with the model runs for comparison."""
    plt = _plt()
    models = [read_csv(p + '_summary.csv') for p in _pre]
    g = [fnum(r['gap_mm']) for r in _rows]
    def series(rows, c): return [fnum(r.get(c)) for r in rows]
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
    panels = [(ax[0], [('Fz_lower_N', 'Fz')], 'Vertical force between the arrays (attractive > 0)', 'Fz [N]'),
              (ax[1], [('dyn_Gz_T', 'G_z')], 'Vertical focusing gradient (integrated)', 'G_z [T]'),
              (ax[2], [('dyn_Gx_T', 'G_x'), ('dyn_Gx_osc_T', 'G_x,osc')], 'Horizontal gradient (integrated)', 'G_x [T]'),
              (ax[3], [('dyn_fz_m', 'f_z'), ('dyn_fx_m', 'f_x')], 'Focal lengths (> 0: focusing)', 'f [m]')]
    mk = ['o', 's', '^']
    for a_, cols, ttl, yl in panels:
        for k, (c, lab) in enumerate(cols):
            v = series(_rows, c)
            if(all(x is None for x in v)): continue
            a_.plot(g, v, mk[k] + '-', color='C%d' % k, ms=5, lw=1.4, label='%s, %d periods (scaled)' % (lab, _N))
            for j, (M, n) in enumerate(zip(models, _n)):
                a_.plot([fnum(r['gap_mm']) for r in M], series(M, c), mk[k] + ('--' if j == 0 else ':'), color='C%d' % k, ms=3, lw=0.9, alpha=0.6,
                        label='%s, %d periods (model)' % (lab, n))
        a_.set_xlabel('Gap [mm]'); a_.set_ylabel(yl); a_.set_title(ttl); a_.grid(alpha=0.3); a_.legend(fontsize=7)
    if(any(x is not None and abs(x) > 1.e4 for x in series(_rows, 'dyn_fx_m'))): ax[3].set_yscale('symlog', linthresh=100.)
    for a_ in ax[1:3]: a_.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
    fig.suptitle(_title); fig.tight_layout(); fig.savefig(_out + '_scaled.png', dpi=130); plt.close(fig)
    return [_out + '_scaled.png']

def main():
    p = argparse.ArgumentParser(description='Scale dynamic integrals, kick maps and forces of a shorter model to the full number of periods.')
    p.add_argument('--in', dest='inp', nargs='+', required=True, metavar='PREFIX:NPER', help='one run (proportional) or two runs of different length (linear), e.g. HybT_21_C:21 HybT_15_C:15')
    p.add_argument('--nper', type=int, nargs='+', required=True, help='target number(s) of periods')
    p.add_argument('--out', required=True, help='output prefix; {N} is replaced by the target number of periods')
    p.add_argument('--no-plot', action='store_true', help='do not write the PNG figures (_scaled, _dynint, _kick_g<gap>)')
    a = p.parse_args()
    pre, n = [], []
    for s in a.inp:
        if(':' not in s): raise SystemExit('--in needs PREFIX:NPER (got %s)' % s)
        q, k = s.rsplit(':', 1); pre.append(q); n.append(int(k))
    if(len(pre) > 2): raise SystemExit('give one or two runs')
    if(len(pre) == 2 and n[0] == n[1]): raise SystemExit('the two runs need different numbers of periods')
    method = 'proportional' if len(pre) == 1 else 'linear'
    for N in a.nper:
        if(any((k - N) % 2 for k in n)):
            print('  note: %d periods and the model (%s periods) differ in parity: the end-determined I1, I2 and integrated multipoles'
                  ' of a PPM change sign (take them from runs A/B of the full length); forces, focusing and kick maps are not affected'
                  % (N, ' and '.join(map(str, n))))
        out = a.out.replace('{N}', str(N))
        if(len(a.nper) > 1 and '{N}' not in a.out): out = '%s_%d' % (a.out, N)
        fs, rows = scale_summary(pre, n, N, out, method)
        fd = scale_dynint(pre, n, N, out); fk = scale_kicks(pre, n, N, out)
        pngs = []
        if(not a.no_plot):
            title = '%s: scaled to %d periods (%s from %s periods)' % (os.path.basename(out), N, method, ' and '.join(map(str, n)))
            pngs = plot_summary(out, rows, pre, n, N, title) + plot_dynint(out, title) + plot_kicks(out, title)
        print('Scaled to %d periods (%s from %s periods): %s' % (N, method, ' and '.join(map(str, n)), ', '.join([fs] + ([fd] if fd else []) + fk + pngs)))
        for r in rows:
            print('  gap %s mm: Fz = %s N, G_x = %s T, G_z = %s T, f_x = %s m, f_z = %s m' % (r.get('gap_mm'),
                  *['%.4g' % fnum(r[c]) if fnum(r.get(c)) is not None else '-' for c in ('Fz_lower_N', 'dyn_Gx_T', 'dyn_Gz_T', 'dyn_fx_m', 'dyn_fz_m')]))
    print('Not scaled: I_static and all field, K and integral columns (end-determined or per model); take them from the full-length runs A and B.')

if __name__ == '__main__':
    main()
