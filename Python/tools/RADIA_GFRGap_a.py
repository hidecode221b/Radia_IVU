#!/usr/bin/env python
# RADIA_GFRGap_a.py  (v0.01a, 2026-11-23)
#
# Good-field region (GFR) over the whole gap range, judged by what the electron beam sees rather than by the relative roll-off.
#
# The relative 1 % roll-off half width shrinks as the gap opens, but the field (K) falls at the same time. The beam does not see the
# relative roll-off r(x) = B(x)/B(0) - 1; it sees the dynamic (second-order) field integral of the wiggling trajectory,
#     I_dyn(x, g) = -(Brho L / 4 gamma^2) dK(x, g)^2/dx  =  -(Brho L K0(g)^2 / 2 gamma^2) dr/dx      (planar device, |r| << 1)
#     I_dyn [T mm] = -0.1452 L[m] K0^2 dr/dx[1/mm]   at 3 GeV  (horizontal kick x' = I_dyn / Brho)
# i.e. the roll-off WEIGHTED BY K^2. This tool evaluates, from the field-code outputs of a gap scan (run A), for every gap:
#   gfw_rel      1 % relative good-field half width (the usual definition)
#   gfw_K2       half width where |r(x)| <= tol_rel (K_ref / K(g))^2 : the same kick-equivalent tolerance at every gap,
#                referenced to K_ref = K at the reference (minimum) gap  -> constant beam criterion
#   I_dyn(x_eval)  dynamic integral at x_eval (default 10 mm), its linear part (horizontal focusing G L, tune shift dQx) and the
#                  largest nonlinear residual within +-x_bsc after removing the linear part (what drives amplitude-dependent tune
#                  shift and the dynamic aperture; the linear part is a gap-dependent focusing like the vertical one)
#   gfw_kick     half width where the nonlinear residual stays within --tol-tmm (if given)
# The critical gap is where the K^2-weighted roll-off (or the nonlinear residual) is largest: it is the minimum gap only if the
# roll-off grows with the gap more slowly than K^2 falls, d ln|r|/dg < 2 d ln(1/K)/dg (about 2 pi / lambda_u).
# Check: I_dyn reproduces the tracked dynamic-minus-static integrals of run C (PREFIX_C_dynint.csv) within 1-2 %.
#
# Input:  PREFIX_A_rolloff.csv (x_mm, g<gap> in %), PREFIX_A_summary.csv (gap_mm, Keff)
# Output: OUT.csv (one row per device and gap) and OUT.png
# Example:
#   python RADIA_GFRGap_a.py --dev HybT_49:0.98 PPMT_M4_49:0.98 --out GFR_vs_gap
import argparse, csv, math, os
import numpy as np

VERSION = 'v0.01a'

def load(rp, pre):
    R = list(csv.DictReader(open(os.path.join(rp, pre + '_A_rolloff.csv'))))
    S = {round(float(r['gap_mm']), 3): r for r in csv.DictReader(open(os.path.join(rp, pre + '_A_summary.csv')))}
    x = np.array([float(r['x_mm']) for r in R]); out = []
    for c in R[0]:
        if not c.startswith('g'): continue
        g = round(float(c[1:]), 3)
        if g not in S: continue
        out.append((g, float(S[g]['Keff']), x, np.array([float(r[c]) for r in R]) / 100.))
    return sorted(out, key=lambda t: t[0])

def half_width(x, ok):
    """largest |x| such that ok holds for all |x'| <= x (grid of the roll-off table)."""
    xs = np.unique(np.abs(x)); w = 0.0
    for v in xs:
        if np.all(ok[np.abs(x) <= v + 1e-9]): w = v
        else: break
    return w

def main():
    p = argparse.ArgumentParser(description='Good-field region over the gap range, weighted by K^2 (beam view)')
    p.add_argument('--dev', nargs='+', required=True, help='PREFIX:length_m (run A outputs PREFIX_A_rolloff.csv / _summary.csv)')
    p.add_argument('--energy', type=float, default=3.0); p.add_argument('--beta-x', type=float, default=10.0, help='beta_x at the device (m) for dQx')
    p.add_argument('--tol-rel', type=float, default=0.01, help='relative roll-off tolerance at the reference gap (default 0.01)')
    p.add_argument('--ref-gap', type=float, default=None, help='reference gap (default: smallest gap of each device)')
    p.add_argument('--x-eval', type=float, default=10.0); p.add_argument('--x-bsc', type=float, default=12.0)
    p.add_argument('--tol-tmm', type=float, default=None, help='tolerance on the nonlinear dynamic integral (T mm) for gfw_kick')
    p.add_argument('--rp', default='.'); p.add_argument('--out', default='GFR_vs_gap')
    a = p.parse_args()
    gam = a.energy / 0.000510999; brho = a.energy / 0.299792458
    rows = []
    for d in a.dev:
        pre, L = d.split(':'); L = float(L)
        try: D = load(a.rp, pre)
        except FileNotFoundError as e: print('  skip %s (%s)' % (pre, e)); continue
        gref = a.ref_gap if a.ref_gap is not None else D[0][0]
        Kref = min(D, key=lambda t: abs(t[0] - gref))[1]
        for g, K0, x, r in D:
            I = -brho * L / (4 * gam ** 2) * np.gradient(K0 ** 2 * (1 + r) ** 2, x * 1e-3) * 1e3        # T mm
            m = np.abs(x) <= a.x_bsc + 1e-9
            c1 = np.sum(I[m] * x[m]) / np.sum(x[m] ** 2)                                                 # T mm / mm = T
            res = I - c1 * x
            row = dict(device=pre, length_m=L, gap_mm=g, Keff=K0,
                       gfw_rel_mm=half_width(x, np.abs(r) <= a.tol_rel),
                       gfw_K2_mm=half_width(x, np.abs(r) <= a.tol_rel * (Kref / K0) ** 2),
                       K2_r_at_xeval=K0 ** 2 * float(np.interp(a.x_eval, x, r)),
                       Idyn_at_xeval_Tmm=float(np.interp(a.x_eval, x, I)),
                       GL_lin_T=c1, dQx_lin=a.beta_x * c1 / (4 * math.pi * brho),
                       Idyn_NL_max_Tmm=float(np.abs(res[m]).max()))
            if a.tol_tmm: row['gfw_kick_mm'] = half_width(x, np.abs(res) <= a.tol_tmm)
            rows.append(row)
    keys = list(rows[0]); [keys.append(k) for r in rows for k in r if k not in keys]
    with open(a.out + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('RADIA_GFRGap_a %s: E %.1f GeV, tol_rel %g, x_eval %g mm, x_bsc %g mm' % (VERSION, a.energy, a.tol_rel, a.x_eval, a.x_bsc))
    for dev in dict.fromkeys(r['device'] for r in rows):
        R = [r for r in rows if r['device'] == dev]
        c = max(R, key=lambda r: abs(r['K2_r_at_xeval'])); n = max(R, key=lambda r: r['Idyn_NL_max_Tmm'])
        print('  %-10s critical gap: K^2-weighted roll-off at %g mm largest at %.1f mm (%.2f x the minimum gap), nonlinear residual largest at %.1f mm;'
              ' gfw_rel %g -> %g mm, gfw_K2 min %g mm' % (dev, a.x_eval, c['gap_mm'], abs(c['K2_r_at_xeval'] / R[0]['K2_r_at_xeval']), n['gap_mm'],
                                                     R[0]['gfw_rel_mm'], R[-1]['gfw_rel_mm'], min(r['gfw_K2_mm'] for r in R)))
    plot(rows, a)
    print('Saved: %s.csv, %s.png' % (a.out, a.out))

def plot(rows, a):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.color': '#e4e3df', 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})
    cols = ['#2a78d6', '#eb6834', '#1baf7a', '#7B4FC4', '#8D6E63', '#d6336c', '#52514e']
    devs = list(dict.fromkeys(r['device'] for r in rows))
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6)); ax = ax.ravel()
    for i, dv in enumerate(devs):
        R = [r for r in rows if r['device'] == dv]; g = [r['gap_mm'] for r in R]; c = cols[i % len(cols)]
        ax[0].plot(g, [r['gfw_rel_mm'] for r in R], 'o-', color=c, ms=3, label=dv)
        ax[1].plot(g, [r['gfw_K2_mm'] for r in R], 'o-', color=c, ms=3)
        k0 = R[0]['K2_r_at_xeval']
        ax[2].plot(g, [r['K2_r_at_xeval'] / k0 for r in R], 'o-', color=c, ms=3)
        ax[3].semilogy(g, [max(r['Idyn_NL_max_Tmm'], 1e-6) for r in R], 'o-', color=c, ms=3)
    ax[0].axhline(a.x_bsc, color='#0b0b0b', lw=0.8, ls=':'); ax[1].axhline(a.x_bsc, color='#0b0b0b', lw=0.8, ls=':')
    ax[0].set_title('(a) Relative %g %% good-field half width' % (100 * a.tol_rel)); ax[0].set_ylabel('half width (mm)')
    ax[1].set_title('(b) K²-weighted: |r| ≤ %g %% (K_min-gap/K)², table edge 25 mm' % (100 * a.tol_rel)); ax[1].set_ylabel('half width (mm)')
    ax[2].set_title('(c) K²·r at x = %g mm (1 = minimum gap)' % a.x_eval); ax[2].set_ylabel('K²r(x) / K²r(x) at minimum gap')
    ax[2].axhline(1, color='#0b0b0b', lw=0.8, ls=':')
    ax[3].set_title('(d) Nonlinear dynamic integral within ±%g mm' % a.x_bsc); ax[3].set_ylabel('max |I_dyn − linear part| (T·mm)')
    if a.tol_tmm: ax[3].axhline(a.tol_tmm, color='#0b0b0b', lw=0.8, ls=':')
    for x in ax: x.set_xlabel('gap (mm)')
    ax[0].legend(fontsize=7.5)
    fig.suptitle('Good-field region over the gap range: relative roll-off versus what the beam sees\n(dynamic integral ∝ K² dr/dx), %.0f GeV' % a.energy, fontsize=10, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(a.out + '.png', dpi=150); plt.close(fig)

if __name__ == '__main__': main()
