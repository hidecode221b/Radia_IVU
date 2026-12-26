#!/usr/bin/env python
# RADIA_TaperSpectrum_a.py  (v0.01a, 2026-11-24)
#
# Harmonic spectrum of a planar undulator with a linear gap taper: how far the harmonic peaks widen and flatten.
#
# Field model: ideal planar field B(s) = B(g(s)) cos(2 pi s / lambda_u), one-period cosine ramps at both ends, with the local
# peak field from the Radia K-versus-gap table of the device (interpolated in ln K) and a linear gap taper along the device,
#     g(s) = g0 + DG s / L,   -L/2 <= s <= L/2   (DG = gap at the exit minus gap at the entrance; mean gap g0).
# Radiation: far-field single-electron amplitude, integrated by parts so that the straight ends give no edge terms,
#     d2N/(dOmega dw/w) = alpha/(4 pi^2) |J|^2,  J = int d/ds[(theta - beta_perp(s)) / D(s)] exp(i w/c int D ds') ds,
#     D = 1/(2 gamma^2) + |theta - beta_perp|^2 / 2.
# Electron beam: angular divergence (Gaussian, sigma = sqrt(emittance / beta) at the straight centre) by folding the rectangular
# aperture with the divergence (weight of each observation angle); energy spread by a Gaussian of relative width 2 sigma_E.
# Check: the untapered on-axis zero-emittance peak density reproduces the Kim formula 1.744e14 N^2 E^2 I F_n(K) (printed).
#
# Input:  K-versus-gap table (CSV with gap_mm and a K column), e.g. U4Opt_presets/HYBT_K_vs_gap.csv (K_radia) from flux/RADIA_U4OptPresets_b.py
# Output: OUT.csv (spectra), OUT_peaks.csv (per harmonic and taper: peak flux, FWHM, flat-top width within 10 %, line integral),
#         OUT.png
# Example (template hybrid):
#   python RADIA_TaperSpectrum_a.py --kgap U4Opt_presets/HYBT_K_vs_gap.csv --period 20 --nper 49 --gap 6 \
#       --tapers 0 0.05 0.1 0.2 0.4 --harm 1 3 5 7 --betax <beta_x> --betay <beta_y> --out HYBT_taper_g6
import argparse, csv, math
import numpy as np

VERSION = 'v0.01a'
ALPHA = 1 / 137.035999; QE = 1.602176634e-19; MC2 = 0.51099895e-3; HC = 1.23984198e-6   # GeV; eV m

def kim_Fn(n, K):
    from scipy.special import jv
    x = n * K ** 2 / (4 * (1 + K ** 2 / 2))
    return (n * K / (1 + K ** 2 / 2)) ** 2 * (jv((n - 1) / 2, x) - jv((n + 1) / 2, x)) ** 2

def main():
    p = argparse.ArgumentParser(description='Undulator harmonic spectrum with a linear gap taper')
    p.add_argument('--kgap', required=True); p.add_argument('--kcol', default='K_radia')
    p.add_argument('--period', type=float, required=True, help='mm'); p.add_argument('--nper', type=int, required=True)
    p.add_argument('--gap', type=float, required=True, help='mean gap g0 (mm)')
    p.add_argument('--tapers', type=float, nargs='+', default=[0, 0.05, 0.1, 0.2, 0.4], help='DG = exit - entrance gap (mm)')
    p.add_argument('--harm', type=int, nargs='+', default=[1, 3, 5, 7])
    p.add_argument('--energy', type=float, default=3.0); p.add_argument('--current', type=float, default=0.3)
    p.add_argument('--emitx', type=float, default=960e-12); p.add_argument('--emity', type=float, default=9.6e-12)
    p.add_argument('--betax', type=float, default=1.5705); p.add_argument('--betay', type=float, default=0.8052)
    p.add_argument('--sige', type=float, default=7.7e-4)
    p.add_argument('--apx', type=float, default=50e-6, help='aperture half width, horizontal (rad)')
    p.add_argument('--apy', type=float, default=25e-6, help='aperture half width, vertical (rad)')
    p.add_argument('--window', type=float, nargs=2, default=[-0.14, 0.10], help='relative energy window around each harmonic')
    p.add_argument('--de', type=float, default=4e-4, help='relative energy step')
    p.add_argument('--pts', type=int, default=40, help='points per period')
    p.add_argument('--out', default='taper_spectrum')
    p.add_argument('--from-csv', action='store_true', help='reuse OUT.csv (spectra) and redo only the analysis and plot')
    a = p.parse_args()

    T = list(csv.DictReader(open(a.kgap))); gt = np.array([float(r['gap_mm']) for r in T]); kt = np.array([float(r[a.kcol]) for r in T])
    Kof = lambda g: np.exp(np.interp(g, gt, np.log(kt)))
    gam = a.energy / MC2; lam = a.period * 1e-3; L = a.nper * lam; ku = 2 * math.pi / lam
    K0 = float(Kof(a.gap)); E1 = 2 * gam ** 2 * HC / (lam * (1 + K0 ** 2 / 2))          # eV
    dlnK = (math.log(Kof(a.gap + 0.05)) - math.log(Kof(a.gap - 0.05))) / 0.1
    sxp, syp = math.sqrt(a.emitx / a.betax), math.sqrt(a.emity / a.betay)
    print('RADIA_TaperSpectrum_a %s: lambda %g mm x %d, gap %g mm, K %.4f, E1 %.1f eV, dlnK/dg %.4f /mm, sigma_x\' %.1f urad, sigma_y\' %.2f urad'
          % (VERSION, a.period, a.nper, a.gap, K0, E1, dlnK, sxp * 1e6, syp * 1e6))

    # longitudinal grid: device plus 2 periods of drift each side
    Le = L + lam                                                                           # ramps of one period: N full-equivalent periods
    s = np.linspace(-Le / 2 - 2 * lam, Le / 2 + 2 * lam, (a.nper + 5) * a.pts + 1); ds = s[1] - s[0]
    ramp = np.minimum(np.clip((s + Le / 2) / lam, 0, 1), np.clip((Le / 2 - s) / lam, 0, 1))
    env = np.where(ramp < 1, 0.5 - 0.5 * np.cos(math.pi * ramp), 1.0)

    # observation angles (theta_x >= 0, theta_y >= 0 by symmetry) and weights: aperture folded with the beam divergence
    from scipy.special import erf
    def wgt(t, ap, sg): return 0.5 * (erf((ap - t) / (math.sqrt(2) * sg)) + erf((ap + t) / (math.sqrt(2) * sg)))
    tx = np.arange(0, a.apx + 4 * sxp + 1e-9, min(4e-6, sxp / 3)); ty = np.arange(0, a.apy + 4 * syp + 1e-9, min(2.5e-6, a.apy / 6))
    dtx, dty = tx[1] - tx[0], ty[1] - ty[0]
    wx = wgt(tx, a.apx, sxp) * np.where(tx == 0, 1, 2) * dtx; wy = wgt(ty, a.apy, syp) * np.where(ty == 0, 1, 2) * dty

    # photon energies: windows around each harmonic
    Ep = np.unique(np.concatenate([n * E1 * (1 + np.arange(a.window[0], a.window[1] + 1e-12, a.de)) for n in a.harm]))
    w_c = 2 * math.pi * Ep / HC                                                            # omega / c (1/m)
    pref = a.current / QE * 1e-3 * ALPHA / (4 * math.pi ** 2)                              # ph/s/0.1%bw per |J|^2 per rad^2

    res = {}
    if a.from_csv:
        R = list(csv.reader(open(a.out + '.csv'))); Ep = np.array([float(r[0]) for r in R[1:]])
        for j, DG in enumerate(a.tapers): res[DG] = np.array([float(r[j + 1]) for r in R[1:]])
    for DG in ([] if a.from_csv else a.tapers):
        g = a.gap + DG * np.clip(s / L, -0.5, 0.5); K = Kof(g)
        B = K * env * np.cos(ku * s)                                                       # K-units: x'' = -(ku/gamma) * B * ...
        xp = np.cumsum(B) * ds * ku / gam; xp -= np.mean(xp[(s > -Le / 2) & (s < Le / 2)])  # beta_x(s), centred
        xp -= 0.5 * (xp[0] + xp[-1]); x = np.cumsum(xp) * ds; x -= np.mean(x)
        F = np.zeros(len(Ep))
        for i, thx in enumerate(tx):
            for j, thy in enumerate(ty):
                w = wx[i] * wy[j]
                if w < 1e-16: continue
                fx = thx - xp; D = 0.5 / gam ** 2 + 0.5 * (fx ** 2 + thy ** 2)
                Phi = np.cumsum(D) * ds
                gx = np.gradient(fx / D, ds); gy = np.gradient(thy / D, ds)
                Ph = np.exp(1j * np.outer(w_c, Phi).astype(np.float64))
                Jx = Ph @ gx * ds; Jy = Ph @ gy * ds
                F += w * (np.abs(Jx) ** 2 + np.abs(Jy) ** 2)
        F *= pref
        # energy spread: Gaussian of relative width 2 sigma_E, applied per harmonic window
        Fs = np.zeros_like(F)
        for n in a.harm:
            m = (Ep > n * E1 * (1 + a.window[0]) * 0.999) & (Ep < n * E1 * (1 + a.window[1]) * 1.001); e = Ep[m]
            sg = 2 * a.sige * e[:, None]
            G = np.exp(-0.5 * ((e[:, None] - e[None, :]) / sg) ** 2); G /= G.sum(axis=1, keepdims=True)
            Fs[m] = G @ F[m]
        res[DG] = Fs
        print('  taper %.3f mm (K %.4f -> %.4f, |dK/K| %.2f %%): done' % (DG, K[np.argmin(abs(s + L / 2))], K[np.argmin(abs(s - L / 2))], abs(100 * dlnK * DG)), flush=True)

    if a.from_csv: return analyse(a, Ep, res, E1, K0, dlnK, sxp, syp)
    # check against Kim: on-axis, zero emittance, untapered, harmonic 1 (peak search)
    g = np.full_like(s, a.gap); B = Kof(g) * env * np.cos(ku * s); xp = np.cumsum(B) * ds * ku / gam; xp -= np.mean(xp[(s > -Le / 2) & (s < Le / 2)])
    D = 0.5 / gam ** 2 + 0.5 * xp ** 2; Phi = np.cumsum(D) * ds; gx = np.gradient(-xp / D, ds)
    e1 = E1 * (1 + np.linspace(-0.02, 0.005, 400)); J = np.exp(1j * np.outer(2 * math.pi * e1 / HC, Phi)) @ gx * ds
    pk = pref * np.max(np.abs(J) ** 2) * 1e-6
    kim = 1.744e14 * a.nper ** 2 * a.energy ** 2 * a.current * kim_Fn(1, K0)
    print('  check n=1 on axis: %.3e ph/s/mrad2/0.1%%bw (Kim %.3e, ratio %.3f)' % (pk, kim, pk / kim))

    with open(a.out + '.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['E_eV'] + ['flux_DG%g' % d for d in a.tapers]); [wr.writerow([Ep[i]] + [res[d][i] for d in a.tapers]) for i in range(len(Ep))]
    analyse(a, Ep, res, E1, K0, dlnK, sxp, syp)

def analyse(a, Ep, res, E1, K0, dlnK, sxp, syp):
    """per harmonic and taper, inside -8 % .. +6 % of n E1: peak, FWHM (outermost half-maximum points), plateau = outermost points at
    80 % of the peak and the ripple (lowest flux between them / peak), integrated line flux; expected spread (K^2/(1+K^2/2)) dK/K."""
    rows = []; S = K0 ** 2 / (1 + K0 ** 2 / 2)
    for n in a.harm:
        m = (Ep > n * E1 * 0.92) & (Ep < n * E1 * 1.06); e = Ep[m]
        for DG in a.tapers:
            y = res[DG][m]; k = int(np.argmax(y)); pkv = y[k]
            def outer(fr):
                ok = np.where(y >= fr * pkv)[0]; return ok[0], ok[-1]
            l5, h5 = outer(0.5); l8, h8 = outer(0.8)
            rows.append(dict(harmonic=n, taper_mm=DG, dK_over_K_pct=abs(100 * dlnK * DG), expected_spread_pct=100 * S * abs(dlnK * DG), natural_width_pct=100 / (n * a.nper),
                             E_peak_eV=e[k], flux_peak=pkv, rel_to_untapered=pkv / res[a.tapers[0]][m].max(),
                             fwhm_eV=e[h5] - e[l5], fwhm_pct=100 * (e[h5] - e[l5]) / (n * E1), plateau80_eV=e[h8] - e[l8], plateau80_from_eV=e[l8], plateau80_to_eV=e[h8],
                             ripple_min_over_peak=float(y[l8:h8 + 1].min() / pkv), line_integral=float(np.trapezoid(y, e) / (n * E1) * 1e3)))
    with open(a.out + '_peaks.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print('  n  taper  |dK/K|%  spread%  natural%  peak flux  rel   FWHM eV (%)     plateau80 eV  ripple  line integral (rel)')
    for r in rows:
        r0 = [q for q in rows if q['harmonic'] == r['harmonic']][0]
        print('  %d  %5.2f  %6.2f  %6.2f  %6.2f    %.2e  %.2f  %6.1f (%4.2f)  %7.1f    %.2f   %.2f' % (r['harmonic'], r['taper_mm'], r['dK_over_K_pct'], r['expected_spread_pct'],
              r['natural_width_pct'], r['flux_peak'], r['rel_to_untapered'], r['fwhm_eV'], r['fwhm_pct'], r['plateau80_eV'], r['ripple_min_over_peak'], r['line_integral'] / r0['line_integral']))
    plot(a, Ep, res, E1, K0, rows, sxp, syp, dlnK)
    print('Saved: %s.csv, %s_peaks.csv, %s.png' % (a.out, a.out, a.out))

def plot(a, Ep, res, E1, K0, rows, sxp, syp, dlnK):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.color': '#e4e3df', 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})
    cols = ['#0b0b0b', '#2a78d6', '#1baf7a', '#eb6834', '#7B4FC4', '#8D6E63']
    hz = [n for n in a.harm if n > 1][:3] or a.harm
    fig = plt.figure(figsize=(15, 8.6)); gs = fig.add_gridspec(2, len(hz))
    ax0 = fig.add_subplot(gs[0, :])
    for i, DG in enumerate(a.tapers):
        yy = np.maximum(res[DG], 1e8).astype(float); xx = Ep / 1e3
        br = np.where(np.diff(Ep) > 3 * a.de * Ep[:-1])[0] + 1; xx = np.insert(xx, br, np.nan); yy = np.insert(yy, br, np.nan)
        ax0.semilogy(xx, yy, color=cols[i % len(cols)], lw=1.1 if DG else 1.4,
                     label='ΔG = %g mm (|ΔK/K| = %.1f %%)' % (DG, abs(100 * dlnK * DG)) if DG else 'no taper')
    ax0.set_xlabel('photon energy (keV)'); ax0.set_ylabel('flux (ph/s/0.1 % bw)')
    top = max(res[a.tapers[0]].max(), 1); ax0.set_ylim(top * 3e-3, top * 2)
    ax0.set_title('(a) Odd harmonics at %g mm mean gap (K = %.2f, E1 = %.0f eV): flux through %g × %g µrad² (H × V)' % (a.gap, K0, E1, 2e6 * a.apx, 2e6 * a.apy))
    ax0.legend(fontsize=8, ncol=len(a.tapers), loc='upper right')
    for j, n in enumerate(hz):
        ax = fig.add_subplot(gs[1, j]); m = (Ep > n * E1 * (1 + a.window[0])) & (Ep < n * E1 * (1 + a.window[1]))
        for i, DG in enumerate(a.tapers):
            ax.plot(Ep[m], res[DG][m], color=cols[i % len(cols)], lw=1.3)
            r = [q for q in rows if q['harmonic'] == n and q['taper_mm'] == DG][0]
            ax.plot([r['plateau80_from_eV'], r['plateau80_to_eV']], [0.8 * r['flux_peak']] * 2, color=cols[i % len(cols)], lw=3, alpha=0.45, solid_capstyle='butt')
        ax.set_xlabel('photon energy (eV)'); ax.set_ylabel('flux (ph/s/0.1 % bw)'); ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        ax.set_title('(%s) Harmonic %d (bars: outermost 80 %% points)' % ('bcd'[j], n))
        ax.set_xlim(n * E1 * (1 - 0.12), n * E1 * (1 + 0.07))
    fig.suptitle('Gap taper: harmonic spectrum of a %g mm × %d undulator, %.0f GeV, %.0f mA, divergence %.1f / %.1f µrad, energy spread %.1e (ΔG = exit − entrance gap)'
                 % (a.period, a.nper, a.energy, a.current * 1e3, sxp * 1e6, syp * 1e6, a.sige), fontsize=10, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(a.out + '.png', dpi=150); plt.close(fig)

if __name__ == '__main__': main()
