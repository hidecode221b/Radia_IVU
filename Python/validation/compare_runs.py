#!/usr/bin/env python3
"""
compare_runs.py  (radia-id-template validation, v1.0, 2026-11-25)

Compare the outputs of two runs of the field codes, case by case: PREFIX_summary.csv (every numeric column) and, if present in
both, the kick maps PREFIX_kick_g<gap>.txt. Used to check that the template codes reproduce the codes they come from
(same model -> identical numbers) and to compare two models of the same device (e.g. symmetric and explicit upper jaws).

  python validation/compare_runs.py REF_PREFIX NEW_PREFIX [--tol 1e-6] [--abs 1e-9] [--cols Bz0_T Keff ...] [--show 12]

A column passes when |new - ref| <= abs + tol * |ref| for every case; the time columns are ignored. Exit code 0 when everything
passes, 1 otherwise. Columns missing in one of the runs are listed but do not fail the check.
"""
import argparse, csv, glob, math, os, re, sys

SKIP = re.compile(r'(time|_s$|relax_iter|date|host|rank)', re.I)


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def rows(pre):
    fn = pre + '_summary.csv'
    if not os.path.exists(fn): raise SystemExit('not found: %s' % fn)
    return list(csv.DictReader(open(fn)))


def read_kick(fn):
    vals = [l.split() for l in open(fn) if l.strip() and not l.startswith('#')]
    out = []
    for v in vals:
        for t in v:
            x = num(t)
            if x is not None: out.append(x)
    return out


def main():
    p = argparse.ArgumentParser(description='Compare two field-code runs (summary and kick maps)')
    p.add_argument('ref'); p.add_argument('new')
    p.add_argument('--tol', type=float, default=1e-6, help='relative tolerance (default 1e-6)')
    p.add_argument('--abs', type=float, default=1e-9, help='absolute tolerance (default 1e-9)')
    p.add_argument('--cols', nargs='+', help='compare only these columns')
    p.add_argument('--show', type=int, default=12, help='largest differences listed (default 12)')
    a = p.parse_args()
    R, N = rows(a.ref), rows(a.new)
    if len(R) != len(N): print('different number of cases: %d / %d (compared: %d)' % (len(R), len(N), min(len(R), len(N))))
    cols = a.cols or [c for c in R[0] if c in N[0] and not SKIP.search(c)]
    miss = [c for c in R[0] if c not in N[0]] + [c for c in N[0] if c not in R[0]]
    res = []
    for c in cols:
        worst = None
        for i, (r, n) in enumerate(zip(R, N)):
            x, y = num(r.get(c)), num(n.get(c))
            if x is None and y is None: continue
            if x is None or y is None:
                if worst is None or worst[0] < math.inf: worst = (math.inf, math.inf, i, r.get(c), n.get(c))
                continue
            d = abs(y - x); q = d / (a.abs + a.tol * abs(x))
            if worst is None or q > worst[0]: worst = (q, d / abs(x) if x else d, i, x, y)
        if worst is not None: res.append((c,) + worst)
    bad = [r for r in res if r[1] > 1]
    print('compare %s (reference) and %s: %d cases, %d columns, tol %g rel + %g abs' % (a.ref, a.new, min(len(R), len(N)), len(res), a.tol, a.abs))
    for c, q, rel, i, x, y in sorted(res, key=lambda t: -t[1])[:a.show]:
        print('  %-24s case %-3s %-16s %-16s rel %.3g  %s' % (c, i, x, y, rel, 'FAIL' if q > 1 else 'ok'))
    if miss: print('  columns in one run only: %s' % ', '.join(miss))
    nk = 0
    for fr in sorted(glob.glob(a.ref + '_kick_g*.txt')):
        fn = a.new + fr[len(a.ref):]
        if not os.path.exists(fn): continue
        kr, kn = read_kick(fr), read_kick(fn); nk += 1
        if len(kr) != len(kn): print('  kick map %s: different size' % os.path.basename(fn)); bad.append(fn); continue
        sc = max(abs(v) for v in kr) or 1.0
        d = max(abs(u - v) for u, v in zip(kr, kn)) / sc
        ok = d <= a.tol
        print('  kick map %-28s max |diff| / max |value| = %.3g  %s' % (os.path.basename(fn), d, 'ok' if ok else 'FAIL'))
        if not ok: bad.append(fn)
    print('RESULT: %s (%d of %d columns outside the tolerance%s)' % ('PASS' if not bad else 'DIFFERENT', len([r for r in res if r[1] > 1]), len(res),
                                                                    ', %d kick maps' % nk if nk else ''))
    sys.exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
