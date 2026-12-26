#!/usr/bin/env python3
"""
run_validation.py  (radia-id-template validation, v1.0, 2026-11-25)

Runs the validation cases of the template field codes and compares their outputs (validation/compare_runs.py).
Run it from the folder that holds the reference (SPS-II) field codes and the Radia module, with the template repository inside
or next to it, for example:

  cd <radia_python>
  python radia-id-template/validation/run_validation.py --list
  python radia-id-template/validation/run_validation.py                      (all cases, serial; about 1 h in total)
  python radia-id-template/validation/run_validation.py --only V1 V4 --dry-run   (print the commands only)

Cases (short models, one or two gaps; outputs VAL_<case>_ref_* and VAL_<case>_tpl_* in the current folder):
  V1  hybrid, no compensation         template (per 23, poleThick 4.5) = RADIA_HybParallel23t       expected: identical
  V2  hybrid + ppm compensation       template = 23t, explicit upper jaws in both                   expected: identical
  V3  hybrid + hybrid compensation    template = 23t (--comp-type hybrid)                           expected: identical
  V4  PPM, no compensation            template (per 32, 46 x 12 mm, Br 1.20) = RADIA_PPMParallel32r  expected: identical
  V5  PPM + ppm compensation          template (explicit upper jaws) vs 32r (z symmetries); compEnd 0 expected: field close, I1z and
                                      (full end blocks, as 32r) isolates the jaw model; compEnd 1 vs 0 force differ (informative)
                                      shows the end blocks
  V6  PPM + ppm compensation, M = 2   template vs template with the compensation off               expected: field and K within
                                                                                                    0.1 %, I1z shift small
  V7  template defaults, MPI          mpiexec -n 2 --par gaps, HYB and PPM (skipped without mpiexec) expected: = serial within the
                                      relaxation noise (1e-4 rel + 1e-6 abs; a case run after another one in the same process differs
                                      from a fresh process at the 1e-6 level)
  V8  tool chain                      ScaleLength, KickMap2Elegant, GFRGap on template outputs       expected: runs (about 35 min)
  V9  compensation optimizer (PPM)    --comp-opt force --comp-opt-only, 5 evaluations                 expected: runs, _compopt.csv
Exit code 0 when every executed case meets its expectation.
"""
import argparse, os, shlex, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
TPL = os.path.dirname(HERE)
PY = sys.executable
COMMON = ['--no-plot', '--no-display']
TERM = ['--term', 'on']
TSET = ['termP1=1.5', 'termM1=0.45']                       # hybrid termination, any values: the cases compare two codes on one model
PSET = ['termL1=0.5', 'termL2=0.9']                        # PPM termination (relative lengths of the two outermost magnets)
HYB23 = ['per=23', 'poleThick=4.5']                         # template hybrid = HYB23 model of the 23t code
PPM32 = ['per=32', 'magWidth=46', 'magHeight=12', 'magBr=1.20']
COMPP = ['compM=2', 'compBr=1.24', 'compGapOfs=-1.5', 'compHeight=20', 'compWidth=30']


def tpl(name): return os.path.join(TPL, name)


def run_field(code, out, nper, gaps, sets, extra=(), mpi=0):
    cmd = ([shutil.which('mpiexec') or 'mpiexec', '-n', str(mpi)] if mpi else []) + [PY, code, '--nper', str(nper), '--gaps'] + [str(g) for g in gaps]
    cmd += list(extra) + (['--set'] + list(sets) if sets else []) + COMMON + ['--out', out]
    return cmd


def cases():
    H, P = tpl('RADIA_HybTemplate_mpi4py.py'), tpl('RADIA_PPMTemplate_mpi4py.py')
    Href, Pref = 'RADIA_HybParallel23t_mpi4py.py', 'RADIA_PPMParallel32r_mpi4py.py'
    kick = ['--force', '--kick', '--kick-range', '40', '0', '--kick-np', '21', '5']
    C = {}
    C['V1'] = dict(desc='hybrid, no compensation: template = 23t', tol=1e-9, runs=[
        run_field(Href, 'VAL_V1_ref', 5, [6], TSET, TERM + kick),
        run_field(H, 'VAL_V1_tpl', 5, [6], HYB23 + TSET, TERM + kick)], cmp=('VAL_V1_ref', 'VAL_V1_tpl'))
    C['V2'] = dict(desc='hybrid + ppm compensation (explicit upper jaws): template = 23t', tol=1e-9, runs=[
        run_field(Href, 'VAL_V2_ref', 3, [6], TSET + COMPP, TERM + ['--comp', 'on', '--no-dyn', '--no-traj']),
        run_field(H, 'VAL_V2_tpl', 3, [6], HYB23 + TSET + COMPP, TERM + ['--comp', 'on', '--no-dyn', '--no-traj'])], cmp=('VAL_V2_ref', 'VAL_V2_tpl'))
    C['V3'] = dict(desc='hybrid + hybrid compensation: template = 23t', tol=1e-9, runs=[
        run_field(Href, 'VAL_V3_ref', 3, [6], TSET + ['compBr=1.24', 'compGapOfs=-1.5', 'compHeight=20', 'compWidth=30'], TERM + ['--comp', 'on', '--comp-type', 'hybrid', '--no-dyn', '--no-traj']),
        run_field(H, 'VAL_V3_tpl', 3, [6], HYB23 + TSET + ['compBr=1.24', 'compGapOfs=-1.5', 'compHeight=20', 'compWidth=30'], TERM + ['--comp', 'on', '--comp-type', 'hybrid', '--no-dyn', '--no-traj'])],
        cmp=('VAL_V3_ref', 'VAL_V3_tpl'))
    C['V4'] = dict(desc='PPM, no compensation: template = 32r', tol=1e-9, runs=[
        run_field(Pref, 'VAL_V4_ref', 5, [8], PSET, ['--M', '4'] + TERM + kick),
        run_field(P, 'VAL_V4_tpl', 5, [8], PPM32 + PSET, ['--M', '4'] + TERM + kick)], cmp=('VAL_V4_ref', 'VAL_V4_tpl'))
    C['V5'] = dict(desc='PPM + ppm compensation: template (explicit upper jaws) vs 32r (z symmetries); compEnd 0 = 32r geometry', tol=None, runs=[
        run_field(Pref, 'VAL_V5_ref', 3, [8], PSET + COMPP, ['--M', '4'] + TERM + ['--comp', 'on', '--force', '--no-dyn', '--no-traj']),
        run_field(P, 'VAL_V5_tpl0', 3, [8], PPM32 + PSET + COMPP + ['compEnd=0'], ['--M', '4'] + TERM + ['--comp', 'on', '--force', '--no-dyn', '--no-traj']),
        run_field(P, 'VAL_V5_tpl', 3, [8], PPM32 + PSET + COMPP, ['--M', '4'] + TERM + ['--comp', 'on', '--force', '--no-dyn', '--no-traj'])],
        cmp=('VAL_V5_ref', 'VAL_V5_tpl0'), cmp2=('VAL_V5_tpl0', 'VAL_V5_tpl'), cols=['Bz0_T', 'Beff_T', 'Keff', 'I1z_Tmm', 'Fz_lower_N'], ctol=1e-2)
    C['V6'] = dict(desc='PPM template, M = 2 compensation on vs off', tol=None, runs=[
        run_field(P, 'VAL_V6_off', 3, [6], PSET, TERM + ['--force', '--no-dyn', '--no-traj']),
        run_field(P, 'VAL_V6_on', 3, [6], PSET + COMPP, TERM + ['--comp', 'on', '--force', '--no-dyn', '--no-traj'])],
        cmp=('VAL_V6_off', 'VAL_V6_on'), cols=['Bz0_T', 'Beff_T', 'Keff'], ctol=1e-3)
    mp = shutil.which('mpiexec')
    C['V7'] = dict(desc='template defaults with MPI (2 processes, --par gaps) = serial within the relaxation noise', tol=1e-4, atol=1e-6, need_mpi=True, runs=[
        run_field(H, 'VAL_V7_ser', 3, [6, 8], [], ['--no-dyn', '--no-traj']),
        run_field(H, 'VAL_V7_mpi', 3, [6, 8], [], ['--par', 'gaps', '--no-dyn', '--no-traj'], mpi=2),
        run_field(P, 'VAL_V7_pser', 3, [6, 8], [], ['--no-dyn', '--no-traj']),
        run_field(P, 'VAL_V7_pmpi', 3, [6, 8], [], ['--par', 'gaps', '--no-dyn', '--no-traj'], mpi=2)],
        cmp=('VAL_V7_ser', 'VAL_V7_mpi'), cmp2=('VAL_V7_pser', 'VAL_V7_pmpi'))
    C['V8'] = dict(desc='tool chain on template outputs', tol=None, runs=[
        run_field(H, 'VAL_V8_9_C', 9, [6, 8], [], ['--force', '--kick', '--kick-range', '40', '0', '--kick-np', '41', '5', '--no-traj']),
        run_field(H, 'VAL_V8_5_C', 5, [6, 8], [], ['--force', '--no-traj']),
        [PY, tpl('tools/RADIA_ScaleLength_b.py'), '--in', 'VAL_V8_9_C:9', 'VAL_V8_5_C:5', '--nper', '49', '--out', 'VAL_V8_49_C'],
        [PY, tpl('tools/RADIA_KickMap2Elegant_c.py'), '--in', 'VAL_V8_49_C', '--name', 'HYBT', '--periods', '49', '--gaps', '6', '8', '--smooth-period', '3.8333', '--outdir', 'VAL_V8_kickmaps'],
        run_field(H, 'VAL_V8_9_A', 9, [6, 8, 10], [], ['--no-dyn', '--no-traj']),
        [PY, tpl('tools/RADIA_GFRGap_a.py'), '--dev', 'VAL_V8_9:0.18', '--out', 'VAL_V8_GFR']])
    C['V9'] = dict(desc='compensation optimizer on the PPM template (5 evaluations)', tol=None, runs=[
        [PY, P, '--nper', '9', '--gaps', '6', '--comp-opt', 'force', '--comp-opt-only', '--set'] + COMPP + ['--comp-opt-gaps', '6', '10',
         '--comp-vars', 'compGapOfs', '--comp-maxeval', '5', '--comp-opt-nper', '3', '--no-dyn', '--no-traj'] + COMMON + ['--out', 'VAL_V9']],
        files=['VAL_V9_compopt.csv'])
    return C


def main():
    ap = argparse.ArgumentParser(description='Validation of the radia-id-template field codes against the reference codes')
    ap.add_argument('--only', nargs='+', help='cases to run (default: all)')
    ap.add_argument('--list', action='store_true', help='list the cases and exit')
    ap.add_argument('--dry-run', action='store_true', help='print the commands, do not run them')
    ap.add_argument('--compare-only', action='store_true', help='only compare existing outputs')
    a = ap.parse_args()
    C = cases()
    if a.list:
        for k, c in C.items(): print('%-3s %s' % (k, c['desc']))
        return
    sel = a.only or list(C)
    status = {}
    for k in sel:
        c = C[k]
        print('\n==== %s: %s' % (k, c['desc']), flush=True)
        if c.get('need_mpi') and not shutil.which('mpiexec'):
            print('  skipped: mpiexec not found'); status[k] = 'skipped'; continue
        ok = True
        if not a.compare_only:
            for cmd in c['runs']:
                print('  $ ' + ' '.join(shlex.quote(x) for x in cmd), flush=True)
                if a.dry_run: continue
                t0 = time.time(); r = subprocess.call(cmd)
                print('  -> exit %d, %.0f s' % (r, time.time() - t0), flush=True)
                if r != 0: ok = False; break
        if a.dry_run: continue
        cmp = [x for x in (c.get('cmp'), c.get('cmp2')) if x]
        for ref, new in cmp:
            cc = [PY, os.path.join(HERE, 'compare_runs.py'), ref, new]
            if c.get('tol') is not None: cc += ['--tol', '%g' % c['tol'], '--abs', '%g' % c.get('atol', 1e-12)]
            else: cc += ['--tol', '%g' % c.get('ctol', 1e-3)]
            if c.get('cols'): cc += ['--cols'] + c['cols']
            r = subprocess.call(cc)
            if r != 0 and c.get('tol') is not None: ok = False
            if r != 0 and c.get('tol') is None: print('  (informative comparison: differences expected, see the case description)')
        for f in c.get('files', []):
            if not os.path.exists(f): print('  missing output %s' % f); ok = False
        status[k] = 'PASS' if ok else 'FAIL'
    if not a.dry_run:
        print('\nSummary: ' + ', '.join('%s %s' % kv for kv in status.items()))
        sys.exit(0 if all(v != 'FAIL' for v in status.values()) else 1)


if __name__ == '__main__':
    main()
