#!/usr/bin/env python3
#############################################################################
# RADIA run meter: wall time and peak memory of one command
# v 0.01a (2026-11-10)
#
# Runs a command (normally one serial field-code process) and prints its wall time and peak memory, so that the
# number of MPI processes of a scan can be chosen (n <= available memory / peak per process). Standard library only;
# Windows, macOS and Linux.
#
# Usage (everything after -- is the command; the interpreter of this script runs a leading 'python'):
#   python RADIA_MeasureRun_a.py -- python RADIA_HybTemplate_mpi4py.py --nper 15 --gaps 6 --comp on --set compM=2 --no-dyn --no-traj --no-plot --no-display --out Hyb23_T15
#   python RADIA_MeasureRun_a.py --log meter.csv -- python ...        (also append one line to meter.csv)
#
# Peak memory: Windows - PeakWorkingSetSize of the process (GetProcessMemoryInfo, read after it ends and sampled while
# it runs); macOS / Linux - ru_maxrss of the finished child processes (getrusage RUSAGE_CHILDREN; the largest child).
# Measure serial runs: under mpiexec the value is that of the launcher or of one rank only.
#############################################################################

from __future__ import print_function
import argparse, csv, datetime, os, subprocess, sys, threading, time

def win_peak(_popen):
    """Peak working set [bytes] of a Windows process from its handle (None if unavailable)."""
    import ctypes
    from ctypes import wintypes
    class PMC(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD), ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t), ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    try:
        fn = ctypes.WinDLL('psapi').GetProcessMemoryInfo
    except Exception:
        fn = ctypes.WinDLL('kernel32').K32GetProcessMemoryInfo
    fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    ok = fn(wintypes.HANDLE(int(_popen._handle)), ctypes.byref(c), c.cb)
    return int(c.PeakWorkingSetSize) if ok else None

def main():
    p = argparse.ArgumentParser(description='Wall time and peak memory of one command (Windows, macOS, Linux).')
    p.add_argument('--log', help='append "date, command, exit, seconds, peak_GB" to this CSV file')
    p.add_argument('--sample', type=float, default=2.0, help='sampling interval on Windows [s] (default 2)')
    p.add_argument('cmd', nargs=argparse.REMAINDER, help='-- command ...')
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ['--'] else a.cmd
    if(not cmd): p.error('give the command after --')
    if(os.path.basename(cmd[0]).lower() in ('python', 'python3', 'python.exe', 'python3.exe')): cmd[0] = sys.executable
    if('mpiexec' in os.path.basename(cmd[0]).lower() or 'mpirun' in os.path.basename(cmd[0]).lower()):
        print('Note: under mpiexec the peak memory is that of the launcher or one process only; measure a serial run.')
    t0 = time.time(); peak = [0]
    proc = subprocess.Popen(cmd)
    stop = threading.Event()
    if(os.name == 'nt'):
        def sampler():
            while not stop.is_set():
                try:
                    v = win_peak(proc)
                    if v: peak[0] = max(peak[0], v)
                except Exception: pass
                stop.wait(a.sample)
        th = threading.Thread(target=sampler, daemon=True); th.start()
    try: rc = proc.wait()
    except KeyboardInterrupt: proc.terminate(); rc = proc.wait()
    dt = time.time() - t0; stop.set()
    if(os.name == 'nt'):
        try:
            v = win_peak(proc)
            if v: peak[0] = max(peak[0], v)
        except Exception: pass
    else:
        import resource
        r = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        peak[0] = r if sys.platform == 'darwin' else r*1024 #bytes on macOS, kB on Linux
    gb = peak[0]/1.e9
    out = next((cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == '--out'), os.path.basename(cmd[-1]))
    print('RUN METER %s: exit %d, %.0f s (%.1f min), peak memory %.2f GB' % (out, rc, dt, dt/60., gb), flush=True)
    if(a.log):
        new = not os.path.exists(a.log)
        with open(a.log, 'a', newline='') as f:
            w = csv.writer(f)
            if(new): w.writerow(['date', 'out', 'exit', 'seconds', 'peak_GB', 'command'])
            w.writerow([datetime.datetime.now().isoformat(timespec='seconds'), out, rc, '%.0f' % dt, '%.3f' % gb, ' '.join(cmd)])
    sys.exit(rc)

if __name__ == '__main__':
    main()
