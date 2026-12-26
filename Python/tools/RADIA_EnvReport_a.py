#!/usr/bin/env python3
"""
RADIA_EnvReport_a.py  (v0.01a, 2026-11-21)

Records the calculation environment of the Radia ID simulations, for the report section "Simulation conditions":
operating system, CPU (model, logical/physical cores), memory, GPU, Python, the numerical packages, the MPI library,
the Radia build (version, file, date, MD5) and every simulation code of the chain (file date, size, MD5).
Only the standard library is required; psutil, mpi4py, cupy and nvidia-smi are used when present.

Usage (run once on each computer, from any folder; the codes are found relative to this file):
  python tools/RADIA_EnvReport_a.py --label <computer> --out env_<computer>.json
"""
import argparse, datetime, hashlib, importlib, json, os, platform, subprocess, sys

VERSION = 'v0.01a'
CODES = ['RADIA_HybTemplate_mpi4py.py', 'RADIA_PPMTemplate_mpi4py.py', 'radia_vtk.py', 'radia_fastfield.py',
         'tools/RADIA_ScaleLength_b.py', 'tools/RADIA_KickMap2Elegant_c.py', 'tools/RADIA_MeasureRun_a.py', 'tools/RADIA_GFRGap_a.py',
         'tools/RADIA_TaperSpectrum_a.py', 'tools/RADIA_EnvReport_a.py', 'correction/RADIA_IDCorrection_b.py', 'correction/RADIA_MagicFinger_d.py',
         'correction/RADIA_SteeringCoils_a.py', 'flux/RADIA_U4OptPresets_b.py', 'validation/compare_runs.py']
PACKAGES = ['numpy', 'scipy', 'matplotlib', 'mpi4py', 'pyvista', 'vtk', 'docx', 'PIL', 'cupy', 'psutil']


def md5(fn):
    h = hashlib.md5()
    with open(fn, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ''


def cpu_model():
    s = platform.system()
    if s == 'Windows':
        out = run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'])
        return out or platform.processor()
    if s == 'Darwin':
        return run(['sysctl', '-n', 'machdep.cpu.brand_string']) or platform.processor()
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'): return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def os_name():
    s = platform.system()
    if s == 'Windows':
        cap = run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_OperatingSystem).Caption'])
        return '%s (build %s)' % (cap or 'Windows ' + platform.release(), platform.version())
    if s == 'Darwin':
        return 'macOS %s' % platform.mac_ver()[0]
    try:
        d = dict(l.strip().split('=', 1) for l in open('/etc/os-release') if '=' in l)
        return d.get('PRETTY_NAME', '').strip('"') or platform.platform()
    except OSError:
        return platform.platform()


def memory_gb():
    try:
        import psutil; return round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    s = platform.system()
    if s == 'Windows':
        import ctypes
        class M(ctypes.Structure):
            _fields_ = [('l', ctypes.c_ulong), ('m', ctypes.c_ulong), ('t', ctypes.c_ulonglong), ('a', ctypes.c_ulonglong),
                        ('tp', ctypes.c_ulonglong), ('ap', ctypes.c_ulonglong), ('tv', ctypes.c_ulonglong), ('av', ctypes.c_ulonglong), ('x', ctypes.c_ulonglong)]
        m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return round(m.t / 2 ** 30, 1)
    if s == 'Darwin':
        v = run(['sysctl', '-n', 'hw.memsize']); return round(int(v) / 2 ** 30, 1) if v else None
    try:
        return round(int(open('/proc/meminfo').readline().split()[1]) / 2 ** 20, 1)
    except Exception:
        return None


def physical_cores():
    try:
        import psutil; return psutil.cpu_count(logical=False)
    except Exception:
        pass
    s = platform.system()
    if s == 'Windows':
        v = run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum'])
    elif s == 'Darwin':
        v = run(['sysctl', '-n', 'hw.physicalcpu'])
    else:
        v = ''
    return int(v) if v.isdigit() else None


def main():
    ap = argparse.ArgumentParser(description='Record the calculation environment of the Radia simulations')
    ap.add_argument('--label', default=platform.node() or 'computer', help='name of this computer in the report (e.g. PC, laptop)')
    ap.add_argument('--out', default=None, help='output JSON (default env_<label>.json)')
    ap.add_argument('--u4opt', default=None, help='U4Opt v3 Python folder (optional)')
    a = ap.parse_args()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root (this file is in tools/)
    E = {'tool': 'RADIA_EnvReport_a ' + VERSION, 'date': datetime.datetime.now().isoformat(timespec='seconds'), 'label': a.label,
         'os': os_name(), 'machine': platform.machine(), 'cpu': cpu_model(), 'logical_cores': os.cpu_count(), 'physical_cores': physical_cores(),
         'memory_GB': memory_gb(), 'python': sys.version.split()[0], 'python_impl': platform.python_implementation()}
    gpu = run(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'])
    E['gpu'] = gpu or 'none detected'
    pk = {}
    for name in PACKAGES:
        try:
            m = importlib.import_module(name)
            pk[name] = getattr(m, '__version__', getattr(m, 'VERSION', 'installed'))
            if name == 'vtk': pk[name] = m.vtkVersion.GetVTKVersion()
        except Exception:
            pk[name] = None
    try:
        from mpi4py import MPI
        E['mpi_library'] = MPI.Get_library_version().strip().splitlines()[0]
    except Exception:
        E['mpi_library'] = None
    E['packages'] = {k: str(v) if v is not None else None for k, v in pk.items()}
    try:
        sys.path.insert(0, here); import radia as rad
        f = rad.__file__
        E['radia'] = {'version': str(rad.UtiVer()), 'file': os.path.basename(f), 'date': datetime.datetime.fromtimestamp(os.path.getmtime(f)).isoformat(timespec='seconds'),
                      'size': os.path.getsize(f), 'md5': md5(f)}
    except Exception as e:
        E['radia'] = {'error': str(e)}
    try:
        if a.u4opt: sys.path.insert(0, a.u4opt)
        import u4opt; E['u4opt'] = getattr(u4opt, '__version__', 'installed')
    except Exception:
        E['u4opt'] = None
    codes = {}
    for c in CODES:
        fn = os.path.join(here, *c.split('/'))
        if os.path.exists(fn):
            codes[c] = {'date': datetime.datetime.fromtimestamp(os.path.getmtime(fn)).isoformat(timespec='seconds'), 'size': os.path.getsize(fn), 'md5': md5(fn)}
        else:
            codes[c] = None
    E['codes'] = codes
    out = a.out or 'env_%s.json' % a.label
    json.dump(E, open(out, 'w'), indent=1)
    print('%s: %s | %s | %s logical / %s physical cores | %s GB | GPU %s' % (a.label, E['os'], E['cpu'], E['logical_cores'], E['physical_cores'], E['memory_GB'], E['gpu']))
    print('Python %s | %s | Radia %s (%s, %s) | U4Opt %s' % (E['python'], E['mpi_library'], E['radia'].get('version'), E['radia'].get('file'), E['radia'].get('date', '')[:10], E['u4opt']))
    print('packages: ' + ', '.join('%s %s' % (k, v) for k, v in E['packages'].items() if v))
    print('codes: %d of %d found; saved %s' % (sum(1 for v in codes.values() if v), len(codes), out))


if __name__ == '__main__':
    main()
