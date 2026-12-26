#############################################################################
# radia_fastfield.py  (v0.01, 2026-11-03; used by RADIA_PPMParallel32o / RADIA_HybParallel19o and later)
# Field of a RELAXED Radia structure evaluated outside Radia: on an NVIDIA GPU (CUDA kernel through CuPy) or with NumPy.
#
# Radia models every element as a convex polyhedron with uniform magnetization M (in T, i.e. mu0*M). Its field is that
# of the surface charges sigma = M.n on its faces:
#     mu0*H(r) = 1/(4 pi) sum_f sigma_f I_f(r),   I_f(r) = n_f*Omega_f(r) + sum_edges m_e*ln((R2 + s2)/(R1 + s1))
#     B(r)     = mu0*H(r) + M (r inside)  =  1/(4 pi) [ sum_f Omega_f (sigma_f n_f - M) + sum_edges ... ]
# Omega_f = signed solid angle of face f seen from r (Van Oosterom-Strackee, per triangle); m_e = outward in-plane edge
# normal; the edge integral of dl/R does not depend on the edge direction, so the m-terms of shared edges are merged.
# The second form of B uses sum_f Omega_f = -4 pi inside an element and 0 outside, so no inside test is needed.
# Elements and their symmetry images (TrfZerPerp/TrfZerPara/translations) come from rad.ObjM (centres, M of all images)
# and rad.ObjDrwVTK of the base leaf elements; each image block is matched by an axis-aligned isometry x -> Q*x + t.
#
# Points in a face plane shared by two elements (subdivision faces) are counted in exactly one of them (tie-break on the face
# normal), in fp64 and fp32. Points exactly on an outer surface (a grid plane through a magnet face or chamfer) are ambiguous:
# the field jumps there by about M, and rad.Fld may return the other one-sided value. Edge terms of points exactly on an edge
# (singular) are left out.
# Precision: fp64 agrees with rad.Fld to about 1e-10 T; fp32 to a few 1e-6 T (enough for field maps, roll-off and
# good-field widths; NOT for field integrals, trajectories or dynamic integrals).
#############################################################################
import time
import numpy as np

COMP_IDX = {'bx':0, 'by':1, 'bz':2, 'hx':3, 'hy':4, 'hz':5}

def _kids(_rad, _o):
    try: return _rad.ObjCntStuf(_o)
    except Exception: return []

def leaves(_rad, _o):
    """Leaf (relaxable) elements of an object, in the order rad.ObjM lists them."""
    s = _kids(_rad, _o)
    if(not s): return [_o]
    out = []
    for c in s: out += leaves(_rad, c)
    return out

def _fit_block(cb, ci):
    Q = np.ones(3); t = np.zeros(3)
    for k in range(3):
        tp = (ci[:, k] - cb[:, k]).mean(); rp = np.abs(ci[:, k] - cb[:, k] - tp).max()
        tm = (ci[:, k] + cb[:, k]).mean(); rm = np.abs(ci[:, k] + cb[:, k] - tm).max()
        if(min(rp, rm) > 1.e-6): raise ValueError('a symmetry image is not an axis-aligned mirror/translation copy of the base elements')
        Q[k], t[k] = (1., tp) if rp <= rm else (-1., tm)
    return Q, t

def extract(_rad, _grp):
    """Triangles with coefficients for B (sigma*n - M) and mu0*H (sigma*n), and merged edges (sum sigma*m)."""
    base = leaves(_rad, _grp); CM = _rad.ObjM(_grp)
    nb, ntot = len(base), len(CM)
    if(nb == 0 or ntot % nb): raise ValueError('number of elements (%d) is not a multiple of the base elements (%d)' % (ntot, nb))
    C = np.array([q[0] for q in CM], float); Mall = np.array([q[1] for q in CM], float)
    #base geometry: triangles (fan of each face, oriented outward) and the element index of each triangle
    tv, te = [], []
    for j, leaf in enumerate(base):
        d = _rad.ObjDrwVTK(leaf, 'Axes->False')['polygons']
        V = np.array(d['vertices'], float).reshape(-1, 3); k = 0; c = C[j]
        for n_ in d['lengths']:
            poly = V[k:k+n_]; k += n_
            nrm = np.cross(poly - poly.mean(0), np.roll(poly, -1, 0) - poly.mean(0)).sum(0)
            if(np.linalg.norm(nrm) < 1.e-14): continue
            if(np.dot(nrm, poly.mean(0) - c) < 0): poly = poly[::-1]
            for i in range(1, n_ - 1): tv.append([poly[0], poly[i], poly[i+1]]); te.append(j)
    TB = np.array(tv); EB = np.array(te)
    T_all, CB_all, CH_all = [], [], []
    for blk in range(ntot // nb):
        Q, t = _fit_block(C[:nb], C[blk*nb:(blk+1)*nb])
        Tk = TB*Q + t
        if(np.prod(Q) < 0): Tk = Tk[:, [0, 2, 1], :] #an odd number of mirrors reverses the orientation
        n = np.cross(Tk[:, 1] - Tk[:, 0], Tk[:, 2] - Tk[:, 0]); n /= np.linalg.norm(n, axis=1)[:, None]
        M = Mall[blk*nb + EB]
        sig = (M*n).sum(1)
        T_all.append(Tk); CH_all.append(sig[:, None]*n); CB_all.append(sig[:, None]*n - M)
    T = np.concatenate(T_all); CH = np.concatenate(CH_all); CB = np.concatenate(CB_all)
    #edges of every triangle with its sigma*m term (m = outward in-plane edge normal), merged over identical edges
    #(the integral of dl/R along an edge does not depend on its direction, so only the end points identify it)
    nn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nn /= np.linalg.norm(nn, axis=1)[:, None]
    sig = (CH*nn).sum(1)
    A = T.reshape(-1, 3); Bv = T[:, [1, 2, 0], :].reshape(-1, 3)
    tvec = (Bv - A)/np.linalg.norm(Bv - A, axis=1)[:, None]
    mterm = np.repeat(sig, 3)[:, None]*np.cross(tvec, np.repeat(nn, 3, axis=0))
    qa = np.round(A*1.e6).astype(np.int64); qb = np.round(Bv*1.e6).astype(np.int64) #1 nm grid
    aFirst = (qa[:, 0] < qb[:, 0]) | ((qa[:, 0] == qb[:, 0]) & ((qa[:, 1] < qb[:, 1]) | ((qa[:, 1] == qb[:, 1]) & (qa[:, 2] <= qb[:, 2]))))
    key = np.where(aFirst[:, None], np.c_[qa, qb], np.c_[qb, qa])
    keys, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    EC = np.zeros((len(keys), 3)); np.add.at(EC, inv, mterm)
    EA = A[idx]; EBp = Bv[idx]
    keep = np.linalg.norm(EC, axis=1) > 1.e-12*max(1., np.abs(Mall).max())
    #tie-break for points in the plane of a face (num ~ 0, inside the triangle): the two coincident triangles of neighbouring
    #elements have opposite normals, so the point is counted inside exactly one of them (+2 pi = outside, -2 pi = inside)
    tie = np.where((nn*np.array([0.5773503, 0.6164414, 0.5355339])).sum(1) > 0, 1., -1.)
    return {'tri':T, 'cb':CB, 'ch':CH, 'tie':tie, 'ea':EA[keep], 'eb':EBp[keep], 'ec':EC[keep],
            'nelem':ntot, 'nbase':nb, 'ntri':len(T), 'nedge':int(keep.sum())}

CUDA_SRC = r'''
extern "C" __global__ void bh(const REAL* P, int nP, const REAL* T, const REAL* CB, const REAL* CH, const REAL* TIE, int nT,
                              const REAL* EA, const REAL* EB, const REAL* EC, int nE, REAL* out)
{
    int ip = blockIdx.x; if(ip >= nP) return;
    REAL rx = P[3*ip], ry = P[3*ip+1], rz = P[3*ip+2];
    REAL a0 = 0, a1 = 0, a2 = 0, h0 = 0, h1 = 0, h2 = 0, e0 = 0, e1 = 0, e2 = 0;
    for(int it = threadIdx.x; it < nT; it += blockDim.x) {
        const REAL* t = T + 9*it;
        REAL ax = t[0]-rx, ay = t[1]-ry, az = t[2]-rz, bx = t[3]-rx, by = t[4]-ry, bz = t[5]-rz, cx = t[6]-rx, cy = t[7]-ry, cz = t[8]-rz;
        REAL la = sqrt(ax*ax+ay*ay+az*az), lb = sqrt(bx*bx+by*by+bz*bz), lc = sqrt(cx*cx+cy*cy+cz*cz);
        REAL num = ax*(by*cz-bz*cy) + ay*(bz*cx-bx*cz) + az*(bx*cy-by*cx);
        REAL den = la*lb*lc + (ax*bx+ay*by+az*bz)*lc + (ax*cx+ay*cy+az*cz)*lb + (bx*cx+by*cy+bz*cz)*la;
        REAL om = (fabs(num) <= ONFACE*la*lb*lc && den < 0) ? (REAL)6.283185307179586*TIE[it] : -2*atan2(num, den);
        a0 += om*CB[3*it]; a1 += om*CB[3*it+1]; a2 += om*CB[3*it+2];
        h0 += om*CH[3*it]; h1 += om*CH[3*it+1]; h2 += om*CH[3*it+2];
    }
    for(int ie = threadIdx.x; ie < nE; ie += blockDim.x) {
        REAL ax = EA[3*ie]-rx, ay = EA[3*ie+1]-ry, az = EA[3*ie+2]-rz, bx = EB[3*ie]-rx, by = EB[3*ie+1]-ry, bz = EB[3*ie+2]-rz;
        REAL tx = bx-ax, ty = by-ay, tz = bz-az, l = sqrt(tx*tx+ty*ty+tz*tz); tx /= l; ty /= l; tz /= l;
        REAL R1 = sqrt(ax*ax+ay*ay+az*az), R2 = sqrt(bx*bx+by*by+bz*bz), s1 = ax*tx+ay*ty+az*tz, s2 = bx*tx+by*ty+bz*tz;
        REAL u = (s1 + s2 > 0) ? (R2 + s2) : (R1 - s1), v = (s1 + s2 > 0) ? (R1 + s1) : (R2 - s2);
        REAL L = (u > 0 && v > 0) ? log(u/v) : 0; //a point exactly on an edge (singular): left out, as for a point on a face
        e0 += L*EC[3*ie]; e1 += L*EC[3*ie+1]; e2 += L*EC[3*ie+2];
    }
    __shared__ REAL s[9][256];
    int k = threadIdx.x;
    s[0][k] = a0; s[1][k] = a1; s[2][k] = a2; s[3][k] = h0; s[4][k] = h1; s[5][k] = h2; s[6][k] = e0; s[7][k] = e1; s[8][k] = e2;
    __syncthreads();
    for(int st = blockDim.x/2; st > 0; st >>= 1) {
        if(k < st) { for(int q = 0; q < 9; q++) s[q][k] += s[q][k+st]; }
        __syncthreads();
    }
    if(k == 0) {
        REAL f = (REAL)(0.07957747154594767);
        out[6*ip] = (s[0][0]+s[6][0])*f; out[6*ip+1] = (s[1][0]+s[7][0])*f; out[6*ip+2] = (s[2][0]+s[8][0])*f;
        out[6*ip+3] = (s[3][0]+s[6][0])*f; out[6*ip+4] = (s[4][0]+s[7][0])*f; out[6*ip+5] = (s[5][0]+s[8][0])*f;
    }
}
'''

def cuda_available():
    """(True, description) if CuPy can compile and run a CUDA kernel, else (False, reason)."""
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            import cupy as cp
        n = cp.cuda.runtime.getDeviceCount()
        if(n < 1): return False, 'no CUDA device'
        k = cp.RawKernel(r'extern "C" __global__ void f(double* a){ a[threadIdx.x] = atan2(1.0, (double)threadIdx.x); }', 'f')
        x = cp.zeros(4); k((1,), (4,), (x,)); cp.cuda.Stream.null.synchronize()
        pr = cp.cuda.runtime.getDeviceProperties(0)
        return True, '%s, %.1f GB (CuPy %s)' % (pr['name'].decode(), pr['totalGlobalMem']/1.e9, cp.__version__)
    except Exception as e:
        return False, str(e).split('\n')[0][:120]

class FastField:
    """B and mu0*H [T] at points [mm] from extract() data. _backend 'cuda' (CuPy RawKernel) or 'numpy' (CPU, slow)."""
    def __init__(self, _d, _backend='cuda', _precision='fp32'):
        self.backend = _backend; self.precision = _precision; self.d = _d
        self.dt = np.float64 if _precision == 'fp64' else np.float32
        self.onface = 1.e-13 if _precision == 'fp64' else 1.e-6 #relative triple product below which a point lies in a face plane
        if(_backend == 'cuda'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                import cupy as xp
            self.kern = xp.RawKernel(CUDA_SRC.replace('ONFACE', '1e-13' if self.dt == np.float64 else '1e-6f').replace('REAL', 'double' if self.dt == np.float64 else 'float'), 'bh')
        else: xp = np
        self.xp = xp
        cv = lambda a: xp.asarray(np.ascontiguousarray(a, dtype=self.dt))
        self.T, self.CB, self.CH, self.TIE = cv(_d['tri']), cv(_d['cb']), cv(_d['ch']), cv(_d['tie'])
        self.EA, self.EB, self.EC = cv(_d['ea']), cv(_d['eb']), cv(_d['ec'])
        if(_backend != 'cuda'):
            tv = self.EB - self.EA; self.ET = tv/xp.sqrt((tv*tv).sum(1))[:, None]
        self.nEval = 0; self.tEval = 0.

    def _np_block(self, R):
        xp = self.xp
        a = self.T[None, :, 0, :] - R[:, None, :]; b = self.T[None, :, 1, :] - R[:, None, :]; c = self.T[None, :, 2, :] - R[:, None, :]
        la = xp.sqrt((a*a).sum(-1)); lb = xp.sqrt((b*b).sum(-1)); lc = xp.sqrt((c*c).sum(-1))
        num = (a*xp.cross(b, c)).sum(-1)
        den = la*lb*lc + (a*b).sum(-1)*lc + (a*c).sum(-1)*lb + (b*c).sum(-1)*la
        on = (xp.abs(num) <= self.onface*la*lb*lc) & (den < 0) #point in the plane of the face, inside the triangle: tie-break
        om = xp.where(on, 2.*np.pi*self.TIE[None, :], -2.*xp.arctan2(num, den))
        a = self.EA[None] - R[:, None]; b = self.EB[None] - R[:, None]
        R1 = xp.sqrt((a*a).sum(-1)); R2 = xp.sqrt((b*b).sum(-1)); s1 = (a*self.ET[None]).sum(-1); s2 = (b*self.ET[None]).sum(-1)
        pos = (s1 + s2) > 0
        u = xp.where(pos, R2 + s2, R1 - s1); v = xp.where(pos, R1 + s1, R2 - s2); ok = (u > 0) & (v > 0)
        L = xp.where(ok, xp.log(xp.where(ok, u, 1)) - xp.log(xp.where(ok, v, 1)), 0) #points exactly on an edge (singular): 0
        e = L @ self.EC
        return np.c_[om @ self.CB + e, om @ self.CH + e]/(4.*np.pi)

    def bh(self, _pts):
        """(N, 6) array: Bx, By, Bz, mu0*Hx, mu0*Hy, mu0*Hz [T] at the points (N, 3) [mm]."""
        t0 = time.time()
        P = np.ascontiguousarray(np.asarray(_pts, float).reshape(-1, 3))
        out = np.empty((len(P), 6))
        if(self.backend == 'cuda'):
            xp = self.xp
            for i in range(0, len(P), 65536):
                Pk = xp.asarray(P[i:i+65536].astype(self.dt)); o = xp.zeros((len(Pk), 6), dtype=self.dt)
                self.kern((len(Pk),), (256,), (Pk, np.int32(len(Pk)), self.T, self.CB, self.CH, self.TIE, np.int32(self.T.shape[0]),
                                                self.EA, self.EB, self.EC, np.int32(self.EA.shape[0]), o))
                out[i:i+len(Pk)] = xp.asnumpy(o)
        else:
            nT = max(self.T.shape[0] + self.EA.shape[0], 1); step = max(1, int(2.e7//(nT*12)))
            for i in range(0, len(P), step): out[i:i+step] = self._np_block(P[i:i+step].astype(self.dt))
        self.nEval += len(P); self.tEval += time.time() - t0
        return out

    def fld(self, _comp, _pts):
        """Like rad.Fld(grp, _comp, _pts) for a list of points: a list of values (one comp) or of lists (several)."""
        cs = [_comp[i:i+2] for i in range(0, len(_comp), 2)]
        if(any(c not in COMP_IDX for c in cs)): raise ValueError('field component %s not supported by the fast evaluator' % _comp)
        F = self.bh(_pts)[:, [COMP_IDX[c] for c in cs]]
        return F[:, 0].tolist() if len(cs) == 1 else F.tolist()

def validate(_rad, _grp, _ff, _lim, _gap, _n=48, _seed=1):
    """Max |B - B_Radia| [T] at _n points in and around the gap (on axis, off axis, inside the material)."""
    rng = np.random.default_rng(_seed)
    ymax = max(abs(_lim[2]), abs(_lim[3]))
    pts = np.c_[rng.uniform(-12, 12, _n), rng.uniform(-ymax - 2*_gap, ymax + 2*_gap, _n), rng.uniform(-0.45*_gap, 0.45*_gap, _n)]
    pin = np.c_[rng.uniform(0.2*_lim[1], 0.8*_lim[1], 8), rng.uniform(-0.8*ymax, 0.8*ymax, 8), rng.uniform(0.55*_gap + 0.5, _lim[5] - 0.5, 8)]
    pts = np.r_[pts, pin] + 1.e-4*np.array([1., 1., 1.]) #off the symmetry planes (Radia treats points on them as outside)
    Br = np.array(_rad.Fld(_grp, 'bxbybzhxhyhz', pts.tolist()), float).reshape(-1, 6)
    Bf = _ff.bh(pts)
    return float(np.abs(Bf - Br).max()), float(np.abs(Br[:, :3]).max())
