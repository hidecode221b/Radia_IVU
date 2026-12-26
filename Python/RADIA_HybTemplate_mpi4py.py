
#############################################################################
# RADIA Python Example: Parallel (MPI based) Gap / Dimension Scan of a
# Hybrid Planar Undulator (permanent magnets + soft iron poles)
# Field profiles, roll-off, field integrals (vertical and horizontal), multipoles, electron trajectory,
# magnetic force and kickmaps
# Template version 1.0 (2026-11-25). Part of radia-id-template; workflow and commands: README.md.
# Origin: the field codes used for the SPS-II in-vacuum insertion devices (RADIA_HybParallel23t v0.24t and RADIA_PPMParallel32r
#   v0.20r). The scan and analysis code below the device definition is shared, line for line, by RADIA_HybTemplate_mpi4py.py
#   and RADIA_PPMTemplate_mpi4py.py; the command-line options and the output files are the same as in the SPS-II codes, so the
#   tools (tools/, correction/, flux/) read the outputs of either.
# Template defaults: hybrid, period 20 mm, 49 periods + end termination (about 1.0 m); pole W46 x H23 x L3 mm (CoFe,
#   B(H) table from a NEOMAX datasheet), NdFeB magnets W56 x H31 x L6.9 mm (per/2 - poleThick - 2 x 0.05 mm modelling air gaps),
#   Br 1.24 T, chi_par/chi_perp 0.05/0.15. Change any of them with --set NAME=VALUE (list: -h).
# Force compensation (--comp on): arrays beside the main arrays, ppm type (Halbach rows with compM magnets per period) or hybrid
#   type (iron poles + magnets) (--comp-type), repelling (default) or attracting (--comp-mode). With repelling compensation the
#   upper jaws of the main and of the compensation arrays are built explicitly (duplicate of the lower jaw mirrored with TrfPlSym,
#   x TrfInv for the main arrays) instead of the Radia z symmetries: the symmetric model forces the magnetizable material of the
#   upper jaw to answer the compensation field with the wrong parity and puts a false vertical field on the beam axis. Cost: about
#   4x memory and more time; use short models. ppm-type compensation rows end with shortened end blocks (compEnd 1) so that each
#   row has no net vertical moment (no skew quadrupole). --comp-opt force [--comp-opt-only] optimizes the compensation for the
#   smallest net force over a gap range; a trial geometry that Radia cannot build or relax gets a penalty.
#
# Usage:
#   mpiexec -n 4 python RADIA_HybTemplate_mpi4py.py [--nper 49] [--gap-min 5] [--gap-max 20] [--gap-step 1]
#                [--gaps 5 7.5 10 ...] [--scan NAME --values V1 V2 ...] [--set NAME=VALUE ...]
#                [--force] [--kick] [--kick-gaps G1 G2 ...] [--kick-range RX RZ] [--kick-np NX NZ] [--energy 3.0]
#                [--taper-pct P | --taper DG] [--full-y]
#                [--no-dyn] [--dyn-x X] [--dyn-nx N] [--dyn-z Z] [--dyn-nz N] [--dyn-range Y] [--dyn-ppp N]
#                [--term on] [--term-opt none|ref|case] [--term-gap G] [--term-nper N] [--term-maxeval N] [--term-w-half W]
#                [--no-traj] [--traj-init X0 XP0 Z0 ZP0] [--traj-ppp N] [--traj-range Y]
#                [--xsec] [--xsec-planes xz yz yzend xy] [--xsec-comp b bx by bz] [--xsec-gaps G1 G2 ...] [--xsec-y Y0]
#                [--xsec-x X0] [--xsec-z Z0] [--xsec-yrange Y1 Y2] [--xsec-step H | --xsec-n N] [--xsec-margin D] [--xsec-full]
#                [--xsec-no-lines] [--xsec-no-arrows]
#                [--xsec-arrange planes-rows|comps-rows] [--xsec-panel-size S] [--xsec-hgap G] [--xsec-vgap G] [--xsec-margins L R B T]
#                [--xsec-cmap NAME] [--xsec-cmap-comp NAME] [--xsec-crange auto|shared|V] [--xsec-cscale lin|log] [--xsec-clevels N]
#                [--xsec-line-density D] [--xsec-line-width W] [--xsec-line-color C] [--xsec-line-strength none|width|color|both]
#                [--xsec-b-arrows] [--xsec-b-step S] [--xsec-b-scale F] [--xsec-b-width PT] [--xsec-m-step S] [--xsec-m-scale F]
#                [--xsec-m-width PT] [--xsec-m-color C] [--xsec-overlay first|all] [--xsec-replot PREFIX] (see -h for all --xsec-* options)
#                [--xsec-line-style stream|flux] [--xsec-flux-levels N] [--xsec-shading nearest|gouraud] [--xsec-cbar-label TEXT]
#                [--xsec-overlay-on b bx by bz] [--xsec-line-color-comp C] [--xsec-b-color-comp C] [--xsec-m-color-comp C] ...
#                [--field3d] [--f3d-gaps G1 ...] [--f3d-region centre|end|all] [--f3d-yper N] [--f3d-yrange Y1 Y2]
#                [--f3d-box HX HZ] [--f3d-margin D] [--f3d-step H | --f3d-n N] [--f3d-full] [--f3d-format vtk vti npz] [--f3d-no-snapshot]
#                [--f3d-arrow-step N] [--f3d-arrow-scale S] [--f3d-geo-opacity A] [--f3d-no-paraview]
#                [--relax-from NS] [--relax-from-end NE] [--field-backend radia|auto|cuda|numpy] [--field-precision fp32|fp64]
#                [--no-int] [--no-mp] [--mp-r0 R0] [--mp-n N] [--mp-xfit X] [--mp-order K] [--par gaps|radia] [--out PREFIX] [--no-plot] [--no-result-plots] [--no-display] [--no-geom]
#   python RADIA_HybTemplate_mpi4py.py -h       (list of options and of scannable parameters)
#
# Gap taper, linear along the beam (L = nper*per), given either
#   in % of the gap   (--taper-pct P, scannable as --scan taperPct): gap(y) = gap*(1 + P/100*y/L), or
#   in mm             (--taper DG,    scannable as --scan taperMM):  gap(y) = gap + DG*y/L
#                     (DG = total gap change from entrance to exit; DG = P/100*gap),
# i.e. gap - DG/2 at the entrance (y = -L/2), the nominal gap at the centre and gap + DG/2 at the exit;
# both arrays open symmetrically (each magnet/pole is shifted vertically according to its own centre y: stepwise taper).
# A taper breaks the entrance/exit (y -> -y) symmetry, so the whole length is built (only the x and z mirror
# symmetries are used): relaxation then needs ~4x the memory and time of the untapered structure. With P = 0 the
# y-symmetric half structure is used (--full-y forces the full build, e.g. as a check). The taper analysis gives the
# local peak field and K along the device (fit of the field peaks in each half period) and the total dK/K.
#
#   End termination (--term on, or --term-opt ref|case): the last magnet at each end is shortened to termM1 x its length
#   (inner face kept), the end pole gets termP1 x the half-pole thickness and is retracted vertically by termDz [mm].
#   The termination parameters can be given (--set NAME=VALUE, --scan NAME) or optimized (--term-opt): a bounded
#   Nelder-Mead search minimizes  I1z^2 + (I2c/L)^2 + w_half*(I2half/L)^2  (I1z: first integral, I2c = -int y*Bz dy,
#   I2half = int_{-inf}^{0} I1z(y) dy = Brho x trajectory offset at the centre, L = nper*per), each evaluation being a full
#   Radia build + relaxation; the search uses --term-nper periods (default <= 4, same period parity) since the end fields
#   do not depend on the length. ref: optimized once at --term-gap (default: smallest gap), used for all cases (a fixed
#   mechanical termination); case: optimized for every case (cases run in parallel).
#
#   Pole chamfers (version i): chPole - pole tip in the YZ plane (height chPole, cut chPole along y; as before);
#   chPoleXZ - 45 deg cut of the outer x corners on the gap side (pole body and tip, one continuous bevel through the
#   pole surface); chPoleXZb - 45 deg cut of the outer x corners at the back of the pole. Both default to 0 (= version h);
#   set with --set chPoleXZ=1 chPoleXZb=2 or scan with --scan chPoleXZ --values 0 0.5 1 2.
#
# Every case (gap x optional dimension value) is built, relaxed, and analysed:
#   - longitudinal profile Bz(y) at x = z = 0 and transverse profile Bz(x) at y = z = 0 (field peak)
#   - peak field B0 and deflection parameter K = 0.0934*B0[T]*per[mm]
#   - effective field and K from the harmonics B_n of the on-axis field over the central periods (--keff-nper):
#       B_eff = sqrt(sum_n (B_n/n)^2) (n <= --keff-nh), K_eff = 0.0934*B_eff*per; also K1 from the fundamental only,
#       and the same for the horizontal field Bx (K_eff_x, 0 for a planar undulator)
#   - transverse roll-off dB/B0 [%] of the peak field, good-field half-widths for |dB/B0| <= 0.1 % and 1 %
#   - field integrals on axis, vertical (z) AND horizontal (x) components (default on; --no-int to skip):
#       I1z, I1x   = integral(Bz dy), integral(Bx dy) over an infinite line (rad.FldInt) [T.mm]
#       I1zN, I1xN = the same, numerically on the line |y| <= Yfar (>= 1000 mm; check of FldInt; the end field decays
#                    as 1/y^3, so a line ending just after the undulator misses several % of I1)
#       I2z, I2x   = -integral(y*B dy): centre-referenced second integrals [T.mm^2]
#                    (I2z is exactly 0 for a field symmetric about y = 0, as built here; non-zero with asymmetry/errors)
#       I2zE, I2xE = integral(integral(B dy') dy) from y = -Yfar to the exit y = Y (just beyond the fringe field),
#                    i.e. the trajectory offset at the exit times (Brho); ~ Y*I1 + I2 while I1 != 0
#                    (an end termination that cancels I1 is not included in this model)
#     and the first integrals I1z(x), I1x(x) across the beam
#   - multipoles, dipole to octupole (default on; --no-mp to skip), normal (b) and skew (a) components:
#       circle   - integrated field (I1z + i*I1x) on a circle of radius r0 in the x-z plane (r0 <= 0.45*gap),
#                  Fourier analysed (Bz + i*Bx = sum (B_n + i*A_n)*((x + i*z)/r0)^(n-1)); the main method
#       midplane - polynomial fit of I1z(x) (normal) and I1x(x) (skew) on z = 0, |x| <= xfit (default xfit = r0;
#                  independent check; fitting beyond gap/2 is outside the convergence radius of the series)
#       peak     - local (not integrated) normal multipoles of the peak field Bz(x) at y = 0
#     integrated units: dipole T.m, quadrupole T, sextupole T/m, octupole T/m^2 (peak field: T, T/m, T/m^2, T/m^3);
#     for this left-right (x -> -x) symmetric structure the normal quadrupole and octupole vanish by symmetry, and all
#     skew terms vanish by the up-down symmetry: they become non-zero only with errors or asymmetric designs
#   - electron trajectory (default on; --no-traj to skip) for the energy --energy [GeV] (default 3.0):
#       x(y), x'(y), z(y), z'(y) through the whole field (rad.FldPtcTrj, 4th order Runge-Kutta) from y = -Y to Y,
#       starting at --traj-init x0 [mm] x0' [mrad] z0 [mm] z0' [mrad] (default on axis); oscillation amplitudes
#       compared with K_eff*per/(2*pi*gamma) and K_eff/gamma, exit angle and offset (set by I1 and I2 / (B rho));
#       --traj-range Y sets the tracked range (default: just beyond the fringe field; the slowly decaying end field
#       keeps bending the beam beyond it, so the angle far downstream, -I1z(inf)/(B rho), is printed as well)
#   - dynamic field integrals (default on; --no-dyn to skip) for the energy --energy [GeV]: electrons are tracked
#     (rad.FldPtcTrj) from a grid of horizontal offsets x0 (|x0| <= --dyn-x, z0 = 0) and vertical offsets z0
#     (|z0| <= --dyn-z, x0 = 0) with zero initial angles; the exit angles give the integrals the beam really sees:
#       I_dyn,z(x0) = -Brho*x'_exit + tail,   I_dyn,x(z0) = +Brho*z'_exit + tail   [T.mm]
#     (tail = straight-line integral beyond the tracked range |y| <= Y, where the dynamic part is negligible).
#     They are compared with the straight-line integrals I1z(x0), I1x(z0) and with Elleaume's 2nd-order estimate
#       I_dyn,z ~ I1z + (1/(2 Brho)) dPhi/dx,  I_dyn,x ~ I1x - (1/(2 Brho)) dPhi/dz,  Phi = int (int B dy')^2 dy,
#     (Phi from the oscillating part of the running integrals, a one-period moving average removed), and fitted to
#     dynamic multipoles and dynamic gradients G_x = dI_dyn,z/dx, G_z = dI_dyn,x/dz (focal lengths Brho/G).
#     In an unterminated structure (I1 != 0) the tracked dynamic part also contains a trajectory walk-off term
#     (tracked - estimate): the drift caused by I1 samples the transverse field gradient; it vanishes when I1 = 0.
#   - magnetic force between the upper and lower arrays (--force): rad.FldEnrFrc on one jaw from the other
#   - cross-sectional field maps (--xsec, version h): B on plane grids of the relaxed structure, from rad.Fld:
#       xz    - transverse cross-section at y = --xsec-y (default 0: centre, the field peak)
#       yz    - longitudinal section at x = --xsec-x around the centre (|y| <= --xsec-yper periods, or --xsec-yrange)
#       yzend - longitudinal section at x = --xsec-x around the downstream end (end field and termination)
#       xy    - horizontal section at z = --xsec-z (default 0: mid-plane), same y range as yz
#     components --xsec-comp: |B|, Bx, By, Bz (default |B| and Bz); the magnetization mu0*M = B - mu0*H marks the
#     material (outline where |mu0*M| > 0.02 T) and is drawn as arrows, with the in-plane field lines, on the first column.
#     Grids are cell-centred (no point on a symmetry plane, where Radia treats points as outside the material);
#     x and z are evaluated on the positive half only and mirrored with the field parities of the structure
#     (Bx odd in x; Bx, By odd in z; --xsec-full evaluates everything). Grid step --xsec-step [mm] (default: the
#     larger transverse extent / --xsec-n * 2). Maps for all cases, or for --xsec-gaps only.
#   - 3D field distribution (--field3d, version j): B and mu0*M = B - mu0*H of the relaxed structure on a uniform,
#     cell-centred 3D grid (x and z evaluated on the positive half and mirrored; --f3d-full evaluates all), written as
#       PREFIX_field3d_<case>.vtk  legacy VTK STRUCTURED_POINTS, binary (ParaView, VisIt, pyvista; macOS/Windows/Linux)
#       PREFIX_field3d_<case>.vti  VTK XML ImageData (ParaView native)
#       PREFIX_field3d_<case>.npz  NumPy arrays x, y, z [mm], B, mu0M [T] (Python post-processing)
#       PREFIX_field3d_<case>_geometry.vtk  geometry (all symmetry copies) to overlay
#       PREFIX_field3d_<case>.png  pyvista snapshot: arrows of B (direction; length and colour ~ |B|) on every
#                                  --f3d-arrow-step grid point, transparent geometry (--f3d-arrow-scale sets the size)
#       PREFIX_field3d_<case>_paraview.py  ParaView script (pvpython or Python Shell) rebuilding the same view from the .vtk files
#     point arrays: B (vector), mu0M (vector), Bmod, Bx, By, Bz, material (|mu0*M| > 0.02 T); coordinates in mm.
#     Region --f3d-region centre (|y| <= --f3d-yper periods), end (downstream end) or all (whole device + fringe),
#     or --f3d-yrange; transverse box: the structure + --f3d-margin, or --f3d-box HX HZ (e.g. 10 2: beam region only).
#     Default: the smallest gap only (--f3d-gaps to choose); an interactive pyvista window opens unless --no-display.
#   - force compensation arrays (--comp on, version l): on each girder two extra arrays beside the main arrays
#     (x = +-(main half-width + compXClear + compWidth/2)), ppm (Halbach, compM per period) or hybrid type (--comp-type),
#     whose upper and lower parts repel (--comp-mode repel: upper = anti-mirror of the lower, like poles facing; Bz = 0 on
#     the mid-plane) and compensate the attraction of the main arrays. Gap = main gap + compGapOfs, period compPer, length
#     <= main array length; all comp* parameters can be set (--set) or scanned (--scan). The force on the lower girder is
#     split into main-main, compensation-compensation and cross terms (the force is switched on automatically).
#     --comp-opt force: Nelder-Mead over --comp-vars (e.g. compBr compGapOfs compHeight compWidth compPer compPoleFrac)
#     minimizing sum_g (F_main + F_comp)^2 / sum_g F_main^2 over --comp-opt-gaps (default: the scan gaps), using the main
#     force of the main arrays alone and fast compensation-only models; the scan then checks the combined model.
#     Version m: the compensation magnets and poles have the chamfers of the main arrays (chMagXZ at both x edges, chMagYZ
#     with chMagYZrat at the y ends, pole tip chPole, pole bevels chPoleXZ/chPoleXZb), or their own compCh* values (-1 = main).
#     Version n: with a gap taper (--taper-pct / --taper) or --full-y the compensation arrays are built over the full length
#     and every block sits at its local gap gap(y) + compGapOfs (--comp-taper follow, default; none: nominal gap as in l, m).
#     The pitch moment Tx of the girder (main, compensation, cross, net) is reported, and the optimization adds
#     --comp-w-moment * sum (Tx_main + Tx_comp)^2 / sum (F_main*L/4)^2 (main forces then on the full length).
#   - kickmaps (--kick): horizontal and vertical 2nd-order kicks plus the focusing potential (integrated B^2)
#     over the transverse grid, from rad.FldFocKickPer (periodic part of the field, nper periods)
#
# Dimension scans (--scan NAME --values ...) are crossed with the gap list; NAME is one of the parameters
# printed by -h (e.g. poleThick, poleHeight, poleWidth, magHeight, magWidth, magBr, npx). --set NAME=VALUE changes a parameter for all cases.
#
# Long devices (version o):
#   --relax-from NS   relax a short model of NS periods (same gap, parameters and end termination) and copy its relaxed
#                     magnetization (rad.ObjSetM) into the full model, which is not relaxed itself: elements within
#                     --relax-from-end NE periods (default 3) of an end take the M of the element at the same distance from
#                     the end of the short model, all others the M of the short model's central period (y mod per).
#                     Memory and time of the relaxation no longer grow with the full length (interaction matrix ~ N^2).
#                     Not with a gap taper, --full-y or --comp on. Check NS on a medium length first (see the doc).
#   --field-backend   radia (default) | cuda (NVIDIA GPU through CuPy) | numpy (CPU, slow; for checks) | auto (cuda if usable)
#                     Field maps of the relaxed structure are computed outside Radia (radia_fastfield.py: surface charges of
#                     the uniformly magnetized elements, symmetry images included): the longitudinal and transverse profiles
#                     (roll-off, good-field widths), the harmonics (B_eff, K_eff), the numeric integrals I1N/I2 (always fp64),
#                     --xsec and --field3d. Field integrals (rad.FldInt), trajectories, dynamic integrals, multipole circle,
#                     force and kickmaps stay with Radia. Every case is checked against rad.Fld at 56 points first; if the
#                     deviation is too large (fp64 > 1e-7 T, fp32 > 5e-5 T) or no GPU is usable, Radia is used.
#   --field-precision fp32 (default for maps: ~2e-6 T, about 25x a 24-core CPU on an RTX 5070) | fp64 (~1e-10 T)
#
# Parallelization (--par; version k):
#   auto  (default) - 'gaps' when there are at least as many cases as processes, else 'split'
#   split           - processes in groups (--ranks-per-case, default processes/cases); every process of a group
#                     builds and relaxes the same case (Radia is serial) and the point-wise work is shared:
#                     field integrals vs x, multipole circle, profiles, dynamic-integral trajectories, --xsec and
#                     --field3d grids. Relaxation, trajectory, force, kickmap and termination search are not shared.
#                     Memory: every process holds a full model (hybrid 15 periods ~1.9 GB each).
#   gaps            - one case per process (as before); idle processes when there are fewer cases than processes
#   radia           - replaced by split: Radia's own MPI ran on rank 0 only (much slower than serial) and returned
#                     field values on rank 0 only (the analyses failed on the other ranks, also in version j)
#
# Output files (PREFIX defaults to HybT[_<scan name>]):
#   PREFIX_summary.csv    - one row per case: B0, K, roll-off, integrals (z and x), multipoles, forces, time
#   PREFIX_multipoles.csv - one row per case, method and order: normal and skew components
#   PREFIX_long.csv, PREFIX_tran.csv, PREFIX_rolloff.csv, PREFIX_I1x.csv (I1z(x)), PREFIX_I1xBx.csv (I1x(x))
#   PREFIX_scan.png       - field profiles and B0/K vs gap;  PREFIX_analysis.png - roll-off, integrals, force
#   PREFIX_multipole.png  - dipole, quadrupole, sextupole, octupole vs gap
#   PREFIX_traj.csv, PREFIX_traj.png - electron trajectories x, x', z, z' vs y for all cases
#   PREFIX_taper.csv, PREFIX_taper.png - local peak field and K along y (when a taper is set)
#   PREFIX_dynint.csv, PREFIX_dynint.png - dynamic vs static field integrals vs x0 and z0
#   PREFIX_kick_<case>.txt (Radia kickmap format), PREFIX_kick_<case>_{kx,kz,pot}.csv, PREFIX_kick_<case>.png
#   PREFIX_xsec_<case>.png, PREFIX_xsec_<case>_<plane>.csv - cross-sectional field maps (--xsec)
#   PREFIX_field3d_<case>.vtk / .vti / .npz / _geometry.vtk / .png - 3D field distribution (--field3d)
#   PREFIX_geometry.vtk / .png - geometry of the first case
#
# Coordinates: x - horizontal (transverse), y - longitudinal (beam axis), z - vertical; lengths in mm, fields in T,
# first integrals in T.mm, second integrals in T.mm^2, forces in N, kicks in T^2.m^2 (or microrad with --kick-units).
# A half pole sits at the undulator centre (y = 0), where the on-axis field peaks.
#
# Memory: with the default pole subdivision (6 x 6 x 12) and 15 periods, one case needs about 1.9 GB and
# 150 s per process (Intel MacBook Pro, 8 GB RAM); with a gap taper (full-length build) about 4x more. With --par gaps every process holds its own interaction
# matrix, so use at most (RAM / 2 GB) processes, e.g. -n 3 on an 8 GB Mac; --par radia keeps the matrix on rank 0 only.
# The transverse roll-off and multipoles at small gaps need a finer pole mesh along x: --set npx=12 (with fewer periods).
#############################################################################

from __future__ import absolute_import, division, print_function #Py 2.*/3.* compatibility
import argparse
import contextlib
import ctypes
import os
import sys
import time
from math import sqrt, sin, cos, exp, pi, log
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1') #one thread per MPI process (set before numpy is imported)

#Radia module: installed (pip install radia), on PYTHONPATH, or found through RADIA_PATH or the current folder (radia-id-template)
for _rp in (os.environ.get('RADIA_PATH'), os.getcwd()):
    if(_rp and os.path.isdir(_rp) and _rp not in sys.path): sys.path.append(_rp)
import radia as rad

#*********************************Geometry
def PoleBlock(_ctr, _size, _m, _np, _grp, _mp, _cp, _ch_p=0., _ch_xz=0., _ch_xzb=0.):
    """Pole body of the lower quarter (x > 0, outer face at x = _ctr[0] + _size[0]/2). Without XZ chamfers: rad.ObjFullMag
    (as in version h). With them, the block is subdivided first and the subdivided block is then cut at 45 deg in the XZ
    plane (same mesh lines as without chamfer; the half-pole + mirror and full-length builds then agree):
      _ch_xz  - gap side: plane through x = xo - _ch_xz on the pole surface z = top + _ch_p (the pole tip face), so that the
                body and the tip (PoleTipCut) form one continuous bevel; the body is cut only if _ch_xz > _ch_p
      _ch_xzb - back side: plane through x = xo - _ch_xzb on the back face of the pole."""
    if(_ch_xz <= 0. and _ch_xzb <= 0.): return rad.ObjFullMag(_ctr, _size, _m, _np, _grp, _mp, _cp)
    xo = _ctr[0] + _size[0]/2; zTop = _ctr[2] + _size[2]/2; zBot = _ctr[2] - _size[2]/2
    o = rad.ObjRecMag(_ctr, _size, _m); rad.ObjDivMag(o, _np)
    if(_ch_xz > 0.): o = rad.ObjCutMag(o, [xo - _ch_xz, 0, zTop + _ch_p], [1,0,1])[0] #(Radia returns the object unchanged if the plane misses it)
    if(_ch_xzb > 0.): o = rad.ObjCutMag(o, [xo - _ch_xzb, 0, zBot], [1,0,-1])[0]
    rad.MatApl(o, _mp); rad.ObjDrwAtr(o, _cp); rad.ObjAddToCnt(_grp, [o])
    return o

def PoleTipCut(_tip, _ch_xz):
    """Gap-side XZ chamfer of a (subdivided) pole tip (same 45 deg plane as PoleBlock: through x = xo - _ch_xz on the tip face)."""
    if(_ch_xz <= 0.): return _tip
    lim = rad.ObjGeoLim(_tip) #xmin, xmax, ymin, ymax, zmin, zmax; tip face z = zmax (lower array), outer face x = xmax
    return rad.ObjCutMag(_tip, [lim[1] - _ch_xz, 0, lim[5]], [1,0,1])[0]

#Version s: explicit upper jaw (repelling force compensation). _ZEXP['on'] is set by BuildUndulator; 'parts' maps a container
#built by z_mirror to its [lower, upper] jaws (free_copies unfolds them separately).
_ZEXP = {'on':False, 'parts':{}}

def z_mirror(_grp, _para=True, _explicit=None):
    """Top-bottom mirror of a lower jaw. Symmetric model: TrfZerPara (_para, main arrays) or TrfZerPerp (repelling compensation).
    Explicit model (version s): upper jaw = duplicate mirrored by TrfPlSym (x TrfInv for TrfZerPara), relaxed independently;
    returns the container [lower, upper]."""
    ex = _ZEXP['on'] if _explicit is None else _explicit
    if(not ex):
        (rad.TrfZerPara if _para else rad.TrfZerPerp)(_grp, [0,0,0], [0,0,1]); return _grp
    up = rad.ObjDpl(_grp)
    tr = rad.TrfPlSym([0,0,0], [0,0,1])
    rad.TrfOrnt(up, rad.TrfCmbL(tr, rad.TrfInv()) if _para else tr)
    c = rad.ObjCnt([_grp, up]); _ZEXP['parts'][c] = [_grp, up]
    return c

def HybridUndCenPart(_gap, _gap_ofst, _nper, _air, _lp, _ch_p, _np, _np_tip, _mp, _cp, _lm, _ch_m_xz, _ch_m_yz, _ch_m_yz_r, _nm, _mm, _cm, _use_ex_sym=False, _term=None, _ch_p_xz=0., _ch_p_xzb=0.):
    """Hybrid undulator, quarter x > 0, y > 0, z < 0 built (symmetries complete it). _term = None (no end termination)
    or {'P1': end pole thickness factor (relative to the half pole lp/2), 'M1': last magnet length factor (inner face kept),
    'dz': vertical retraction of the end pole [mm] (pole surface at gap/2 + dz)}."""

    zer = [0,0,0]
    grp = rad.ObjCnt([])

    y = _lp[1]/4
    initM = [0,-1,0]

    pole = PoleBlock([_lp[0]/4,y,-_lp[2]/2-_gap/2-_ch_p], [_lp[0]/2,_lp[1]/2,_lp[2]], zer, [_np[0],int(_np[1]/2+0.5),_np[2]], grp, _mp, _cp, _ch_p, _ch_p_xz, _ch_p_xzb)

    if(_ch_p > 0.): #Pole Tip
        poleTip = rad.ObjThckPgn(_lp[0]/4, _lp[0]/2,
                                 [[y-_lp[1]/4,-_gap/2-_ch_p],
                                  [y-_lp[1]/4,-_gap/2],
                                  [y+_lp[1]/4-_ch_p,-_gap/2],
                                  [y+_lp[1]/4,-_gap/2-_ch_p]], zer)
        rad.ObjDivMag(poleTip, [_np_tip[0],int(_np_tip[1]/2+0.5),_np_tip[2]]); poleTip = PoleTipCut(poleTip, _ch_p_xz); rad.MatApl(poleTip, _mp); rad.ObjDrwAtr(poleTip, _cp); rad.ObjAddToCnt(grp, [poleTip])

    y += _lp[1]/4+_air+_lm[1]/2

    for i in range(_nper):
        ym = y; hm = _lm[1]/2
        if((_term is not None) and (i == _nper - 1)): #termination: last magnet shortened, inner face kept
            hm = 0.5*_lm[1]*_term['M1']; ym = y - _lm[1]/2 + hm
        cy_ = min(_ch_m_yz_r*_ch_m_yz, 0.45*hm)
        magnet = rad.ObjThckPgn(_lm[0]/4, _lm[0]/2,
                                [[ym+hm-cy_,-_gap/2-_gap_ofst],
                                 [ym+hm,-_gap/2-_gap_ofst-_ch_m_yz],
                                 [ym+hm,-_gap/2-_gap_ofst-_lm[2]+_ch_m_yz],
                                 [ym+hm-cy_,-_gap/2-_gap_ofst-_lm[2]],
                                 [ym-hm+cy_,-_gap/2-_gap_ofst-_lm[2]],
                                 [ym-hm,-_gap/2-_gap_ofst-_lm[2]+_ch_m_yz],
                                 [ym-hm,-_gap/2-_gap_ofst-_ch_m_yz],
                                 [ym-hm+cy_,-_gap/2-_gap_ofst]], initM)
        #Cuting Magnet Corners
        magnet = rad.ObjCutMag(magnet, [_lm[0]/2-_ch_m_xz,0,-_gap/2-_gap_ofst], [1,0,1])[0]
        magnet = rad.ObjCutMag(magnet, [_lm[0]/2-_ch_m_xz,0,-_gap/2-_gap_ofst-_lm[2]], [1,0,-1])[0]

        rad.ObjDivMag(magnet, _nm); rad.MatApl(magnet, _mm); rad.ObjDrwAtr(magnet, _cm); rad.ObjAddToCnt(grp, [magnet])

        initM[1] *= -1
        y += _lm[1]/2+_lp[1]/2+_air

        if(i < _nper-1):
            pole = PoleBlock([_lp[0]/4,y,-_lp[2]/2-_gap/2-_ch_p], [_lp[0]/2,_lp[1],_lp[2]], zer, _np, grp, _mp, _cp, _ch_p, _ch_p_xz, _ch_p_xzb)

            if(_ch_p > 0.): #Pole Tip
                poleTip = rad.ObjThckPgn(_lp[0]/4, _lp[0]/2,
                                         [[y-_lp[1]/2,-_gap/2-_ch_p],
                                          [y-_lp[1]/2+_ch_p,-_gap/2],
                                          [y+_lp[1]/2-_ch_p,-_gap/2],
                                          [y+_lp[1]/2,-_gap/2-_ch_p]], zer)
                rad.ObjDivMag(poleTip, _np_tip); poleTip = PoleTipCut(poleTip, _ch_p_xz); rad.MatApl(poleTip, _mp); rad.ObjDrwAtr(poleTip, _cp); rad.ObjAddToCnt(grp, [poleTip])

            y += _lm[1]/2+_lp[1]/2+_air

    y -= _lp[1]/4
    tP = _lp[1]/2; gE = _gap
    if(_term is not None): #termination: end pole thickness and vertical retraction (inner face right after the last magnet + air)
        tP = 0.5*_lp[1]*_term['P1']; gE = _gap + 2.*_term['dz']
        y = (ym + hm) + _air + tP/2
    pole = PoleBlock([_lp[0]/4,y,-_lp[2]/2-gE/2-_ch_p], [_lp[0]/2,tP,_lp[2]], zer, [_np[0],int(_np[1]/2+0.5),_np[2]], grp, _mp, _cp, _ch_p, _ch_p_xz, _ch_p_xzb)
    if(_ch_p > 0.): #Pole Tip
        poleTip = rad.ObjThckPgn(_lp[0]/4, _lp[0]/2,
                                 [[y-tP/2,-gE/2-_ch_p],
                                  [y-tP/2+min(_ch_p, 0.45*tP),-gE/2],
                                  [y+tP/2,-gE/2],
                                  [y+tP/2,-gE/2-_ch_p]], zer)
        rad.ObjDivMag(poleTip, [_np_tip[0],int(_np_tip[1]/2+0.5),_np_tip[2]]); poleTip = PoleTipCut(poleTip, _ch_p_xz); rad.MatApl(poleTip, _mp); rad.ObjDrwAtr(poleTip, _cp); rad.ObjAddToCnt(grp, [poleTip])

    #Symmetries
    if(_use_ex_sym): #Some "non-physical" mirroring (applicable for calculation of central field only)
        y += _lp[1]/4
        rad.TrfZerPerp(grp, [0,y,0], [0,1,0]) #Mirror left-right
        rad.TrfZerPerp(grp, [0,2*y,0], [0,1,0])

    #"Physical" symmetries (applicable also for calculation of total structure with terminations)
    rad.TrfZerPerp(grp, zer, [0,1,0]) #Mirror left-right
    #Mirror front-back
    rad.TrfZerPerp(grp, zer, [1,0,0])
    #Mirror top-bottom (version s: explicit upper jaw with repelling force compensation)
    return z_mirror(grp, True)

def HybridUndFull(_gapfun, _gap_ofst, _nper, _air, _lp, _ch_p, _np, _np_tip, _mp, _cp, _lm, _ch_m_xz, _ch_m_yz, _ch_m_yz_r, _nm, _mm, _cm, _term=None, _ch_p_xz=0., _ch_p_xzb=0.):
    """Hybrid undulator built over its whole length (same layout as HybridUndCenPart mirrored in y: full central pole,
    nper magnets and nper-1 poles on each side, half poles at the ends), for a gap that varies along y: _gapfun(y) gives
    the gap at the centre y of each pole/magnet (gap taper). Only the x and z mirror symmetries are used."""
    zer = [0,0,0]
    grp = rad.ObjCnt([])

    def pole(_yc, _ty, _npole, _nptip, _chLo, _chHi, _dz=0.):
        g = _gapfun(_yc) + 2.*_dz
        PoleBlock([_lp[0]/4, _yc, -_lp[2]/2 - g/2 - _ch_p], [_lp[0]/2, _ty, _lp[2]], zer, _npole, grp, _mp, _cp, _ch_p, _ch_p_xz, _ch_p_xzb)
        if(_ch_p > 0.): #Pole Tip
            tip = rad.ObjThckPgn(_lp[0]/4, _lp[0]/2,
                                 [[_yc - _ty/2, -g/2 - _ch_p],
                                  [_yc - _ty/2 + (min(_ch_p, 0.45*_ty) if _chLo else 0.), -g/2],
                                  [_yc + _ty/2 - (min(_ch_p, 0.45*_ty) if _chHi else 0.), -g/2],
                                  [_yc + _ty/2, -g/2 - _ch_p]], zer)
            rad.ObjDivMag(tip, _nptip); tip = PoleTipCut(tip, _ch_p_xz); rad.MatApl(tip, _mp); rad.ObjDrwAtr(tip, _cp); rad.ObjAddToCnt(grp, [tip])

    def magnet(_yc, _my, _h=None):
        h = _lm[1]/2 if _h is None else _h
        z0 = -_gapfun(_yc)/2 - _gap_ofst; c = min(_ch_m_yz_r*_ch_m_yz, 0.45*h)
        mag = rad.ObjThckPgn(_lm[0]/4, _lm[0]/2,
                             [[_yc + h - c, z0], [_yc + h, z0 - _ch_m_yz], [_yc + h, z0 - _lm[2] + _ch_m_yz], [_yc + h - c, z0 - _lm[2]],
                              [_yc - h + c, z0 - _lm[2]], [_yc - h, z0 - _lm[2] + _ch_m_yz], [_yc - h, z0 - _ch_m_yz], [_yc - h + c, z0]], [0, _my, 0])
        mag = rad.ObjCutMag(mag, [_lm[0]/2 - _ch_m_xz, 0, z0], [1,0,1])[0] #Cutting Magnet Corners
        mag = rad.ObjCutMag(mag, [_lm[0]/2 - _ch_m_xz, 0, z0 - _lm[2]], [1,0,-1])[0]
        rad.ObjDivMag(mag, _nm); rad.MatApl(mag, _mm); rad.ObjDrwAtr(mag, _cm); rad.ObjAddToCnt(grp, [mag])

    halfNp = [_np[0], int(_np[1]/2 + 0.5), _np[2]]; halfNpt = [_np_tip[0], int(_np_tip[1]/2 + 0.5), _np_tip[2]]
    pole(0., _lp[1], _np, _np_tip, True, True) #central (full) pole
    y = _lp[1]/2 + _air + _lm[1]/2
    my = -1. #magnetization of the first magnet on the y > 0 side (as in HybridUndCenPart); My(-y) = -My(y)
    for i in range(_nper):
        if((_term is not None) and (i == _nper - 1)): #termination: last magnets shortened, inner faces kept
            hm = 0.5*_lm[1]*_term['M1']; ym = y - _lm[1]/2 + hm
            magnet(ym, my, hm); magnet(-ym, -my, hm)
        else:
            ym = y; hm = _lm[1]/2
            magnet(y, my); magnet(-y, -my)
        my *= -1
        y += _lm[1]/2 + _lp[1]/2 + _air
        if(i < _nper - 1):
            pole(y, _lp[1], _np, _np_tip, True, True); pole(-y, _lp[1], _np, _np_tip, True, True)
            y += _lm[1]/2 + _lp[1]/2 + _air
    y -= _lp[1]/4 #end half poles (tip chamfered on the inner side only)
    if(_term is None):
        pole(y, _lp[1]/2, halfNp, halfNpt, True, False); pole(-y, _lp[1]/2, halfNp, halfNpt, False, True)
    else: #termination: end pole thickness factor and vertical retraction
        tP = 0.5*_lp[1]*_term['P1']; yP = (ym + hm) + _air + tP/2
        pole(yP, tP, halfNp, halfNpt, True, False, _term['dz']); pole(-yP, tP, halfNp, halfNpt, False, True, _term['dz'])

    rad.TrfZerPerp(grp, zer, [1,0,0]) #Mirror front-back
    return z_mirror(grp, True) #Mirror top-bottom (version s: explicit upper jaw with repelling force compensation)

#*********************************Undulator Definition
UND_TYPE = 'Hybrid'

#Parameters that can be changed with --scan NAME --values ... or --set NAME=VALUE (name: description)
SCAN_KEYS = {
    'per':        'period [mm] (version r; the magnet length follows per/2 - poleThick - 2*air: set poleThick as well)',
    'poleThick':  'pole thickness along the beam y [mm] (magnet length follows: per/2 - poleThick - 2*air)',
    'poleHeight': 'pole vertical height z [mm]',
    'poleWidth':  'pole horizontal width x [mm]',
    'chPole':     'pole tip chamfer in the YZ plane [mm] (0: no pole tip)',
    'chPoleXZ':   'pole chamfer in the XZ plane, outer x corners on the gap side (45 deg, body + tip) [mm] (0: none)',
    'chPoleXZb':  'pole chamfer in the XZ plane, outer x corners at the back (45 deg) [mm] (0: none)',
    'magWidth':   'magnet horizontal width x [mm]',
    'magHeight':  'magnet vertical height z [mm]',
    'magBr':      'remanent magnetization Br [T]',
    'air':        'longitudinal air gap between magnets and poles [mm]',
    'chMagXZ':    'magnet chamfer in the XZ plane [mm]',
    'npx':        'pole subdivision along x (integer; finer = smoother transverse roll-off, slower)',
    'npy':        'pole subdivision along y (integer)',
    'taperPct':   'gap taper: total gap change from entrance to exit in % of the gap (gap*(1 -/+ P/200) at the ends)',
    'taperMM':    'gap taper: total gap change from entrance to exit in mm (gap -/+ DG/2 at the ends)',
    'termP1':     'end termination: end pole thickness factor (relative to the half pole)',
    'termM1':     'end termination: last magnet length factor',
    'termDz':     'end termination: vertical retraction of the end pole [mm]',
}
INT_KEYS = ['npx', 'npy']

#End termination variables: (name, lower bound, upper bound, start/default value)
TERM_VARS = [('termP1', 0.2, 2.0, 1.0), ('termM1', 0.1, 1.0, 0.5), ('termDz', 0.0, 3.0, 0.0)]

def TermFromP(_p):
    if(_p.get('term', 'none') == 'none'): return None
    return {'P1':_p['termP1'], 'M1':_p['termM1'], 'dz':_p['termDz']}

def BaseParams(_args):
    """All hybrid parameters in one place (these are the defaults; dimension scans override some of them)."""
    P = {}
    P['per'] = 20.         #Period [mm] (template: 20 mm)
    P['nPer'] = _args.nper #Number of periods
    P['gapOffset'] = 0.
    P['air'] = 0.05        #Longitudinal air gap between magnets and poles [mm]

    #Pole Geometry
    P['poleThick'] = 3.    #template pole: W46 x H23 x L3 mm (when changing per, set poleThick too)
    P['poleHeight'] = 23.
    P['poleWidth'] = 46.
    P['chPole'] = 0.1      #If chPole > 0, it adds pole tip (chamfer in the YZ plane)
    P['chPoleXZ'] = 0.     #Pole chamfer in the XZ plane: outer x corners on the gap side (45 deg; 0: none)
    P['chPoleXZb'] = 0.    #Pole chamfer in the XZ plane: outer x corners at the back (45 deg; 0: none)
    #Pole Subdivision Params: [npx, npy, npz] for the pole, [npx, npy, 1] for the pole tip
    #(the transverse roll-off shows a ripple of about 0.1 % at small gaps with period poleWidth/(2*npx): increase npx to reduce it)
    P['npx'] = 6; P['npy'] = 6 #5
    P['npz'] = [12,0.18]
    #nPole = [[6,1.],[5,1.],[12,0.18]]
    P['cp'] = [1.,0.,1.]   #Pole Color

    #Magnet Geometry
    P['magWidth'] = 56.    #template magnet: W56 x H31 mm, length per/2 - poleThick - 2*air
    P['magHeight'] = 31.
    P['nm'] = [2,2,[2,2./3.]] #Magnet Subdivision Params
    #P['nm'] = [[3,1.],[2,1.],[6,1./3.]]
    P['cm'] = [0.,1.,1.]   #Magnet Color
    P['chMagXZ'] = 3.      #Magnet Chamfer in the XZ plane
    P['chMagYZ'] = 0.05    #Magnet Chamfer in the YZ plane
    P['chMagYZrat'] = sqrt(3.) #Magnet Chamfer Ratio: Longitudinal/Vertical

    #Pole Material: B [G] vs H [G] data from NEOMAX
    BvsH_G = [[0.,0],[0.5,5000],[1,10000],[1.5,13000],[2,15000],[3,16500],[4,17400],[6,18500],[8,19250],[10,19800],
              [12,20250],[14,20600],[16,20900],[18,21120],[20,21250],[25,21450],[30,21590],[40,21850],[50,22000],
              [70,22170],[100,22300],[200,22500],[300,22650],[500,23000],[1000,23900],[2000,24900]]
    P['MvsH_T'] = [[BvsH_G[i][0]*1.e-04, (BvsH_G[i][1]-BvsH_G[i][0])*1.e-04] for i in range(len(BvsH_G))]

    #Magnet Material
    P['magBr'] = 1.24      #Remanent Magnetization [T]
    P['ksi'] = [0.05, 0.15] #[ksi_par, ksi_perp]; must be a list: a set or tuple is silently read by Radia as [0, 0]

    #Calculation Ranges / Precision
    P['xMax'] = 25.        #Transverse profile from -xMax to xMax [mm]
    P['nx'] = 101
    P['relaxPrec'] = 0.001; P['relaxMaxIter'] = 5000

    #Gap taper
    P['taperPct'] = _args.taper_pct #gap(y) = gap*(1 + taperPct/100*y/(nPer*per))
    P['taperMM'] = _args.taper      #gap(y) = gap + taperMM*y/(nPer*per) (use one of the two)
    P['fullY'] = _args.full_y       #build the whole length even without taper (check)

    #End termination
    P['term'] = 'on' if (_args.term == 'on' or _args.term_opt != 'none') else 'none'
    for name, lo, hi, x0 in TERM_VARS: P[name] = x0

    #Force compensation arrays (version l)
    comp_defaults(P, _args)
    return P

def BuildUndulator(_p, _gap):
    """Build the (not yet relaxed) structure for parameters _p and gap _gap; returns (grp, info)."""
    lp = [_p['poleWidth'], _p['poleThick'], _p['poleHeight']]
    lmy = _p['per']/2 - lp[1] - 2*_p['air']
    if(lmy <= 0.): raise ValueError('magnet length per/2 - poleThick - 2*air must be > 0 (got %g mm)' % lmy)
    lm = [_p['magWidth'], lmy, _p['magHeight']]
    for k_ in ['chPoleXZ', 'chPoleXZb']:
        if(not (0. <= _p[k_] < min(lp[0]/2, lp[2] + _p['chPole']))):
            raise ValueError('%s must be >= 0 and < min(poleWidth/2, poleHeight + chPole) (got %g mm)' % (k_, _p[k_]))
    #version s: explicit upper jaws when repelling compensation arrays are added (exact interaction of the two parities)
    _ZEXP['on'] = (_p.get('comp', 'none') != 'none') and (_p.get('compMode', 'repel') == 'repel'); _ZEXP['parts'] = {}
    #materials are re-created for each case (rad.UtiDelAll clears everything)
    mp = rad.MatSatIsoTab(_p['MvsH_T'])
    mm = rad.MatLin(_p['ksi'], _p['magBr'])
    if(has_taper(_p) or _p['fullY']):
        grp = HybridUndFull(_gapfun=taper_gap_function(_p, _gap), _gap_ofst=_p['gapOffset'], _nper=_p['nPer'], _air=_p['air'], _term=TermFromP(_p),
                            _lp=lp, _ch_p=_p['chPole'], _ch_p_xz=_p['chPoleXZ'], _ch_p_xzb=_p['chPoleXZb'], _np=[int(_p['npx']), int(_p['npy']), _p['npz']], _np_tip=[int(_p['npx']), int(_p['npy']), 1],
                            _mp=mp, _cp=_p['cp'],
                            _lm=lm, _ch_m_xz=_p['chMagXZ'], _ch_m_yz=_p['chMagYZ'], _ch_m_yz_r=_p['chMagYZrat'],
                            _nm=_p['nm'], _mm=mm, _cm=_p['cm'])
    else:
        grp = HybridUndCenPart(_gap=_gap, _gap_ofst=_p['gapOffset'], _nper=_p['nPer'], _air=_p['air'], _term=TermFromP(_p),
                             _lp=lp, _ch_p=_p['chPole'], _ch_p_xz=_p['chPoleXZ'], _ch_p_xzb=_p['chPoleXZb'], _np=[int(_p['npx']), int(_p['npy']), _p['npz']], _np_tip=[int(_p['npx']), int(_p['npy']), 1],
                             _mp=mp, _cp=_p['cp'],
                             _lm=lm, _ch_m_xz=_p['chMagXZ'], _ch_m_yz=_p['chMagYZ'], _ch_m_yz_r=_p['chMagYZrat'],
                             _nm=_p['nm'], _mm=mm, _cm=_p['cm'])
    gl = rad.ObjGeoLim(grp)
    info = {'lp':lp, 'lm':lm, 'halfLength':max(abs(gl[2]), abs(gl[3]))}
    return add_comp(grp, info, _p, _gap, 0.5*max(lp[0], lm[0])) #force compensation arrays (version l), if switched on

def Describe(_p, _info):
    return [taper_text(_p), term_text(_p), 'Period: %g mm; Periods: %d; Structure length: %.3f mm' % (_p['per'], _p['nPer'], 2*_info['halfLength']),
            'Pole size [mm] (x, y, z): %s; Magnet size [mm] (x, y, z): %s' %
            ([round(v, 4) for v in _info['lp']], [round(v, 4) for v in _info['lm']]),
            'Pole chamfers [mm]: tip (YZ) %g, XZ gap side %g, XZ back %g' % (_p['chPole'], _p['chPoleXZ'], _p['chPoleXZb'])]

AnalyticB0 = None #no simple closed-form estimate for a hybrid structure

def DefaultOut(_p):
    return 'HybT'

def Notes(_p, _gaps, _args):
    """Model-specific warnings printed after the results."""
    out = []
    if((int(_p['npx']) < 12) and (min(_gaps) < 10.)):
        out.append('Note: with the pole mesh npx = %d, the transverse roll-off, good-field widths and multipoles (sextupole) at gaps '
                   'below about 10 mm are limited by the mesh (at 5 mm even the sign of b3 can be wrong); '
                   'use --set npx=12 (with fewer periods, since memory grows ~4x) for these quantities.' % int(_p['npx']))
    if((_p['chPoleXZ'] > 0. or _p['chPoleXZb'] > 0.) and int(_p['npx']) < 12):
        out.append('Note: with pole chamfers in the XZ plane (chPoleXZ = %g, chPoleXZb = %g mm) and npx = %d, the outer pole cells are '
                   'cut polyhedra and the transverse profile (roll-off, good-field width, multipoles) can show mesh ripples of ~0.5 %%; '
                   'use --set npx=12 or 18 for these quantities (the peak field and K are hardly affected).' % (_p['chPoleXZ'], _p['chPoleXZb'], int(_p['npx'])))
    if(has_taper(_p) or _p['fullY']):
        out.append('Note: the gap taper / full-length build uses no y symmetry: about 4x the memory and time of the untapered case '
                   '(15 periods: ~7.6 GB per process) - use fewer periods or processes (e.g. --nper 5, -n 2).')
    return out

#*********************************MPI Helpers
def has_taper(_p):
    return (_p.get('taperPct', 0) != 0) or (_p.get('taperMM', 0) != 0)

def taper_delta(_p, _gap):
    """Total gap change DG [mm] from entrance to exit: --taper DG [mm] or --taper-pct P [% of the gap] (not both)."""
    if((_p.get('taperPct', 0) != 0) and (_p.get('taperMM', 0) != 0)):
        raise ValueError('give the gap taper either in % (--taper-pct / taperPct) or in mm (--taper / taperMM), not both')
    return _p['taperMM'] if _p.get('taperMM', 0) != 0 else _gap*_p.get('taperPct', 0)/100.

def taper_gap_function(_p, _gap):
    """Gap along the beam: gap(y) = gap + DG*y/L, L = nPer*per (linear taper, symmetric jaws), DG from taper_delta."""
    L = _p['nPer']*_p['per']; dg = taper_delta(_p, _gap)
    return lambda y: _gap + dg*y/L

def term_text(_p):
    if(_p.get('term', 'none') == 'none'): return 'No end termination'
    return 'End termination: ' + ', '.join('%s = %.4g' % (n, _p[n]) for n, lo, hi, x0 in TERM_VARS)

def nelder_mead(_f, _x0, _lo, _hi, _maxeval=40, _tol=1.e-4):
    """Bounded Nelder-Mead on normalized variables u = (x - lo)/(hi - lo) in [0, 1] (clipped). Returns (x, f, history)."""
    import numpy as np
    lo = np.array(_lo, dtype=float); hi = np.array(_hi, dtype=float); n = len(lo)
    toX = lambda u: lo + np.clip(u, 0., 1.)*(hi - lo)
    hist = []
    def F(u):
        v = float(_f(toX(u))); hist.append((toX(u).tolist(), v)); return v
    u0 = (np.array(_x0, dtype=float) - lo)/(hi - lo)
    simplex = [np.clip(u0, 0., 1.)]
    for i in range(n):
        u = simplex[0].copy(); u[i] = u[i] + 0.2 if u[i] + 0.2 <= 1. else u[i] - 0.2; simplex.append(u)
    fs = [F(u) for u in simplex]
    while(len(hist) < _maxeval):
        order = np.argsort(fs); simplex = [simplex[i] for i in order]; fs = [fs[i] for i in order]
        if(abs(fs[-1] - fs[0]) <= _tol*max(abs(fs[0]), 1.e-12) and np.max([np.max(np.abs(u - simplex[0])) for u in simplex]) < 1.e-3): break
        c = np.mean(simplex[:-1], axis=0)
        ur = np.clip(c + (c - simplex[-1]), 0., 1.); fr = F(ur)
        if(fr < fs[0]):
            ue = np.clip(c + 2.*(c - simplex[-1]), 0., 1.); fe = F(ue)
            simplex[-1], fs[-1] = (ue, fe) if fe < fr else (ur, fr)
        elif(fr < fs[-2]): simplex[-1], fs[-1] = ur, fr
        else:
            uc = np.clip(c + 0.5*(simplex[-1] - c), 0., 1.); fc = F(uc)
            if(fc < fs[-1]): simplex[-1], fs[-1] = uc, fc
            else:
                for i in range(1, len(simplex)): simplex[i] = simplex[0] + 0.5*(simplex[i] - simplex[0]); fs[i] = F(simplex[i])
    k = int(np.argmin(fs))
    return toX(simplex[k]), fs[k], hist

def term_eval(_p, _gap, _wHalf):
    """Build + relax with parameters _p; returns (objective, I1z [T.mm], I2c [T.mm^2], I2half [T.mm^2])."""
    import numpy as np
    rad.UtiDelAll()
    grp, info = BuildUndulator(_p, _gap)
    rad.RlxAuto(rad.RlxPre(grp), _p['relaxPrec'], _p['relaxMaxIter'])
    I1 = rad.FldInt(grp, 'inf', 'ibz', [0,-1,0], [0,1,0])
    per = _p['per']; L = _p['nPer']*per
    yEnd = info['halfLength'] + max(4.*_gap, 2.*per); yFar = max(1000., 10.*yEnd)
    h = per/40.; n = int(round(2*yEnd/h)) + 1
    yIn = linspace(-yEnd, yEnd, n); h = yIn[1] - yIn[0]
    yOut = []; y = yEnd; st = h
    while(y < yFar): st *= 1.05; y = min(yFar, y + st); yOut.append(y)
    ys = np.array([-v for v in reversed(yOut)] + yIn + yOut)
    B = np.array(as_list(rad.Fld(grp, 'bz', [[0, float(y), 0] for y in ys])))
    d = np.diff(ys)
    I1r = np.concatenate([[0.], np.cumsum(0.5*d*(B[1:] + B[:-1]))])
    I2c = float(-np.sum(0.5*d*(ys[1:]*B[1:] + ys[:-1]*B[:-1])))
    neg = ys <= 0.
    I2h = float(np.trapezoid(I1r[neg], ys[neg]))
    f = I1**2 + (I2c/L)**2 + _wHalf*(I2h/L)**2
    return f, I1, I2c, I2h

def optimize_termination(_p, _gap, _args):
    """Nelder-Mead over the termination variables (TERM_VARS) for gap _gap, on a short model (--term-nper)."""
    q = dict(_p); q['term'] = 'on'
    nP = int(_p['nPer'])
    nOpt = _args.term_nper if _args.term_nper > 0 else (nP if nP <= 4 else (4 if nP % 2 == 0 else 3))
    q['nPer'] = nOpt
    sel = [v for v in TERM_VARS if (not _args.term_vars) or (v[0] in _args.term_vars)] #optimized variables; the others keep their values
    if(not sel): raise ValueError('--term-vars: none of %s is a termination variable (%s)' % (_args.term_vars, ', '.join(v[0] for v in TERM_VARS)))
    names = [v[0] for v in sel]; lo = [v[1] for v in sel]; hi = [v[2] for v in sel]
    x0 = [min(max(_p.get(n_, v[3]), v[1]), v[2]) for n_, v in zip(names, sel)]
    qn = dict(q); qn['term'] = 'none'
    f0, I10, I2c0, I2h0 = term_eval(qn, _gap, _args.term_w_half)
    def F(x):
        for n_, v in zip(names, x): q[n_] = float(v)
        return term_eval(q, _gap, _args.term_w_half)[0]
    t0 = time.time()
    xb, fb, hist = nelder_mead(F, x0, lo, hi, _args.term_maxeval)
    for n_, v in zip(names, xb): q[n_] = float(v)
    fb, I1b, I2cb, I2hb = term_eval(q, _gap, _args.term_w_half)
    return {'vars':dict({v[0]:float(q[v[0]]) for v in TERM_VARS}, **{n_:float(v) for n_, v in zip(names, xb)}), 'f':fb, 'I1':I1b, 'I2c':I2cb, 'I2half':I2hb,
            'I1none':I10, 'I2halfNone':I2h0, 'nEval':len(hist) + 2, 'nPerOpt':nOpt, 'gap':_gap, 'time':time.time() - t0}

def taper_text(_p):
    if(not has_taper(_p)): return 'No gap taper' + (' (full-length build)' if _p.get('fullY') else ' (y-symmetric half structure)')
    if(_p.get('taperMM', 0) != 0):
        return 'Gap taper %+g mm from entrance to exit (gap -/+ %g mm at y = -/+ L/2, L = %g mm); full-length build' % (
            _p['taperMM'], _p['taperMM']/2, _p['nPer']*_p['per'])
    t = _p['taperPct']
    return 'Gap taper %+g %% of the gap from entrance to exit (gap*(1 %+g %%) at y = -L/2, gap*(1 %+g %%) at y = +L/2, L = %g mm); full-length build' % (
        t, -t/2, t/2, _p['nPer']*_p['per'])


@contextlib.contextmanager
def _silence_c_output():
    """Temporarily redirect C-level stdout/stderr (where Radia prints its warnings) to /dev/null."""
    sys.stdout.flush(); sys.stderr.flush()
    def cflush(): #flush the C runtime buffers (POSIX libc, or the Windows CRT; never fails)
        for lib in ([None] if os.name != 'nt' else ['ucrtbase', 'msvcrt']):
            try:
                ctypes.CDLL(lib).fflush(None); return
            except Exception: pass
    cflush()
    saved = [os.dup(1), os.dup(2)]
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1); os.dup2(devnull, 2)
        yield
    finally:
        cflush()
        os.dup2(saved[0], 1); os.dup2(saved[1], 2)
        for fd in saved + [devnull]: os.close(fd)

def init_mpi():
    """Return (comm, rank, size); falls back to a serial run if mpi4py is missing.
    Radia's own MPI is NOT switched on here (see enable_radia_mpi)."""
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        return comm, comm.Get_rank(), comm.Get_size()
    except ImportError:
        return None, 0, 1

def enable_radia_mpi(_comm, _size):
    """Switch on Radia's own MPI (all processes then cooperate on each Radia call). Returns False if not available."""
    if((_comm is None) or (_size < 2)): return False
    with _silence_c_output():
        return rad.UtiMPI('in') >= 0 #UtiMPI returns -1 (and prints a warning) if this Radia build has no MPI support

#*********************************Analysis of One Case
def as_list(_v):
    return _v if isinstance(_v, list) else [_v] #rad.Fld returns a scalar for a single point

def linspace(_a, _b, _n):
    return [_a + i*(_b - _a)/(_n - 1) for i in range(_n)] if _n > 1 else [_a]

def interp(_xs, _ys, _x):
    """Linear interpolation of _ys(_xs) at _x (xs increasing)."""
    if(_x <= _xs[0]): return _ys[0]
    for i in range(1, len(_xs)):
        if(_x <= _xs[i]):
            t = (_x - _xs[i-1])/(_xs[i] - _xs[i-1]); return _ys[i-1] + t*(_ys[i] - _ys[i-1])
    return _ys[-1]

def rolloff_analysis(_xs, _Bz):
    """Roll-off dB/B0 [%] of the transverse profile, values at |x| = 5, 10 mm, and good-field half-widths."""
    B0 = interp(_xs, _Bz, 0.)
    ro = [100.*(b - B0)/B0 for b in _Bz]
    res = {'rolloff':ro}
    for xr in [5., 10.]:
        res['ro%g' % xr] = 0.5*(interp(_xs, ro, xr) + interp(_xs, ro, -xr)) if xr <= _xs[-1] else float('nan')
    for tol, key in [(0.1, 'gfw01'), (1., 'gfw1')]:
        #largest half-width w such that |dB/B0| <= tol for all |x| <= w (scanned outwards from the centre)
        w = 0.
        for x, r in sorted(zip(_xs, ro), key=lambda t: abs(t[0])):
            if(abs(r) > tol): break
            w = abs(x)
        res[key] = w
    return res

def integral_analysis(_grp, _p, _info, _gap, _xsI):
    """First and second field integrals on axis, and the first integral vs x."""
    res = {}
    res['I1z'] = rad.FldInt(_grp, 'inf', 'ibz', [0,-1,0], [0,1,0]) #infinite-line integrals [T.mm]
    res['I1x'] = rad.FldInt(_grp, 'inf', 'ibx', [0,-1,0], [0,1,0])
    #Numerical integrals on a long line: fine steps (per/40) for |y| <= Y (just beyond the fringe fields), then steps growing
    #by 5 % up to |y| = Yfar >= 1000 mm, because the end field decays only as 1/y^3 (I1 converges as 1/Y^2)
    yEnd = _info['halfLength'] + max(4.*_gap, 2.*_p['per'])
    yFar = max(1000., 10.*yEnd)
    h = _p['per']/40.
    n = int(round(2*yEnd/h)) + 1
    yIn = linspace(-yEnd, yEnd, n); h = yIn[1] - yIn[0]
    yOut = []; y = yEnd; st = h
    while(y < yFar):
        st *= 1.05; y = min(yFar, y + st); yOut.append(y)
    ys = [-v for v in reversed(yOut)] + yIn + yOut
    iExit = len(yOut) + n - 1 #index of y = +Y
    Bxz = pfld(_grp, 'bxbz', [[0, y, 0] for y in ys], _prec='fp64') #integrated numerically: always fp64
    for comp, B in [('z', [b[1] for b in Bxz]), ('x', [b[0] for b in Bxz])]:
        I1 = [0.]*len(ys); I2 = [0.]*len(ys); I2c = 0.
        for i in range(1, len(ys)):
            d = ys[i] - ys[i-1]
            I1[i] = I1[i-1] + 0.5*d*(B[i-1] + B[i])
            I2[i] = I2[i-1] + 0.5*d*(I1[i-1] + I1[i])
            I2c -= 0.5*d*(ys[i-1]*B[i-1] + ys[i]*B[i])
        res['I1' + comp + 'Num'] = I1[-1]; res['I2' + comp] = I2c; res['I2' + comp + 'E'] = I2[iExit]
    res['intRange'] = yEnd; res['intFar'] = yFar
    I_ = pmap(lambda x: (rad.FldInt(_grp, 'inf', 'ibz', [x,-1,0], [x,1,0]), rad.FldInt(_grp, 'inf', 'ibx', [x,-1,0], [x,1,0])), list(_xsI))
    res['I1z_x'] = [v[0] for v in I_]; res['I1x_x'] = [v[1] for v in I_]
    return res

def harmonic_analysis(_grp, _p, _args):
    """Effective field and K from the harmonics of the on-axis field over the central periods:
    B_n = amplitude of harmonic n of Bz(y) (and Bx(y)); B_eff = sqrt(sum_n (B_n/n)^2); K_eff = 0.0934*B_eff[T]*per[mm]."""
    import numpy as np
    per = _p['per']
    nc = max(1, min(int(_args.keff_nper), int(_p['nPer']) - 2)) #central periods used (away from the ends)
    nps = 64
    ys = np.array([-nc*per/2 + i*per/nps for i in range(nc*nps)])
    Bxz = np.array(pfld(_grp, 'bxbz', [[0, float(y), 0] for y in ys])) #version o: fast evaluator if switched on
    res = {'nPerHarm':nc}
    for comp, B in [('z', Bxz[:,1]), ('x', Bxz[:,0])]:
        Bn = []
        for n in range(1, int(_args.keff_nh) + 1):
            ph = 2*pi*n*ys/per
            Bn.append(float(np.hypot(2*np.mean(B*np.cos(ph)), 2*np.mean(B*np.sin(ph)))))
        Beff = float(np.sqrt(sum((b/(i + 1))**2 for i, b in enumerate(Bn))))
        res['Bn_' + comp] = Bn; res['Beff_' + comp] = Beff; res['Keff_' + comp] = 0.0934*Beff*per
    res['K1'] = 0.0934*res['Bn_z'][0]*per #from the fundamental only
    return res

ME_GEV = 0.51099895e-3 #electron rest energy [GeV]

def trajectory_analysis(_grp, _p, _info, _gap, _args, _Keff):
    """Electron trajectory through the whole field (rad.FldPtcTrj) for the energy _args.energy [GeV].
    Returns y, x, x', z, z' (mm, rad), oscillation amplitudes in the central periods, the analytic estimates
    x_amp = K*per/(2*pi*gamma), x'_amp = K/gamma, and the values at the exit y = Y."""
    E = _args.energy
    gam = E/ME_GEV
    Brho = 3.33564095*sqrt(E**2 - ME_GEV**2) #[T.m]
    per = _p['per']
    Y = _args.traj_range if _args.traj_range > 0 else _info['halfLength'] + max(4.*_gap, 2.*per)
    npts = int(round(2*Y/(per/_args.traj_ppp))) + 1
    x0, xp0, z0, zp0 = _args.traj_init
    trj = rad.FldPtcTrj(_grp, E, [x0, xp0*1.e-3, z0, zp0*1.e-3], [-Y, Y], npts)
    ys = [t[0] for t in trj]; xs = [t[1] for t in trj]; xps = [t[2] for t in trj]; zs = [t[3] for t in trj]; zps = [t[4] for t in trj]
    #Oscillation in the central periods (the same region as the effective field)
    #(the oscillating part only: a smooth trend - quadratic for positions, linear for angles - caused by the non-oscillating
    # end/stray field of the untermined structure is fitted together with the harmonics 1..5 of the period and removed)
    import numpy as np
    nc = max(1, min(int(_args.keff_nper), int(_p['nPer']) - 2))
    sel = [i for i, y in enumerate(ys) if abs(y) <= nc*per/2]
    yv = np.array([ys[i] for i in sel]); ku = 2*pi/per
    harm = np.column_stack([f(n*ku*yv) for n in range(1, 6) for f in (np.cos, np.sin)]) if len(sel) else None
    def half_pp(v, deg):
        if(len(sel) < 12): return float('nan')
        vv = np.array([v[i] for i in sel])
        A = np.column_stack([yv**d for d in range(deg + 1)] + [harm])
        c = np.linalg.lstsq(A, vv, rcond=None)[0]
        osc = harm.dot(c[deg + 1:])
        return float(0.5*(osc.max() - osc.min()))
    res = {'y':ys, 'x':xs, 'xp':xps, 'z':zs, 'zp':zps, 'E':E, 'gamma':gam, 'Brho':Brho, 'Y':Y,
           'xAmp':half_pp(xs, 2), 'xpAmp':half_pp(xps, 1), 'zAmp':half_pp(zs, 2), 'zpAmp':half_pp(zps, 1),
           'xAmpPred':_Keff*per/(2*pi*gam), 'xpAmpPred':_Keff/gam,
           'xExit':xs[-1], 'xpExit':xps[-1], 'zExit':zs[-1], 'zpExit':zps[-1]}
    #Exit angle expected from the first integral over the same range (|x'| = |I1z|/(B rho) for a start on axis),
    #integrated numerically: rad.FldInt(..., 'fin', ...) was found to be wrong for the hybrid structure (the 'inf' form is correct)
    nI = int(round(2*Y/(per/40.))) + 1
    yI = linspace(-Y, Y, nI)
    BI = as_list(rad.Fld(_grp, 'bz', [[x0, y, z0] for y in yI]))
    res['I1zFin'] = sum(0.5*(yI[i] - yI[i-1])*(BI[i-1] + BI[i]) for i in range(1, nI))
    res['xpExitPred'] = abs(res['I1zFin'])*1.e-3/Brho
    return res

def taper_analysis(_ys, _Bz, _p, _gap):
    """Local peak field along y: the extremum of |Bz| in each half period inside the periodic part (one period
    away from each end), a linear fit B(y) = B0 + dB/dy*y, and the local K(y) = 0.0934*B*per at the entrance
    and exit of the periodic part (y = -/+ L/2, L = nper*per) and the total dK/K."""
    import numpy as np
    per = _p['per']; L = _p['nPer']*per
    ys = np.array(_ys); B = np.abs(np.array(_Bz))
    yPk, bPk = [], []
    nHalf = int(np.floor(L/(per/2)))
    for j in range(nHalf):
        y1 = -L/2 + j*per/2; y2 = y1 + per/2
        if((y1 < -L/2 + per) or (y2 > L/2 - per)): continue #skip the end periods
        sel = (ys >= y1) & (ys < y2)
        if(sel.sum() < 3): continue
        i = int(np.argmax(B[sel])); yPk.append(float(ys[sel][i])); bPk.append(float(B[sel][i]))
    res = {'tapPeaksY':yPk, 'tapPeaksB':bPk}
    if(len(yPk) >= 3):
        slope, b0 = np.polyfit(yPk, bPk, 1)
        res['tapB0'] = float(b0); res['tapSlope'] = float(slope) #T/mm
        res['tapKin'] = 0.0934*(b0 - slope*L/2)*per; res['tapKout'] = 0.0934*(b0 + slope*L/2)*per
        res['tapdKK'] = 100.*slope*L/b0 #% total change of K from entrance to exit
        res['tapGapIn'] = taper_gap_function(_p, _gap)(-L/2); res['tapGapOut'] = taper_gap_function(_p, _gap)(L/2)
    return res

#Multipole names and units (index k = n - 1: 0 dipole, 1 quadrupole, 2 sextupole, 3 octupole)
MP_NAMES = ['dipole', 'quadrupole', 'sextupole', 'octupole']
MP_UNITS_INT = ['T.m', 'T', 'T/m', 'T/m^2']    #integrated
MP_UNITS_LOC = ['T', 'T/m', 'T/m^2', 'T/m^3']  #local (peak field)

def multipole_analysis(_grp, _gap, _args, _xsT, _BzT):
    """Normal (b) and skew (a) multipoles, dipole to octupole, of the integrated field (circle and mid-plane methods)
    and of the peak field Bz(x) at y = 0. Returns coefficients in SI units: the k-th coefficient multiplies x^k."""
    import numpy as np
    res = {}
    #Circle method: Bz + i*Bx = sum_n (B_n + i*A_n)*((x + i*z)/r0)^(n-1), integrated along y
    r0 = _args.mp_r0 if _args.mp_r0 > 0 else 0.4*_gap
    r0 = min(r0, 0.45*_gap) #the circle must stay inside the gap
    N = int(_args.mp_n)
    th = np.array([2*pi*k/N for k in range(N)])
    I_ = pmap(lambda t: (rad.FldInt(_grp, 'inf', 'ibz', [r0*cos(t), -1, r0*sin(t)], [r0*cos(t), 1, r0*sin(t)]),
                         rad.FldInt(_grp, 'inf', 'ibx', [r0*cos(t), -1, r0*sin(t)], [r0*cos(t), 1, r0*sin(t)])), list(th))
    Iz = np.array([v[0] for v in I_]); Ix = np.array([v[1] for v in I_])
    F = Iz + 1j*Ix
    circ = []; circR0 = []
    for k in range(4):
        C = np.mean(F*np.exp(-1j*k*th))   #B_n + i*A_n at r0 [T.mm], n = k + 1
        circR0.append((float(C.real), float(C.imag)))
        sc = 1.e-3*(1.e3**k)/(r0**k)       #T.mm at r0 -> SI coefficient of x^k (T.m, T, T/m, T/m^2)
        circ.append((float(C.real)*sc, float(C.imag)*sc))
    res['r0'] = r0; res['nCircle'] = N; res['circle'] = circ; res['circleR0'] = circR0
    #Mid-plane method: polynomial fit of I1z(x) (normal) and I1x(x) (skew) on z = 0
    #(by default over |x| <= r0: the multipole series converges only up to the nearest magnet, i.e. |x + iz| < gap/2)
    xf = _args.mp_xfit if _args.mp_xfit > 0 else r0
    nf = 21
    xs = np.linspace(-xf, xf, nf)
    Izm = [rad.FldInt(_grp, 'inf', 'ibz', [x, -1, 0], [x, 1, 0]) for x in xs]
    Ixm = [rad.FldInt(_grp, 'inf', 'ibx', [x, -1, 0], [x, 1, 0]) for x in xs]
    order = min(max(3, int(_args.mp_order)), nf - 2)
    pz = np.polyfit(xs, Izm, order)[::-1]; px = np.polyfit(xs, Ixm, order)[::-1]
    res['midplane'] = [(float(pz[k])*1.e-3*(1.e3**k), float(px[k])*1.e-3*(1.e3**k)) for k in range(4)]
    res['xfit'] = xf; res['order'] = order
    #Peak field: local normal multipoles of Bz(x) at y = z = 0 (same fit range and points)
    pl = np.polyfit(xs, np.array(as_list(rad.Fld(_grp, 'bz', [[x, 0, 0] for x in xs]))), order)[::-1]
    res['peak'] = [float(pl[k])*(1.e3**k) for k in range(4)]
    return res

def force_analysis(_grp, _k):
    """Force [N] on the lower array from the field of the upper array (and the reverse, as a check).
    The relaxed structure is duplicated with its symmetries made explicit ('FreeSym->True'): this gives one container
    per symmetric copy of the built quarter, and the copies are sorted into the lower (z < 0) and upper (z > 0) arrays.
    (Cutting with ObjCutMag at z = 0 does not work here: the median plane lies in the gap and cuts no element.)"""
    main = _COMP['main'] if (_COMP['on'] and _COMP['main'] is not None) else _grp
    lo, up = split_jaws(free_copies(main)) #(ObjDpl/FreeSym does not unfold nested containers: main and compensation separately)
    if((len(lo) == 0) or (len(up) == 0)): return None
    if(not _COMP['on']):
        lower = rad.ObjCnt(lo); upper = rad.ObjCnt(up)
        res = {'F_lower':rad.FldEnrFrc(lower, upper, 'fx|fy|fz', _k), 'F_upper':rad.FldEnrFrc(upper, lower, 'fx|fy|fz', _k)}
        if(_COMP.get('tapered')): res['T_lower'] = rad.FldEnrTrq(lower, upper, 'tx', [0, 0, 0], _k) #version n: pitch moment [N.mm]
        return res
    lc, uc = split_jaws(free_copies(_COMP['grp'])) #version l: force compensation arrays
    L = rad.ObjCnt(lo + lc); U = rad.ObjCnt(up + uc)
    fT = rad.FldEnrFrc(L, U, 'fx|fy|fz', _k); fTU = rad.FldEnrFrc(U, L, 'fx|fy|fz', _k)
    fM = rad.FldEnrFrc(rad.ObjCnt(lo), rad.ObjCnt(up), 'fx|fy|fz', _k)
    fC = rad.FldEnrFrc(rad.ObjCnt(lc), rad.ObjCnt(uc), 'fx|fy|fz', _k)
    res = {'F_lower':fT, 'F_upper':fTU, 'F_main':fM, 'F_comp':fC, 'F_cross':[fT[i] - fM[i] - fC[i] for i in range(3)]}
    if(_COMP.get('tapered')): #version n: pitch moment Tx [N.mm] of the lower girder about the x axis through the centre
        tT = rad.FldEnrTrq(L, U, 'tx', [0, 0, 0], _k); tM = rad.FldEnrTrq(rad.ObjCnt(lo), rad.ObjCnt(up), 'tx', [0, 0, 0], _k)
        tC = rad.FldEnrTrq(rad.ObjCnt(lc), rad.ObjCnt(uc), 'tx', [0, 0, 0], _k)
        res.update(T_lower=tT, T_main=tM, T_comp=tC, T_cross=tT - tM - tC)
    return res

def dynamic_integral_analysis(_grp, _p, _info, _gap, _args):
    """Dynamic field integrals: tracked exit angles of electrons (energy _args.energy) started with zero angle at
    horizontal offsets x0 (z0 = 0) and vertical offsets z0 (x0 = 0), expressed as equivalent field integrals [T.mm],
    compared with the straight-line integrals and with the 2nd-order (Elleaume) estimate from Phi = int (int B dy')^2 dy."""
    import numpy as np
    E = _args.energy
    Brho = 3.33564095*sqrt(E**2 - ME_GEV**2) #[T.m]
    BrhoMM = 1.e3*Brho                       #[T.mm]
    per = _p['per']
    Y = _args.dyn_range if _args.dyn_range > 0 else _info['halfLength'] + max(4.*_gap, 2.*per)
    nT = int(round(2*Y/(per/_args.dyn_ppp))) + 1
    nL = int(round(2*Y/(per/40.))) + 1
    yL = linspace(-Y, Y, nL)
    xs = linspace(-_args.dyn_x, _args.dyn_x, _args.dyn_nx)
    zMax = _args.dyn_z if _args.dyn_z > 0 else 0.4*_gap
    zMax = min(zMax, 0.45*_gap)
    zs = linspace(-zMax, zMax, _args.dyn_nz)

    def line(x0, z0):
        """Straight line at (x0, z0): running integrals of Bx, Bz on |y| <= Y, the integrals, and Phi."""
        B = np.array(rad.Fld(_grp, 'bxbz', [[x0, y, z0] for y in yL]))
        res = []
        for c in (0, 1):
            I = np.concatenate([[0.], np.cumsum(0.5*np.diff(yL)*(B[1:, c] + B[:-1, c]))])
            res.append(I)
        #Oscillating part of the running integrals: subtract a moving average over one period (removes the
        #non-oscillating steering from I1 != 0, which is not part of Elleaume's periodic 2nd-order potential)
        nw = int(round(per/(yL[1] - yL[0])))
        ker = np.ones(nw)/nw
        osc = [I - np.convolve(np.pad(I, (nw//2, nw - 1 - nw//2), mode='edge'), ker, mode='valid') for I in res]
        Phi = float(np.trapezoid(osc[0]**2 + osc[1]**2, yL)) #[T^2 mm^3]
        return res[1][-1], res[0][-1], Phi                   #I1z, I1x over |y| <= Y, Phi (oscillating part)

    def track(x0, z0):
        t = rad.FldPtcTrj(_grp, E, [x0, 0., z0, 0.], [-Y, Y], nT)
        return t[-1][2], t[-1][4] #x', z' at the exit [rad]

    res = {'E':E, 'Brho':Brho, 'Y':Y, 'xs':xs, 'zs':zs}
    #Horizontal scan (z0 = 0): I_dyn,z(x0)
    H_ = pmap(lambda x: (rad.FldInt(_grp, 'inf', 'ibz', [x, -1, 0], [x, 1, 0]), line(x, 0.), track(x, 0.)), list(xs)) #shared in a group
    IzInf = [v[0] for v in H_]; Lx = [v[1] for v in H_]; Tx = [v[2] for v in H_]
    tailZ = [IzInf[i] - Lx[i][0] for i in range(len(xs))]
    res['IzStat'] = IzInf
    res['IzDyn'] = [-BrhoMM*Tx[i][0] + tailZ[i] for i in range(len(xs))]
    dPhidx = np.gradient(np.array([L[2] for L in Lx]), np.array(xs)) if len(xs) > 2 else np.zeros(len(xs))
    res['IzEst'] = [IzInf[i] + dPhidx[i]/(2*BrhoMM) for i in range(len(xs))]
    #Trajectory walk-off part: tracked dynamic part minus the oscillation (2nd-order) part; it comes from the transverse
    #drift of the trajectory caused by I1 != 0 (unterminated structure) sampling the field gradient, and vanishes when I1 = 0
    res['IzWalk'] = [res['IzDyn'][i] - res['IzEst'][i] for i in range(len(xs))]
    #Vertical scan (x0 = 0): I_dyn,x(z0)
    V_ = pmap(lambda z: (rad.FldInt(_grp, 'inf', 'ibx', [0, -1, z], [0, 1, z]), line(0., z), track(0., z)), list(zs))
    IxInf = [v[0] for v in V_]; Lz = [v[1] for v in V_]; Tz = [v[2] for v in V_]
    tailX = [IxInf[i] - Lz[i][1] for i in range(len(zs))]
    res['IxStat'] = IxInf
    res['IxDyn'] = [BrhoMM*Tz[i][1] + tailX[i] for i in range(len(zs))]
    dPhidz = np.gradient(np.array([L[2] for L in Lz]), np.array(zs)) if len(zs) > 2 else np.zeros(len(zs))
    res['IxEst'] = [IxInf[i] - dPhidz[i]/(2*BrhoMM) for i in range(len(zs))]
    #Dynamic multipoles (horizontal): polynomial fit of I_dyn,z(x) and of the dynamic part dI = I_dyn,z - I1z
    order = min(6, len(xs) - 2)
    xa = np.array(xs)
    pD = np.polyfit(xa, np.array(res['IzDyn']), order)[::-1]
    pS = np.polyfit(xa, np.array(res['IzStat']), order)[::-1]
    res['bDyn'] = [float(pD[k])*1.e-3*(1.e3**k) for k in range(4)]  #SI (T.m, T, T/m, T/m^2)
    res['bStat'] = [float(pS[k])*1.e-3*(1.e3**k) for k in range(4)]
    #Dynamic gradients (linear slopes at the axis) and focal lengths f = Brho/G (G in T; f > 0: focusing for electrons)
    res['Gx'] = res['bDyn'][1]; res['GxStat'] = res['bStat'][1]
    pz = np.polyfit(np.array(zs), np.array(res['IxDyn']), min(3, len(zs) - 2))[::-1]
    res['Gz'] = float(pz[1]) #T.mm/mm = T
    res['fx'] = Brho/res['Gx'] if abs(res['Gx']) > 1.e-12 else float('inf')
    res['fz'] = -Brho/res['Gz'] if abs(res['Gz']) > 1.e-12 else float('inf')
    #Deviation of the dynamic from the static integral at the largest offset
    res['dIzMax'] = res['IzDyn'][-1] - res['IzStat'][-1]
    res['dIzOscMax'] = res['IzEst'][-1] - res['IzStat'][-1]
    pO = np.polyfit(xa, np.array(res['IzEst']), order)[::-1]
    res['GxOsc'] = float(pO[1])
    return res

def kick_analysis(_grp, _p, _gap, _args):
    """2nd-order kick maps (Radia FldFocKickPer): periodic part of the field, nper periods, integrated over one period."""
    rx = _args.kick_range[0]
    rz = _args.kick_range[1] if _args.kick_range[1] > 0 else 0.8*_gap #vertical range kept inside the gap by default
    rz = min(rz, 0.9*_gap)
    nx, nz = _args.kick_np
    units = _args.kick_units
    com = '%s undulator, per %g mm, nper %d, gap %g mm' % (UND_TYPE, _p['per'], _p['nPer'], _gap)
    kk = rad.FldFocKickPer(_grp, [0, -_p['per']/2, 0], [0,1,0], _p['per'], int(_p['nPer']), [1,0,0],
                           rx, int(nx), rz, int(nz), com, [_args.kick_nh, _args.kick_nps, 0, 0], units, _args.energy, 'fix')
    return {'kx':kk[0], 'kz':kk[1], 'pot':kk[2], 'x':kk[3], 'z':kk[4], 'text':kk[5], 'units':units, 'rx':rx, 'rz':rz}

#*********************************Cross-Sectional Field Maps (version h)
XSEC_PLANES = {'xz':'transverse cross-section x-z', 'yz':'longitudinal section y-z (centre)',
               'yzend':'longitudinal section y-z (downstream end)', 'xy':'horizontal section x-y'}
XSEC_COMP = {'b':'|B|', 'bx':'Bx', 'by':'By', 'bz':'Bz'}
XSEC_CMAPS_HELP = 'Sequential: viridis, plasma, inferno, magma, cividis, turbo, jet, Greys; diverging: RdBu_r, coolwarm, bwr, seismic, PuOr_r, Spectral_r (any Matplotlib name).'
XSEC_PAR = {'x':[-1., 1., 1.], 'z':[-1., -1., 1.]} #parity of (Bx, By, Bz) and (Mx, My, Mz) under the x and z mirrors of the structure

def xsec_off(_v):
    """Radia treats points exactly on a symmetry plane (x, y or z = 0) as outside the material: shift them by 1 um."""
    return _v if abs(_v) > 1.e-9 else 1.e-3

def xsec_axis_sym(_R, _h):
    """Cell-centred axis symmetric about 0 (no point on the symmetry plane): +-(k + 1/2)*h, |v| < R + h/2."""
    m = max(1, int(_R/_h + 0.5))
    pos = [(k + 0.5)*_h for k in range(m)]
    return [-v for v in reversed(pos)] + pos

def xsec_axis(_a, _b, _h):
    """Cell-centred axis on [_a, _b] with an even number of cells (no point at the centre of a symmetric range)."""
    n = max(2, 2*int(round((_b - _a)/_h/2.)))
    return [_a + (k + 0.5)*(_b - _a)/n for k in range(n)]

def xsec_plane(_grp, _fix, _axH, _axV, _full):
    """Field B and magnetization mu0*M = B - mu0*H on a plane grid. _fix = {'y': y0} (or x0, z0) fixes the third coordinate;
    _axH, _axV = (name, coords, symmetric): horizontal and vertical axes. Symmetric x or z axes are evaluated on the
    positive half only and completed with the mirror parities of the structure (unless _full)."""
    import numpy as np
    (nh, ch, sh), (nv, cv, sv) = _axH, _axV
    ch = np.array(ch); cv = np.array(cv)
    zok = _COMP['zsym'] #repelling compensation arrays (version l) break the z parity of the field
    useH = sh and (not _full) and nh in XSEC_PAR and (nh != 'z' or zok); useV = sv and (not _full) and nv in XSEC_PAR and (nv != 'z' or zok)
    hh = ch[ch > 0] if useH else ch
    vv = cv[cv > 0] if useV else cv
    pts = []
    for a in hh:
        for b in vv:
            q = dict(_fix); q[nh] = float(a); q[nv] = float(b); pts.append([q['x'], q['y'], q['z']])
    t0 = time.time()
    F = np.array(pfld(_grp, 'bxbybzhxhyhz', pts)).reshape(len(hh), len(vv), 6)
    B = F[:, :, :3]; M = F[:, :, :3] - F[:, :, 3:]
    def mirror(A, ax, name):
        return np.concatenate([np.flip(A, axis=ax)*np.array(XSEC_PAR[name]), A], axis=ax)
    if(useH): B = mirror(B, 0, nh); M = mirror(M, 0, nh)
    if(useV): B = mirror(B, 1, nv); M = mirror(M, 1, nv)
    return {'h':ch.tolist(), 'v':cv.tolist(), 'hName':nh, 'vName':nv, 'fix':dict(_fix), 'B':B, 'M':M,
            'nEval':len(pts), 'time':time.time() - t0}

def xsec_analysis(_grp, _p, _info, _gap, _args):
    """Cross-sectional maps of the relaxed structure (--xsec): planes --xsec-planes, grid step --xsec-step (or auto)."""
    lim = as_list(rad.ObjGeoLim(_grp)) #xmin, xmax, ymin, ymax, zmin, zmax of the whole structure (symmetries included)
    per = _p['per']; mg = _args.xsec_margin
    Rx = max(abs(lim[0]), abs(lim[1])) + mg; Rz = max(abs(lim[4]), abs(lim[5])) + mg
    h = _args.xsec_step if _args.xsec_step > 0 else 2.*max(Rx, Rz)/_args.xsec_n
    xs = xsec_axis_sym(Rx, h); zs = xsec_axis_sym(Rz, h)
    yC = list(_args.xsec_yrange) if _args.xsec_yrange else [-_args.xsec_yper*per, _args.xsec_yper*per]
    yE = [lim[3] - 1.5*per, lim[3] + max(per, 3.*_gap)]
    x0 = xsec_off(_args.xsec_x); y0 = xsec_off(_args.xsec_y); z0 = xsec_off(_args.xsec_z)
    full = _args.xsec_full
    out = {'step':h, 'lim':lim, 'planes':{}}
    for k in _args.xsec_planes:
        if(k == 'xz'): P = xsec_plane(_grp, {'y':y0}, ('x', xs, True), ('z', zs, True), full)
        elif(k == 'yz'): P = xsec_plane(_grp, {'x':x0}, ('y', xsec_axis(yC[0], yC[1], h), False), ('z', zs, True), full)
        elif(k == 'yzend'): P = xsec_plane(_grp, {'x':x0}, ('y', xsec_axis(yE[0], yE[1], h), False), ('z', zs, True), full)
        else: P = xsec_plane(_grp, {'z':z0}, ('y', xsec_axis(yC[0], yC[1], h), False), ('x', xs, True), full)
        out['planes'][k] = P
    return out

def xsec_stats(_P):
    """Max |B| in the air (outside the material) and in the material (|mu0*M| > 0.02 T) of one plane."""
    import numpy as np
    Bm = np.linalg.norm(_P['B'], axis=2); mat = np.linalg.norm(_P['M'], axis=2) > 0.02
    return (float(Bm[~mat].max()) if (~mat).any() else float('nan')), (float(Bm[mat].max()) if mat.any() else float('nan'))

def save_xsec(_out, _res):
    """PREFIX_xsec_<case>_<plane>.csv: grid points, B and mu0*M [T]."""
    import csv
    import numpy as np
    files = []
    for r in _res:
        if('xsec' not in r): continue
        for k, P in r['xsec']['planes'].items():
            fn = '%s_xsec_%s_%s.csv' % (_out, r['case']['tag'], k)
            with open(fn, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['x_mm', 'y_mm', 'z_mm', 'Bx_T', 'By_T', 'Bz_T', 'Bmod_T', 'mu0Mx_T', 'mu0My_T', 'mu0Mz_T'])
                for i, a in enumerate(P['h']):
                    for j, b in enumerate(P['v']):
                        q = dict(P['fix']); q[P['hName']] = a; q[P['vName']] = b
                        B = P['B'][i, j]; M = P['M'][i, j]
                        w.writerow(['%.5g' % q['x'], '%.5g' % q['y'], '%.5g' % q['z']] + ['%.6g' % v for v in B] +
                                   ['%.6g' % float(np.linalg.norm(B))] + ['%.6g' % v for v in M])
            files.append(fn)
    return files

XSEC_CMAPS = ('sequential (|B|): viridis, plasma, inferno, magma, cividis, turbo, jet, Greys; '
              'diverging (Bx, By, Bz): RdBu_r, coolwarm, bwr, seismic, PuOr_r, Spectral_r (any Matplotlib colormap name)')

def xsec_cmap(_name):
    """Matplotlib colormap by name, with a readable error listing common choices."""
    import matplotlib
    try: return matplotlib.colormaps[_name]
    except Exception: raise SystemExit('unknown colormap "%s"; e.g. %s' % (_name, XSEC_CMAPS))

COLOR_WORDS = {'k':'black', 'w':'white', 'r':'red', 'b':'blue', 'g':'green', 'y':'yellow', 'c':'cyan', 'm':'magenta'}
def color_word(_c):
    """Readable name of a Matplotlib colour code for the figure legend line."""
    c = str(_c); return COLOR_WORDS.get(c, c[4:] if c.startswith('tab:') else c)

def xsec_ranges(_planes, _comps, _args):
    """Colour range (vmin, vmax) per plane and component: auto (99.5th percentile per panel), shared (same range for a
    component in all planes of a case) or a fixed value V (|B|: 0..V, components: -V..V) [T]."""
    import numpy as np
    def comp(P, c):
        B = np.asarray(P['B']); return np.linalg.norm(B, axis=2) if c == 'b' else B[:, :, 'xyz'.index(c[1])]
    vm = {}
    for k, P in _planes.items():
        for c in _comps: vm[(k, c)] = max(float(np.percentile(np.abs(comp(P, c)), 99.5)), 1.e-6)
    cr = str(_args.xsec_crange)
    if(cr == 'shared'):
        for c in _comps:
            m = max(vm[(k, c)] for k in _planes)
            for k in _planes: vm[(k, c)] = m
    elif(cr != 'auto'):
        try: v = float(cr)
        except ValueError: raise SystemExit('--xsec-crange must be auto, shared or a value in T (got %s)' % cr)
        for key in vm: vm[key] = v
    return {key:((0. if key[1] == 'b' else -v), v) for key, v in vm.items()}, comp

def xsec_norm(_c, _vmin, _vmax, _cmap, _args):
    """Colour normalization: linear, logarithmic (|B|) / symmetric-log (components), optionally in N discrete levels."""
    import numpy as np
    import matplotlib.colors as mc
    if(_args.xsec_cscale == 'log'):
        if(_c == 'b'): return mc.LogNorm(vmin=max(_vmax*_args.xsec_log_decades, 1.e-9), vmax=_vmax)
        return mc.SymLogNorm(linthresh=max(_vmax*_args.xsec_log_decades, 1.e-9), vmin=_vmin, vmax=_vmax, base=10)
    if(_args.xsec_clevels > 0): return mc.BoundaryNorm(np.linspace(_vmin, _vmax, int(_args.xsec_clevels) + 1), ncolors=_cmap.N)
    return mc.Normalize(vmin=_vmin, vmax=_vmax)

def xsec_flux(_H, _V, _Bh, _Bv):
    """Flux function psi(h, v) of the in-plane field (version q): B_h = d psi/dv, B_v = -d psi/dh, i.e. psi is the
    out-of-plane component of the vector potential for a 2D field. In a section of a 3D structure the in-plane field is not
    exactly divergence-free, so psi is the least-squares fit of these two relations on the grid (sparse LSQR).
    _Bh, _Bv indexed [h, v]. Contours of psi at equal steps are field lines whose spacing is inversely proportional to |B|."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import lsqr
    nh, nv = len(_H), len(_V); idx = np.arange(nh*nv).reshape(nh, nv)
    dh = np.diff(_H)[:, None]; dv = np.diff(_V)[None, :]
    rows, cols, vals, rhs = [], [], [], []; k = 0
    #d psi/dv = B_h between (i, j) and (i, j+1)
    i0 = idx[:, :-1].ravel(); i1 = idx[:, 1:].ravel(); w = (1./np.broadcast_to(dv, (nh, nv - 1))).ravel(); n = len(i0)
    rows += [np.arange(n), np.arange(n)]; cols += [i1, i0]; vals += [w, -w]; rhs.append(0.5*(_Bh[:, :-1] + _Bh[:, 1:]).ravel()); k += n
    #d psi/dh = -B_v between (i, j) and (i+1, j)
    i0 = idx[:-1, :].ravel(); i1 = idx[1:, :].ravel(); w = (1./np.broadcast_to(dh, (nh - 1, nv))).ravel(); m = len(i0)
    rows += [k + np.arange(m), k + np.arange(m)]; cols += [i1, i0]; vals += [w, -w]; rhs.append(-0.5*(_Bv[:-1, :] + _Bv[1:, :]).ravel()); k += m
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(k, nh*nv)).tocsr()
    psi = lsqr(A, np.concatenate(rhs), atol=1.e-10, btol=1.e-10, iter_lim=20*nh*nv)[0].reshape(nh, nv)
    return psi - 0.5*(psi.max() + psi.min()) #gauge: symmetric about 0 (negative values dashed)

def xsec_opt(_args, _name, _c):
    """Overlay option _name for a panel of component _c: the -comp variant (version q) applies to Bx/By/Bz panels if set."""
    v = getattr(_args, _name + '_comp', None)
    return v if (_c != 'b' and v is not None) else getattr(_args, _name)

def xsec_overlays(_a, _P, _args, _first, _c='b'):
    """Material outline, field lines (streamlines or flux contours), field arrows and magnetization arrows on one panel."""
    import numpy as np
    H = np.array(_P['h']); V = np.array(_P['v']); B = np.asarray(_P['B']); M = np.asarray(_P['M'])
    ih = 'xyz'.index(_P['hName']); iv = 'xyz'.index(_P['vName'])
    o = lambda n: xsec_opt(_args, n, _c)
    mat = np.linalg.norm(M, axis=2) > _args.xsec_outline_m
    if(o('xsec_outline_width') > 0 and mat.any() and (~mat).any()):
        _a.contour(H, V, mat.T.astype(float), levels=[0.5], colors=o('xsec_outline_color'), linewidths=o('xsec_outline_width'),
                   alpha=_args.xsec_outline_alpha)
    on = (_c in _args.xsec_overlay_on) if _args.xsec_overlay_on else (_first or _args.xsec_overlay == 'all')
    if(not on): return
    dH = abs(H[1] - H[0]) if len(H) > 1 else 1.; dV = abs(V[1] - V[0]) if len(V) > 1 else 1.
    def arrows(Ah, Av, sel, step, scale, mode):
        L = np.hypot(Ah, Av)
        if(not sel.any()): return
        if(mode == 'dir'): Ah = np.where(L > 0, Ah/np.maximum(L, 1.e-30), 0.); Av = np.where(L > 0, Av/np.maximum(L, 1.e-30), 0.); L = np.hypot(Ah, Av)
        return float(L[sel].max())/(scale*step), Ah, Av
    Hr = np.linspace(H[0], H[-1], len(H)); Vr = np.linspace(V[0], V[-1], len(V)) #exactly even spacing
    #field lines: streamlines (p) or contours of the flux function (q)
    if(not _args.xsec_no_lines):
        Bh = B[:, :, ih]; Bv = B[:, :, iv]
        if(_args.xsec_line_style == 'flux'):
            try:
                psi = xsec_flux(Hr, Vr, Bh, Bv); n = max(2, int(_args.xsec_flux_levels))
                lev = np.linspace(psi.min(), psi.max(), n + 2)[1:-1]
                cs = _a.contour(Hr, Vr, psi.T, levels=lev, colors=o('xsec_line_color'), linewidths=o('xsec_line_width'), zorder=3)
                cs.set_linestyles(['dashed' if (_args.xsec_flux_negative == 'dashed' and lv < 0) else 'solid' for lv in cs.levels])
            except Exception as e: print('Note: no flux lines on a %s panel (%s)' % (_P['hName'] + _P['vName'], str(e)[:80]))
        else:
            S = np.hypot(Bh, Bv).T; Smax = max(float(S.max()), 1.e-12)
            lw = o('xsec_line_width'); col = o('xsec_line_color'); kw = {}
            if(_args.xsec_line_strength in ('width', 'both')): lw = o('xsec_line_width')*(0.3 + 1.7*S/Smax)
            if(_args.xsec_line_strength in ('color', 'both')): col = S; kw['cmap'] = xsec_cmap(_args.xsec_line_cmap)
            try: _a.streamplot(Hr, Vr, Bh.T, Bv.T, color=col, linewidth=lw, density=_args.xsec_line_density, arrowsize=_args.xsec_line_arrow, **kw)
            except Exception as e: print('Note: no field lines on a %s panel (%s)' % (_P['hName'] + _P['vName'], str(e)[:80]))
    #field arrows (in-plane B)
    if(_args.xsec_b_arrows):
        stp = _args.xsec_b_step if _args.xsec_b_step > 0 else max(H[-1] - H[0], V[-1] - V[0])/24.
        sH = max(1, int(round(stp/dH))); sV = max(1, int(round(stp/dV)))
        Hs, Vs = np.meshgrid(H[::sH], V[::sV], indexing='ij'); Bh = B[::sH, ::sV, ih]; Bv = B[::sH, ::sV, iv]
        sel = np.hypot(Bh, Bv) > _args.xsec_b_min
        r = arrows(Bh, Bv, sel, min(sH*dH, sV*dV), _args.xsec_b_scale, _args.xsec_b_mode)
        if(r):
            sc, Bh, Bv = r; wb = o('xsec_b_width')
            _a.quiver(Hs[sel], Vs[sel], Bh[sel], Bv[sel], color=o('xsec_b_color'), angles='xy', scale_units='xy', scale=sc, units='inches',
                      width=wb/72., headwidth=_args.xsec_b_head, headlength=1.2*_args.xsec_b_head, headaxislength=1.1*_args.xsec_b_head, zorder=4)
    #magnetization arrows (in-plane mu0*M inside the material)
    if((not _args.xsec_no_arrows) and mat.any()):
        if(_args.xsec_m_step > 0): sH = max(1, int(round(_args.xsec_m_step/dH))); sV = max(1, int(round(_args.xsec_m_step/dV)))
        else: sH = max(1, len(H)//22); sV = max(1, len(V)//14) #as in version h-o
        Hs, Vs = np.meshgrid(H[::sH], V[::sV], indexing='ij'); Mh = M[::sH, ::sV, ih]; Mv = M[::sH, ::sV, iv]
        sel = mat[::sH, ::sV] & (np.hypot(Mh, Mv) > _args.xsec_m_min)
        r = arrows(Mh, Mv, sel, min(sH*dH, sV*dV), _args.xsec_m_scale, _args.xsec_m_mode)
        if(r):
            sc, Mh, Mv = r; wm = o('xsec_m_width')
            _a.quiver(Hs[sel], Vs[sel], Mh[sel], Mv[sel], color=o('xsec_m_color'), angles='xy', scale_units='xy', scale=sc, units='inches',
                      width=wm/72., headwidth=_args.xsec_m_head, headlength=1.2*_args.xsec_m_head, headaxislength=1.1*_args.xsec_m_head, zorder=5)

def xsec_title_lines(_r, _X, _args, _title, _width):
    """Figure title: case and grid step, then the legend of the overlays, wrapped to the figure width _width [in]."""
    import textwrap
    cw = color_word; leg = []
    if(_args.xsec_outline_width > 0): leg.append('%s: material outline (|mu0 M| > %g T)' % (cw(_args.xsec_outline_color), _args.xsec_outline_m))
    if(not _args.xsec_no_lines and _args.xsec_line_style == 'flux'):
        leg.append('%s: flux lines (%d equal steps of the flux function%s)' % (cw(_args.xsec_line_color), _args.xsec_flux_levels, ', dashed where negative' if _args.xsec_flux_negative == 'dashed' else ''))
    elif(not _args.xsec_no_lines):
        leg.append('%s: field lines%s' % ('coloured' if _args.xsec_line_strength in ('color', 'both') else cw(_args.xsec_line_color), ' (width ~ |B|)' if _args.xsec_line_strength in ('width', 'both') else ''))
    if(_args.xsec_b_arrows): leg.append('%s: field arrows' % cw(_args.xsec_b_color))
    if(not _args.xsec_no_arrows): leg.append('%s: magnetization' % cw(_args.xsec_m_color))
    cmp_ = [('lines', _args.xsec_line_color_comp), ('field arrows', _args.xsec_b_color_comp), ('magnetization', _args.xsec_m_color_comp), ('outline', _args.xsec_outline_color_comp)]
    cmp_ = ['%s %s' % (cw(v), n) for n, v in cmp_ if v is not None]
    if(cmp_): leg.append('on Bx/By/Bz panels: ' + ', '.join(cmp_))
    gtxt = (' (gap %g mm)' % _r['gap']) if _r.get('gap') is not None else ''
    head = '%s, %s%s; grid step %.3g mm' % (_title, _r['case']['tag'], gtxt, _X['step'])
    nch = max(30, int(_width*72./(0.56*_args.xsec_fontsize))) #characters per line for this figure width
    return textwrap.wrap(head, nch) + (textwrap.wrap(', '.join(leg), nch) if leg else [])

def xsec_layout(_rows, _cols, _aspect, _args, _titleLines=2):
    """Panel and colorbar positions in inches. _aspect[r][c] = height/width of the panel (equal axes).
    planes-rows: all panels _args.xsec_panel_size wide; comps-rows: all panels _args.xsec_panel_size high."""
    fs = _args.xsec_fontsize/9.
    ylab = 0.62*fs; xlab = 0.48*fs; ttl = 0.30*fs if _args.xsec_panel_titles else 0.08 #room for axis labels and panel titles
    cbw = _args.xsec_cbar_width; cbp = 0.07; cbl = 0.78*fs                            #colorbar width, pad, tick labels + label
    S = _args.xsec_panel_size
    W = [[S if _args.xsec_arrange == 'planes-rows' else S/_aspect[r][c] for c in range(_cols)] for r in range(_rows)]
    Hh = [[W[r][c]*_aspect[r][c] for c in range(_cols)] for r in range(_rows)]
    colW = [max(W[r][c] for r in range(_rows)) for c in range(_cols)]; rowH = [max(Hh[r][c] for c in range(_cols)) for r in range(_rows)]
    mL, mR, mB, mT = _args.xsec_margins
    sup = ((0.2*_titleLines + 0.15)*fs if (_args.xsec_title and _titleLines) else 0.1)
    cellW = [ylab + w + cbp + cbw + cbl for w in colW]; cellH = [ttl + h + xlab for h in rowH]
    Wtot = mL + sum(cellW) + _args.xsec_hgap*(_cols - 1) + mR + 0.1
    Htot = mT + sup + sum(cellH) + _args.xsec_vgap*(_rows - 1) + mB + 0.1
    pos = {}
    y = Htot - mT - sup
    for r in range(_rows):
        y -= cellH[r]; x = mL
        for c in range(_cols):
            w, h = W[r][c], Hh[r][c]
            x0 = x + ylab; y0 = y + xlab + (rowH[r] - h) #panels of a row aligned at the top
            pos[(r, c)] = ([x0/Wtot, y0/Htot, w/Wtot, h/Htot], [(x0 + w + cbp)/Wtot, y0/Htot, cbw/Wtot, h/Htot])
            x += cellW[c] + _args.xsec_hgap
        y -= _args.xsec_vgap
    return Wtot, Htot, pos

def plot_xsec(_out, _res, _args, _title):
    """PREFIX_xsec_<case>.<fmt>: one row per plane and one column per component (--xsec-arrange planes-rows) or the
    transpose (comps-rows). Version p: layout in inches (panel size, gaps, margins, colorbars of panel height), colour
    maps and ranges, field lines / field arrows / magnetization arrows with their own size, width, colour and density."""
    import numpy as np
    import matplotlib
    if(_args.no_plot): matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    files = []
    cmS = xsec_cmap(_args.xsec_cmap); cmD = xsec_cmap(_args.xsec_cmap_comp)
    for r in _res:
        if('xsec' not in r): continue
        X = r['xsec']; planes = [k for k in _args.xsec_planes if k in X['planes']]; comps = list(_args.xsec_comp)
        if(not planes): continue
        rng, compF = xsec_ranges({k:X['planes'][k] for k in planes}, comps, _args)
        asp = {k:min(4., max(0.12, (X['planes'][k]['v'][-1] - X['planes'][k]['v'][0])/max(X['planes'][k]['h'][-1] - X['planes'][k]['h'][0], 1.e-9))) for k in planes}
        prow = (_args.xsec_arrange == 'planes-rows')
        nR, nC = (len(planes), len(comps)) if prow else (len(comps), len(planes))
        cell = lambda i, j: (planes[i], comps[j]) if prow else (planes[j], comps[i])
        aspRC = [[asp[cell(i, j)[0]] for j in range(nC)] for i in range(nR)]
        tlines = xsec_title_lines(r, X, _args, _title, xsec_layout(nR, nC, aspRC, _args)[0]) if _args.xsec_title else []
        Wt, Ht, pos = xsec_layout(nR, nC, aspRC, _args, len(tlines))
        plt.rcParams.update({'font.size':_args.xsec_fontsize})
        fig = plt.figure(figsize=(Wt, Ht))
        for i in range(nR):
            for j in range(nC):
                k, c = cell(i, j); P = X['planes'][k]
                H = np.array(P['h']); V = np.array(P['v'])
                axp, cbp = pos[(i, j)]; a = fig.add_axes(axp); cax = fig.add_axes(cbp)
                F = compF(P, c); vmin, vmax = rng[(k, c)]; cm = cmS if c == 'b' else cmD
                im = a.pcolormesh(H, V, F.T, shading=_args.xsec_shading, cmap=cm, norm=xsec_norm(c, vmin, vmax, cm, _args), rasterized=True)
                lab = (_args.xsec_cbar_label if c == 'b' else _args.xsec_cbar_label_comp) or (XSEC_COMP[c] + ' [T]')
                fig.colorbar(im, cax=cax, label=lab.replace('{comp}', XSEC_COMP[c]))
                xsec_overlays(a, P, _args, (j == 0) if prow else (i == 0), c)
                if(P['hName'] == 'y'): a.axhline(0., color='0.6', lw=0.6, ls=':') #beam axis
                else: a.plot([0], [0], marker='+', color='0.6', ms=8)
                a.set_xlim(H[0], H[-1]); a.set_ylim(V[0], V[-1]); a.set_aspect('auto') #exact aspect from the layout
                a.set_xlabel(P['hName'] + ' [mm]'); a.set_ylabel(P['vName'] + ' [mm]')
                if(_args.xsec_panel_titles):
                    fixName = list(P['fix'].keys())[0]; fixVal = P['fix'][fixName]
                    a.set_title('%s, %s = %.3g mm: %s' % (XSEC_PLANES[k], fixName, round(fixVal, 2) if abs(fixVal) > 0.01 else 0., XSEC_COMP[c]),
                                fontsize=_args.xsec_fontsize)
        if(tlines): fig.suptitle('\n'.join(tlines), fontsize=_args.xsec_fontsize, y=1. - 0.08/Ht)
        fn = '%s_xsec_%s.%s' % (_out, r['case']['tag'], _args.xsec_format); fig.savefig(fn, dpi=_args.xsec_dpi); files.append(fn)
        if(_args.no_plot): plt.close(fig)
    return files

def replot_xsec(_args):
    """--xsec-replot PREFIX: redraw PREFIX_xsec_<case>.<fmt> from the saved PREFIX_xsec_<case>_<plane>.csv files with the
    current plot options, without building or relaxing any model (version p)."""
    import csv, glob, re
    import numpy as np
    pre = _args.xsec_replot
    fixOf = {'xz':('y', 'x', 'z'), 'yz':('x', 'y', 'z'), 'yzend':('x', 'y', 'z'), 'xy':('z', 'y', 'x')}
    cases = {}
    for fn in sorted(glob.glob(glob.escape(pre) + '_xsec_*_*.csv')):
        m = re.match(re.escape(pre) + r'_xsec_(.+)_(xz|yz|yzend|xy)\.csv$', fn)
        if(not m): continue
        tag, k = m.group(1), m.group(2); fx, hN, vN = fixOf[k]
        rows = list(csv.reader(open(fn)))[1:]
        A = np.array([[float(v) for v in q] for q in rows])
        col = {'x':0, 'y':1, 'z':2}
        h = np.unique(A[:, col[hN]]); v = np.unique(A[:, col[vN]])
        if(len(h)*len(v) != len(A)): raise SystemExit('%s: not a regular grid' % fn)
        B = A[:, 3:6].reshape(len(h), len(v), 3); M = A[:, 7:10].reshape(len(h), len(v), 3)
        P = {'h':h.tolist(), 'v':v.tolist(), 'hName':hN, 'vName':vN, 'fix':{fx:float(A[0, col[fx]])}, 'B':B, 'M':M}
        g = re.match(r'g([0-9.]+)$', tag)
        c = cases.setdefault(tag, {'case':{'tag':tag}, 'gap':float(g.group(1)) if g else None, 'xsec':{'planes':{}, 'step':float(abs(h[1] - h[0])) if len(h) > 1 else 0.}})
        c['xsec']['planes'][k] = P
    if(not cases): raise SystemExit('--xsec-replot: no files %s_xsec_<case>_<plane>.csv found' % pre)
    found = sorted(set(k for c in cases.values() for k in c['xsec']['planes']))
    if(not any(k in found for k in _args.xsec_planes)): _args.xsec_planes = found
    out = _args.out if _args.out else pre
    files = plot_xsec(out, list(cases.values()), _args, os.path.basename(pre))
    print('Replotted from %s_xsec_*.csv: %s' % (pre, ', '.join(files)))
    if(not _args.no_plot):
        import matplotlib.pyplot as plt; plt.show()

#*********************************3D Field Distribution (version j)
def f3d_box(_lim, _p, _gap, _args):
    """Half-widths in x and z and the y range of the 3D grid."""
    per = _p['per']; mg = _args.f3d_margin
    if(_args.f3d_box): Rx, Rz = float(_args.f3d_box[0]), float(_args.f3d_box[1])
    else: Rx = max(abs(_lim[0]), abs(_lim[1])) + mg; Rz = max(abs(_lim[4]), abs(_lim[5])) + mg
    ext = max(per, 3.*_gap)
    if(_args.f3d_yrange): yr = [float(_args.f3d_yrange[0]), float(_args.f3d_yrange[1])]
    elif(_args.f3d_region == 'end'): yr = [_lim[3] - 1.5*per, _lim[3] + ext]
    elif(_args.f3d_region == 'all'): yr = [_lim[2] - ext, _lim[3] + ext]
    else: yr = [-_args.f3d_yper*per, _args.f3d_yper*per]
    return Rx, Rz, yr

def field3d_analysis(_grp, _p, _info, _gap, _args):
    """B and mu0*M = B - mu0*H on a uniform, cell-centred 3D grid (x and z mirrored with the field parities unless
    --f3d-full), plus the geometry polygons (rad.ObjDrwVTK, symmetry copies included) for the overlay."""
    import numpy as np
    lim = as_list(rad.ObjGeoLim(_grp))
    Rx, Rz, yr = f3d_box(lim, _p, _gap, _args)
    h = _args.f3d_step if _args.f3d_step > 0 else 2.*max(Rx, Rz)/_args.f3d_n
    xs = np.array(xsec_axis_sym(Rx, h)); zs = np.array(xsec_axis_sym(Rz, h)); ys = np.array(xsec_axis(yr[0], yr[1], h))
    full = _args.f3d_full
    zfull = full or (not _COMP['zsym']) #repelling compensation arrays (version l): no z mirror
    xh = xs if full else xs[xs > 0]; zh = zs if zfull else zs[zs > 0]
    X, Y, Z = np.meshgrid(xh, ys, zh, indexing='ij')
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    t0 = time.time(); F = []
    for k in range(0, len(pts), 200000): #blocks keep the Python lists small; each block is shared within a group (pfld)
        F.append(np.array(pfld(_grp, 'bxbybzhxhyhz', pts[k:k + 200000].tolist())).reshape(-1, 6))
    F = np.concatenate(F).reshape(len(xh), len(ys), len(zh), 6)
    B = F[..., :3]; M = F[..., :3] - F[..., 3:]
    def mirror(A, ax, name): return np.concatenate([np.flip(A, axis=ax)*np.array(XSEC_PAR[name]), A], axis=ax)
    if(not full): B = mirror(B, 0, 'x'); M = mirror(M, 0, 'x')
    if(not zfull): B = mirror(B, 2, 'z'); M = mirror(M, 2, 'z')
    geo = rad.ObjDrwVTK(_grp, 'Axes->False')['polygons']
    return {'x':xs, 'y':ys, 'z':zs, 'B':B.astype(np.float32), 'M':M.astype(np.float32), 'step':h, 'nEval':len(pts),
            'time':time.time() - t0, 'lim':lim,
            'geo':{'vertices':np.array(geo['vertices'], dtype=np.float32), 'lengths':np.array(geo['lengths'], dtype=np.int32),
                   'colors':np.array(geo['colors'], dtype=np.float32)}}

def f3d_point_arrays(_F):
    """Point arrays in VTK order (x fastest, then y, then z)."""
    import numpy as np
    vec = lambda A: np.ascontiguousarray(A.transpose(2, 1, 0, 3).reshape(-1, 3))
    B = vec(_F['B']); M = vec(_F['M'])
    Bm = np.linalg.norm(B, axis=1); Mm = np.linalg.norm(M, axis=1)
    return [('B', B), ('mu0M', M), ('Bmod', Bm), ('Bx', B[:, 0].copy()), ('By', B[:, 1].copy()), ('Bz', B[:, 2].copy()),
            ('material', (Mm > 0.02).astype(np.float32))]

def f3d_spacing(_F):
    a = lambda v: float(v[1] - v[0]) if len(v) > 1 else 1.
    return [a(_F['x']), a(_F['y']), a(_F['z'])], [float(_F['x'][0]), float(_F['y'][0]), float(_F['z'][0])]

def write_vtk_field(_fn, _F, _title):
    """Legacy VTK, STRUCTURED_POINTS, binary (big-endian float32): read by ParaView, VisIt, pyvista (macOS, Windows, Linux)."""
    import numpy as np
    dims = [len(_F['x']), len(_F['y']), len(_F['z'])]; sp, org = f3d_spacing(_F)
    with open(_fn, 'wb') as f:
        hdr = ('# vtk DataFile Version 3.0\n%s\nBINARY\nDATASET STRUCTURED_POINTS\nDIMENSIONS %d %d %d\nORIGIN %.9g %.9g %.9g\n'
               'SPACING %.9g %.9g %.9g\nPOINT_DATA %d\n' % ((_title[:250],) + tuple(dims) + tuple(org) + tuple(sp) + (dims[0]*dims[1]*dims[2],)))
        f.write(hdr.encode('ascii'))
        for name, A in f3d_point_arrays(_F):
            if(A.ndim == 2): f.write(('VECTORS %s float\n' % name).encode('ascii'))
            else: f.write(('SCALARS %s float 1\nLOOKUP_TABLE default\n' % name).encode('ascii'))
            f.write(np.asarray(A, dtype='>f4').tobytes()); f.write(b'\n')

def write_vti_field(_fn, _F):
    """VTK XML ImageData (.vti), appended raw little-endian data (ParaView's native format)."""
    import numpy as np
    dims = [len(_F['x']), len(_F['y']), len(_F['z'])]; sp, org = f3d_spacing(_F)
    arrs = f3d_point_arrays(_F); off = 0; heads = []; blobs = []
    for name, A in arrs:
        b = np.asarray(A, dtype='<f4').tobytes(); nc = 3 if A.ndim == 2 else 1
        heads.append('<DataArray type="Float32" Name="%s" NumberOfComponents="%d" format="appended" offset="%d"/>' % (name, nc, off))
        blobs.append(np.uint32(len(b)).tobytes() + b); off += 4 + len(b)
    ext = '0 %d 0 %d 0 %d' % (dims[0] - 1, dims[1] - 1, dims[2] - 1)
    with open(_fn, 'wb') as f:
        f.write(('<?xml version="1.0"?>\n<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt32">\n'
                 '<ImageData WholeExtent="%s" Origin="%.9g %.9g %.9g" Spacing="%.9g %.9g %.9g">\n<Piece Extent="%s">\n'
                 '<PointData Scalars="Bmod" Vectors="B">\n%s\n</PointData>\n</Piece>\n</ImageData>\n<AppendedData encoding="raw">\n_'
                 % ((ext,) + tuple(org) + tuple(sp) + (ext, '\n'.join(heads)))).encode('ascii'))
        for b in blobs: f.write(b)
        f.write(b'\n</AppendedData>\n</VTKFile>\n')

def write_vtk_geometry(_fn, _geo):
    """Legacy VTK POLYDATA (ASCII) of the Radia geometry with the Radia colours (grey where none is set)."""
    import numpy as np
    v = np.asarray(_geo['vertices']).reshape(-1, 3); L = np.asarray(_geo['lengths'])
    c = np.asarray(_geo['colors']).reshape(-1, 3) if len(_geo['colors']) else np.zeros((len(L), 3)) - 1.
    c = np.where(c < 0, 0.7, c)
    with open(_fn, 'w') as f:
        f.write('# vtk DataFile Version 3.0\nRadia geometry\nASCII\nDATASET POLYDATA\nPOINTS %d float\n' % len(v))
        np.savetxt(f, v, fmt='%.5g')
        f.write('POLYGONS %d %d\n' % (len(L), len(L) + int(L.sum())))
        k = 0
        for n in L: f.write(' '.join([str(int(n))] + [str(k + i) for i in range(int(n))]) + '\n'); k += int(n)
        f.write('CELL_DATA %d\nCOLOR_SCALARS Radia_colours 3\n' % len(L)); np.savetxt(f, c[:len(L)], fmt='%.4g')

def f3d_arrow_params(_F, _args):
    """Arrow sampling and size, shared by the pyvista view and the ParaView script: every k-th grid point in x, y and z,
    length = factor*|B| with the 99.5th-percentile |B| drawn at 0.9 of the arrow spacing (x --f3d-arrow-scale)."""
    import numpy as np
    dims = [len(_F['x']), len(_F['y']), len(_F['z'])]; sp, org = f3d_spacing(_F)
    k = int(_args.f3d_arrow_step) if _args.f3d_arrow_step > 0 else max(1, int(round(max(dims)/18.)))
    Bref = float(np.percentile(np.linalg.norm(_F['B'], axis=3), 99.5)) or 1.
    factor = _args.f3d_arrow_scale*0.9*k*min(sp)/Bref
    return k, factor, Bref

def f3d_scene(_pl, _vti, _geo, _F, _title, _args):
    """pyvista scene: semi-transparent geometry and arrows of B on a sub-sampled grid (direction of B, length and colour ~ |B|)."""
    import pyvista as pv
    grid = pv.read(_vti)
    k, factor, Bref = f3d_arrow_params(_F, _args)
    if(_geo is not None): #geometry clipped to the field box (the _geometry.vtk file keeps the whole structure)
        gm = pv.read(_geo)
        try: gm = gm.clip_box(list(grid.bounds), invert=False)
        except Exception: pass
        if(gm.n_cells > 0): _pl.add_mesh(gm, scalars='Radia_colours', rgb=True, opacity=_args.f3d_geo_opacity, show_edges=False)
    d = grid.dimensions
    sub = grid.extract_subset((0, d[0] - 1, 0, d[1] - 1, 0, d[2] - 1), rate=(k, k, k))
    sub.set_active_vectors('B')
    arrows = sub.glyph(orient='B', scale='Bmod', factor=factor, geom=pv.Arrow(tip_length=0.3, tip_radius=0.15, shaft_radius=0.05))
    _pl.add_mesh(arrows, scalars='Bmod', cmap='viridis', clim=[0., Bref],
                 scalar_bar_args={'title':'|B| [T]', 'vertical':True, 'position_x':0.88, 'position_y':0.2, 'height':0.6, 'width':0.05,
                                  'title_font_size':14, 'label_font_size':12, 'fmt':'%.2f'})
    _pl.add_mesh(grid.outline(), color='grey')
    _pl.add_axes(); _pl.show_grid(xtitle='x [mm]', ytitle='y [mm]', ztitle='z [mm]', font_size=9)
    _pl.add_text('%s\narrows: direction of B, length and colour ~ |B| (every %d grid points)' % (_title, k), font_size=9)
    _pl.view_isometric()

def write_paraview_script(_fn, _base, _F, _args, _title):
    """ParaView Python script that rebuilds the arrow view from the .vtk files (run it with pvpython, or in ParaView:
    View > Python Shell > Run Script). It also saves <base>_paraview.png."""
    import os
    k, factor, Bref = f3d_arrow_params(_F, _args)
    d = [len(_F['x']), len(_F['y']), len(_F['z'])]
    s = """# ParaView script written by the Radia field code (version j): %(title)s
# Run:  pvpython %(name)s          (or in ParaView: View > Python Shell > Run Script)
import os
from paraview.simple import *
here = os.path.dirname(os.path.abspath(__file__))
field = LegacyVTKReader(registrationName='field', FileNames=[os.path.join(here, '%(field)s')])
geom = LegacyVTKReader(registrationName='geometry', FileNames=[os.path.join(here, '%(geom)s')])
view = GetActiveViewOrCreate('RenderView')
view.ViewSize = [1400, 900]
view.OrientationAxesVisibility = 1
# geometry clipped to the field box (Radia colours, semi-transparent)
clip = Clip(registrationName='geometry in box', Input=geom)
clip.ClipType = 'Box'
clip.ClipType.Position = [%(x0).6g, %(y0).6g, %(z0).6g]
clip.ClipType.Length = [%(lx).6g, %(ly).6g, %(lz).6g]
clip.Invert = 1
gd = Show(clip, view)
ColorBy(gd, ('CELLS', 'Radia_colours'))
gd.MapScalars = 0
gd.Opacity = %(opac).3g
# box of the field grid
fd = Show(field, view)
fd.SetRepresentationType('Outline')
ColorBy(fd, None)
fd.AmbientColor = fd.DiffuseColor = [0.5, 0.5, 0.5]
# every k-th grid point in x, y and z, then arrows oriented along B and scaled by |B|
sub = ExtractSubset(registrationName='subset', Input=field)
sub.VOI = [0, %(nx1)d, 0, %(ny1)d, 0, %(nz1)d]
sub.SampleRateI = sub.SampleRateJ = sub.SampleRateK = %(k)d
gl = Glyph(registrationName='arrows', Input=sub, GlyphType='Arrow')
gl.OrientationArray = ['POINTS', 'B']
gl.ScaleArray = ['POINTS', 'Bmod']
gl.ScaleFactor = %(factor).6g
gl.GlyphMode = 'All Points'
gl.GlyphType.TipLength = 0.3
gl.GlyphType.TipRadius = 0.15
gl.GlyphType.ShaftRadius = 0.05
ad = Show(gl, view)
ColorBy(ad, ('POINTS', 'Bmod'))
lut = GetColorTransferFunction('Bmod')
for name_ in ['Viridis (matplotlib)', 'Viridis', 'viridis']:   # preset name differs between ParaView versions
    try:
        lut.ApplyPreset(name_, True); break
    except Exception: pass
lut.RescaleTransferFunction(0.0, %(bref).6g)
ad.SetScalarBarVisibility(view, True)
bar = GetScalarBar(lut, view)
bar.Title = '|B| [T]'
bar.ComponentTitle = ''
# axes grid with mm labels
fd.DataAxesGrid.GridAxesVisibility = 1
fd.DataAxesGrid.XTitle = 'x [mm]'
fd.DataAxesGrid.YTitle = 'y [mm]'
fd.DataAxesGrid.ZTitle = 'z [mm]'
# isometric view of the field box
view.ResetCamera(False)
cam = view.GetActiveCamera()
cam.SetFocalPoint(%(cx).6g, %(cy).6g, %(cz).6g)
cam.SetPosition(%(cx).6g + %(dist).6g, %(cy).6g - %(dist).6g, %(cz).6g + %(dist).6g)
cam.SetViewUp(0, 0, 1)
view.ResetCamera(False)   # fits the visible objects: field box, arrows and the clipped geometry
Render(view)
SaveScreenshot(os.path.join(here, '%(png)s'), view, ImageResolution=[1400, 900])
""" % {'title':_title, 'name':os.path.basename(_fn), 'field':os.path.basename(_base) + '.vtk', 'geom':os.path.basename(_base) + '_geometry.vtk',
       'nx1':d[0] - 1, 'ny1':d[1] - 1, 'nz1':d[2] - 1, 'k':k, 'factor':factor, 'bref':Bref,
       'cx':0.5*(_F['x'][0] + _F['x'][-1]), 'cy':0.5*(_F['y'][0] + _F['y'][-1]), 'cz':0.5*(_F['z'][0] + _F['z'][-1]),
       'opac':_args.f3d_geo_opacity, 'x0':_F['x'][0], 'y0':_F['y'][0], 'z0':_F['z'][0], 'lx':_F['x'][-1] - _F['x'][0], 'ly':_F['y'][-1] - _F['y'][0], 'lz':_F['z'][-1] - _F['z'][0],
       'dist':1.5*max(_F['x'][-1] - _F['x'][0], _F['y'][-1] - _F['y'][0], _F['z'][-1] - _F['z'][0]), 'png':os.path.basename(_base) + '_paraview.png'}
    with open(_fn, 'w') as f: f.write(s)

def save_field3d(_out, _res, _args):
    """Write the 3D field files of every case that has them; returns a list of (case tag, files)."""
    import numpy as np
    done = []
    for r in _res:
        if('field3d' not in r): continue
        F = r['field3d']; base = '%s_field3d_%s' % (_out, r['case']['tag']); files = []
        title = '%s undulator %s, gap %g mm: B and mu0*M [T], coordinates in mm' % (UND_TYPE, r['case']['tag'], r['gap'])
        if('vtk' in _args.f3d_format or not _args.f3d_no_paraview): write_vtk_field(base + '.vtk', F, title); files.append(base + '.vtk')
        if('vti' in _args.f3d_format or not _args.f3d_no_snapshot): write_vti_field(base + '.vti', F); files.append(base + '.vti')
        if('npz' in _args.f3d_format):
            np.savez_compressed(base + '.npz', x_mm=F['x'], y_mm=F['y'], z_mm=F['z'], B_T=F['B'], mu0M_T=F['M'], gap_mm=r['gap'], case=r['case']['tag'])
            files.append(base + '.npz')
        write_vtk_geometry(base + '_geometry.vtk', F['geo']); files.append(base + '_geometry.vtk')
        if(not _args.f3d_no_paraview): write_paraview_script(base + '_paraview.py', base, F, _args, title); files.append(base + '_paraview.py')
        if(not _args.f3d_no_snapshot):
            try:
                import pyvista as pv
                pl = pv.Plotter(off_screen=True, window_size=[1400, 900])
                f3d_scene(pl, base + '.vti', base + '_geometry.vtk', F, title, _args); pl.screenshot(base + '.png'); pl.close(); files.append(base + '.png')
            except Exception as e:
                print('3D snapshot skipped for %s (%s); open the .vtk/.vti files in ParaView or pyvista' % (r['case']['tag'], e))
        done.append((r['case']['tag'], files, base))
    return done

def show_field3d(_base, _F, _title, _args):
    """Interactive pyvista window of one case (closed by the user)."""
    try:
        import pyvista as pv
        pl = pv.Plotter(window_size=[1400, 900], title='3D field: ' + _title)
        f3d_scene(pl, _base + '.vti', _base + '_geometry.vtk', _F, _title, _args); pl.show()
    except Exception as e:
        print('Interactive 3D view skipped (%s)' % e)

#*********************************Force Compensation Arrays (version l)
#Two extra magnet arrays on each girder, beside the main arrays (|x| = main half-width + compXClear + compWidth/2), whose
#upper and lower parts REPEL each other (like poles facing) and so compensate the attraction of the main arrays.
#The upper compensation arrays are the anti-mirror (Radia TrfZerPerp in z: Mz reversed, My kept) of the lower ones; this also
#makes their vertical field exactly zero on the mid-plane (no Bz at the beam). 'attract' uses TrfZerPara (as the main arrays).
COMP_KEYS = {
    'compBr':        'force compensation: remanence of the compensation magnets [T]',
    'compPer':       'force compensation: period of the compensation arrays [mm] (0: the main period)',
    'compM':         'force compensation: magnets per period of the ppm-type arrays (integer >= 2)',
    'compGapOfs':    'force compensation: gap offset [mm] (compensation gap = main gap + compGapOfs)',
    'compWidth':     'force compensation: magnet width x [mm]',
    'compHeight':    'force compensation: magnet height z [mm]',
    'compXClear':    'force compensation: clearance in x between the main array edge and the compensation array [mm]',
    'compLength':    'force compensation: total length [mm] (0: the main array length; never longer)',
    'compPoleFrac':  'force compensation (hybrid type): pole thickness / half period',
    'compPoleHFrac': 'force compensation (hybrid type): pole height / magnet height',
    'compPoleWFrac': 'force compensation (hybrid type): pole width / magnet width',
    'compAir':       'force compensation: longitudinal air gap between blocks [mm]',
    'compEnd':       'force compensation (ppm type): 1 = end blocks shortened (inner face kept) to zero net moment per row (half length for M = 2; version s default), 0 = full end blocks (version r)',
    'compChMagXZ':   'force compensation: magnet chamfer in the XZ plane (both x edges) [mm] (-1: main chMagXZ)',
    'compChMagYZ':   'force compensation: magnet chamfer in the YZ plane [mm] (-1: main chMagYZ)',
    'compChMagYZrat':'force compensation: magnet YZ chamfer ratio longitudinal/vertical (-1: main chMagYZrat)',
    'compChPole':    'force compensation (hybrid type): pole tip chamfer in the YZ plane [mm] (-1: main chPole; 0: no tip)',
    'compChPoleXZ':  'force compensation (hybrid type): pole XZ bevel, gap side [mm] (-1: main chPoleXZ)',
    'compChPoleXZb': 'force compensation (hybrid type): pole XZ bevel, back [mm] (-1: main chPoleXZb)',
}
SCAN_KEYS.update(COMP_KEYS)
INT_KEYS.append('compM'); INT_KEYS.append('compEnd')
#Optimizable variables and bounds (None: set from the main structure / the gaps at run time)
COMP_BOUNDS = {'compBr':(0.3, 1.5), 'compGapOfs':(None, 30.), 'compWidth':(3., 100.), 'compHeight':(2., 60.), 'compPer':(None, None),
               'compXClear':(0.5, 50.), 'compLength':(None, None), 'compPoleFrac':(0.1, 0.7), 'compPoleHFrac':(0.3, 1.), 'compPoleWFrac':(0.3, 1.)}
#Pole material of the hybrid-type compensation arrays: B [G] vs H [G] (NEOMAX table, as the main hybrid poles)
COMP_BH_G = [[0.,0],[0.5,5000],[1,10000],[1.5,13000],[2,15000],[3,16500],[4,17400],[6,18500],[8,19250],[10,19800],
             [12,20250],[14,20600],[16,20900],[18,21120],[20,21250],[25,21450],[30,21590],[40,21850],[50,22000],
             [70,22170],[100,22300],[200,22500],[300,22650],[500,23000],[1000,23900],[2000,24900]]
_COMP = {'on':False, 'grp':None, 'main':None, 'zsym':True, 'tapered':False}

def comp_defaults(_P, _args):
    """Compensation parameters (part of BaseParams)."""
    _P['comp'] = 'on' if (_args.comp == 'on' or _args.comp_opt != 'none') else 'none'
    _P['compType'] = _args.comp_type; _P['compMode'] = _args.comp_mode
    _P['compBr'] = _P.get('magBr', 1.2); _P['compPer'] = 0.; _P['compM'] = 4; _P['compGapOfs'] = 0.
    _P['compWidth'] = 20.; _P['compHeight'] = _P.get('magHeight', 12.); _P['compXClear'] = 5.; _P['compLength'] = 0.
    _P['compPoleFrac'] = 0.35; _P['compPoleHFrac'] = 0.8; _P['compPoleWFrac'] = 0.9; _P['compAir'] = 0.05; _P['compEnd'] = 1
    for k_ in ['compChMagXZ', 'compChMagYZ', 'compChMagYZrat', 'compChPole', 'compChPoleXZ', 'compChPoleXZb']: _P[k_] = -1. #-1: as the main arrays
    _P['compTaper'] = _args.comp_taper #version n: follow the gap taper of the main arrays (follow) or keep the nominal gap (none)
    _P['compDiv'] = [int(v) for v in _args.comp_div] #subdivision of the compensation magnets (force accuracy, see the doc)

def comp_period(_p): return _p['compPer'] if _p['compPer'] > 0 else _p['per']

def comp_chamfers(_p):
    """Chamfers of the compensation blocks [mm]: comp* values >= 0, or -1 = the main-array value (resolved at build time,
    so --set chMagXZ=... of the main arrays is followed too). The PPM files have no poles: chPole 0.1, chPoleXZ(b) 0."""
    def pick(k, km, dflt):
        v = _p.get(k, -1.)
        return float(_p.get(km, dflt)) if v is None or v < 0 else float(v)
    return {'xz':pick('compChMagXZ', 'chMagXZ', 0.), 'yz':pick('compChMagYZ', 'chMagYZ', 0.), 'yzr':pick('compChMagYZrat', 'chMagYZrat', 1.),
            'tip':pick('compChPole', 'chPole', 0.1), 'pxz':pick('compChPoleXZ', 'chPoleXZ', 0.), 'pxzb':pick('compChPoleXZb', 'chPoleXZb', 0.)}

def comp_magnet(_xc, _w, _y1, _y2, _zt, _h, _ch, _lo, _hi, _m):
    """Compensation magnet (full width _w around x = _xc, z = _zt - _h .. _zt) with the main-array chamfers: YZ chamfers at the
    y ends (top and bottom; _lo/_hi: chamfer the y1/y2 end; none on the y = 0 symmetry plane) and XZ cuts of the corners at
    BOTH x edges (the compensation arrays are full blocks, not mirrored halves), at the top (gap side) and the bottom."""
    hl = 0.5*(_y2 - _y1)
    cz = min(_ch['yz'], 0.45*_h) if _ch['yz'] > 0 else 0.; cy = min(_ch['yzr']*cz, 0.45*hl) if cz > 0 else 0.
    cLo, czLo = (cy, cz) if _lo else (0., 0.); cHi, czHi = (cy, cz) if _hi else (0., 0.)
    pgn = [[_y2 - cHi, _zt], [_y2, _zt - czHi], [_y2, _zt - _h + czHi], [_y2 - cHi, _zt - _h],
           [_y1 + cLo, _zt - _h], [_y1, _zt - _h + czLo], [_y1, _zt - czLo], [_y1 + cLo, _zt]]
    pu = []
    for q in pgn:
        if((not pu) or abs(q[0] - pu[-1][0]) > 1.e-12 or abs(q[1] - pu[-1][1]) > 1.e-12): pu.append(q)
    if(abs(pu[0][0] - pu[-1][0]) < 1.e-12 and abs(pu[0][1] - pu[-1][1]) < 1.e-12): pu.pop()
    o = rad.ObjThckPgn(_xc, _w, pu, _m)
    c = _ch['xz']
    if(c > 0.):
        if(c >= 0.45*min(_w, _h)): raise ValueError('compensation XZ chamfer %g mm too large for a %g x %g mm magnet' % (c, _w, _h))
        for sx in (1., -1.):
            xe = _xc + sx*_w/2.
            o = rad.ObjCutMag(o, [xe - sx*c, 0, _zt], [sx, 0, 1])[0]
            o = rad.ObjCutMag(o, [xe - sx*c, 0, _zt - _h], [sx, 0, -1])[0]
    return o

def comp_pole(_grp, _xc, _w, _y1, _y2, _zt, _h, _ch, _lo, _hi, _mat, _col, _div):
    """Compensation pole (full width _w, total height _h with the tip): body of height _h - tip, tip layer of height tip with
    YZ chamfers at the y ends (_lo/_hi; none on y = 0), 45 deg XZ bevels at both x edges on the gap side (through the tip face,
    pxz) and at the back (pxzb); subdivided first, then cut (as PoleBlock of the main hybrid poles)."""
    t = min(_ch['tip'], 0.45*_h) if _ch['tip'] > 0 else 0.
    body = rad.ObjRecMag([_xc, 0.5*(_y1 + _y2), _zt - t - 0.5*(_h - t)], [_w, _y2 - _y1, _h - t], [0, 0, 0])
    rad.ObjDivMag(body, _div)
    parts = [body]
    if(t > 0.):
        ct = min(t, 0.45*(_y2 - _y1))
        tip = rad.ObjThckPgn(_xc, _w, [[_y1, _zt - t], [_y1 + (ct if _lo else 0.), _zt], [_y2 - (ct if _hi else 0.), _zt], [_y2, _zt - t]], [0, 0, 0])
        rad.ObjDivMag(tip, [_div[0], _div[1], 1]); parts.append(tip)
    for k_, part in enumerate(parts):
        for sx in (1., -1.):
            xe = _xc + sx*_w/2.
            if(_ch['pxz'] > 0.): part = rad.ObjCutMag(part, [xe - sx*_ch['pxz'], 0, _zt], [sx, 0, 1])[0]
            if(_ch['pxzb'] > 0. and k_ == 0): part = rad.ObjCutMag(part, [xe - sx*_ch['pxzb'], 0, _zt - _h], [sx, 0, -1])[0]
        rad.MatApl(part, _mat); rad.ObjDrwAtr(part, _col); rad.ObjAddToCnt(_grp, [part])

def build_comp(_p, _gap, _hwMain, _hlMain, _gapfun=None, _explicit=False):
    """Compensation arrays. Untapered: quarter x > 0, y >= 0, z < 0 built, completed by the y and x mirrors (TrfZerPerp) and,
    in z, by TrfZerPerp (repel, default) or TrfZerPara (attract). With a gap function _gapfun (gap taper or --full-y of the main
    arrays, version n) the whole length is built and every block sits at its local gap _gapfun(y_c) + compGapOfs (stepwise, as
    the main blocks); only the x and z symmetries are used. Returns (container, info)."""
    if(not _explicit): _ZEXP['parts'] = {} #version s: no stale explicit-jaw entries (object ids are reused after rad.UtiDelAll)
    per = comp_period(_p); Lmax = 2.*_hlMain
    L = Lmax if _p['compLength'] <= 0 else min(_p['compLength'], Lmax)
    w = _p['compWidth']; h = _p['compHeight']; air = _p['compAir']
    xc = _hwMain + _p['compXClear'] + w/2.
    full = _gapfun is not None
    gloc = (lambda y: _gapfun(y) + _p['compGapOfs']) if full else (lambda y: _gap + _p['compGapOfs'])
    gmin = min(gloc(-L/2.), gloc(0.), gloc(L/2.))
    if(gmin <= 0.2): raise ValueError('compensation gap %g mm (gap %g + compGapOfs %g, taper included) must be > 0.2 mm' % (gmin, _gap, _p['compGapOfs']))
    mm = rad.MatLin(list(_p.get('ksi', [0.05, 0.15])), _p['compBr'])
    grp = rad.ObjCnt([]); nB = 0
    div = list(_p.get('compDiv', [2, 2, 3]))
    ch = comp_chamfers(_p) #version m: chamfers as the main arrays (or the comp* values)
    zt = lambda y1, y2: -0.5*gloc(0.5*(y1 + y2)) #top (gap side) of the lower block at its centre y
    def block(_y1, _y2, _w, _h, _m, _mat, _col, _div, _lo=True, _hi=True):
        o = comp_magnet(xc, _w, _y1, _y2, zt(_y1, _y2), _h, ch, _lo, _hi, _m)
        rad.ObjDivMag(o, _div); rad.MatApl(o, _mat); rad.ObjDrwAtr(o, _col); rad.ObjAddToCnt(grp, [o])
    def pole(_y1, _y2, _w, _h, _mat, _col, _div, _lo=True, _hi=True):
        comp_pole(grp, xc, _w, _y1, _y2, zt(_y1, _y2), _h, ch, _lo, _hi, _mat, _col, _div)
    if(_p['compType'] == 'ppm'):
        M = int(_p['compM'])
        if(M < 2): raise ValueError('compM must be >= 2')
        d = per/M; lm = d - air
        if(lm <= 0.): raise ValueError('compensation magnet length per/M - air must be > 0')
        nHalf = max(0, int(L/(2.*d) - 0.5 + 1.e-9))
        fEnd = 1. #version s: length factor of the two end blocks that zeroes the net vertical moment of the row
        if(int(_p.get('compEnd', 1)) == 1 and nHalf > 0):
            inner = sum(cos(2.*pi*k/M) for k in range(-nHalf + 1, nHalf)); cE = cos(2.*pi*nHalf/M)
            f_ = (-inner/(2.*cE)) if abs(cE) > 1.e-9 else -1.
            if(0. < f_ <= 1. + 1.e-9): fEnd = min(f_, 1.)
            else: print('Warning: compEnd 1: no end-block length zeroes the net moment for M = %d, %d blocks per row; full end blocks kept' % (M, 2*nHalf + 1))
        for k in (range(-nHalf, nHalf + 1) if full else range(nHalf + 1)):
            a = 2.*pi*k/M; m = [0., -sin(a), cos(a)] #Halbach rotation as the main PPM arrays (lower array)
            if(k == 0 and not full): block(0., lm/2., w, h, m, mm, [1., 0.55, 0.], div, _lo=False) #half block on the y = 0 plane
            elif(abs(k) == nHalf and fEnd < 1.): #shortened end block, inner face kept
                if(k > 0): block(k*d - lm/2., k*d - lm/2. + fEnd*lm, w, h, m, mm, [1., 0.55, 0.], div)
                else: block(k*d + lm/2. - fEnd*lm, k*d + lm/2., w, h, m, mm, [1., 0.55, 0.], div)
            else: block(k*d - lm/2., k*d + lm/2., w, h, m, mm, [1., 0.55, 0.], div)
            nB += 1
        length = (2*nHalf + 1)*d - 2.*(1. - fEnd)*lm
    else:
        tp = _p['compPoleFrac']*per/2.; lm = per/2. - tp - 2.*air
        if(lm <= 0.): raise ValueError('compensation magnet length per/2 - pole - 2*air must be > 0 (compPoleFrac too large)')
        hp = _p['compPoleHFrac']*h; wp = _p['compPoleWFrac']*w
        fe = rad.MatSatIsoTab([[b[0]*1.e-4, (b[1] - b[0])*1.e-4] for b in COMP_BH_G])
        if(full): pole(-tp/2., tp/2., wp, hp, fe, [0.6, 0.6, 0.6], [2, 2, 2]) #central full pole
        else: pole(0., tp/2., wp, hp, fe, [0.6, 0.6, 0.6], [2, 1, 2], _lo=False) #central half pole (no chamfer on y = 0)
        nB += 1; yy = tp/2.; j = 1
        while(True):
            ym1 = yy + air; ym2 = ym1 + lm; yp1 = ym2 + air; yp2 = yp1 + tp
            if(yp2 > L/2. + 1.e-9): break
            My = -(-1.)**(j - 1) #magnets alternate +-y towards the poles
            block(ym1, ym2, w, h, [0., My, 0.], mm, [1., 0.55, 0.], div); pole(yp1, yp2, wp, hp, fe, [0.6, 0.6, 0.6], [2, 2, 2]); nB += 2
            if(full): #mirror image on the y < 0 side (built explicitly at its own local gap)
                block(-ym2, -ym1, w, h, [0., -My, 0.], mm, [1., 0.55, 0.], div); pole(-yp2, -yp1, wp, hp, fe, [0.6, 0.6, 0.6], [2, 2, 2]); nB += 2
            yy = yp2; j += 1
        length = 2.*yy
    if(not full): rad.TrfZerPerp(grp, [0, 0, 0], [0, 1, 0]) #y mirror (untapered only)
    rad.TrfZerPerp(grp, [0, 0, 0], [1, 0, 0]) #x mirror: the array on the other side of the main arrays
    #upper = anti-mirror (repel: like poles face -> repulsion) or mirror (attract); version s: explicit upper jaw with _explicit
    grp = z_mirror(grp, _p['compMode'] != 'repel', _explicit)
    return grp, {'explicit':bool(_explicit), 'fEnd':(fEnd if _p['compType'] == 'ppm' else 1.), 'type':_p['compType'], 'mode':_p['compMode'], 'per':per, 'gap':gloc(0.), 'gapIn':gloc(-length/2.), 'gapOut':gloc(length/2.),
                 'tapered':full, 'xc':xc, 'length':length, 'blocks':(4 if full else 8)*nB, 'w':w, 'h':h}

def comp_gapfun(_p, _gap):
    """Gap function of the compensation arrays: that of the main arrays when they are tapered or built over the full length
    (--full-y) and --comp-taper follow (default, version n); None (nominal gap) otherwise."""
    if(_p.get('compTaper', 'follow') == 'follow' and (has_taper(_p) or _p.get('fullY'))): return taper_gap_function(_p, _gap)
    return None

def add_comp(_grp, _info, _p, _gap, _hwMain):
    """Called at the end of BuildUndulator: adds the compensation arrays (if --comp on / --comp-opt) next to the main structure."""
    _COMP.update(on=False, grp=None, main=_grp, zsym=True, tapered=has_taper(_p))
    _info = dict(_info); _info['halfWidth'] = _hwMain
    if(_p.get('comp', 'none') == 'none'): return _grp, _info
    cg, ci = build_comp(_p, _gap, _hwMain, _info['halfLength'], comp_gapfun(_p, _gap), _ZEXP['on']) #version n: tapered as the main arrays; s: explicit z
    _COMP.update(on=True, grp=cg, main=_grp, zsym=(_p['compMode'] != 'repel'))
    _info['comp'] = ci
    return rad.ObjCnt([_grp, cg]), _info

def comp_text(_p, _info=None):
    if(_p.get('comp', 'none') == 'none'): return 'Force compensation: none'
    s = ('Force compensation: %s-type arrays (%s), Br %.4g T, period %.4g mm%s, gap = gap %+.4g mm, magnets %.4g (x) x %.4g (z) mm, '
         'x clearance %.4g mm' % (_p['compType'], _p['compMode'], _p['compBr'], comp_period(_p),
                                  (', M = %d' % int(_p['compM'])) if _p['compType'] == 'ppm' else
                                  ', pole %.3g x half period, height %.3g, width %.3g' % (_p['compPoleFrac'], _p['compPoleHFrac'], _p['compPoleWFrac']),
                                  _p['compGapOfs'], _p['compWidth'], _p['compHeight'], _p['compXClear']))
    c_ = comp_chamfers(_p)
    s += ', chamfers magnet XZ %.3g, YZ %.3g (ratio %.3g)%s mm' % (c_['xz'], c_['yz'], c_['yzr'], (', pole tip %.3g, XZ %.3g / back %.3g' % (c_['tip'], c_['pxz'], c_['pxzb'])) if _p['compType'] == 'hybrid' else '')
    if(_info and 'comp' in _info): s += ', length %.4g mm, x centre +-%.4g mm, %d blocks' % (_info['comp']['length'], _info['comp']['xc'], _info['comp']['blocks'])
    if(_p['compType'] == 'ppm'): s += ', ends: ' + ((('balanced (end blocks %.3g x length)' % _info['comp']['fEnd']) if (_info and 'comp' in _info) else 'balanced') if int(_p.get('compEnd', 1)) == 1 else 'full blocks')
    if(_info and 'comp' in _info and _info['comp'].get('explicit')): s += ', explicit upper jaws (main and compensation)'
    if(_info and 'comp' in _info and _info['comp'].get('tapered')): s += ', tapered: gap %.4g -> %.4g mm (entrance -> exit)' % (_info['comp']['gapIn'], _info['comp']['gapOut'])
    elif(has_taper(_p) and _p.get('compTaper', 'follow') == 'none'): s += ', NOT tapered (--comp-taper none: nominal gap)'
    elif(has_taper(_p)): s += ', tapered with the main arrays (--comp-taper follow)'
    return s

def free_copies(_o):
    """All symmetric copies of a container with explicit geometry ('FreeSym->True'), as a list (version s: the explicit
    lower and upper jaws made by z_mirror are unfolded separately)."""
    if(_o in _ZEXP['parts']): return sum([free_copies(c) for c in _ZEXP['parts'][_o]], [])
    return list(rad.ObjCntStuf(rad.ObjDpl(_o, 'FreeSym->True')))

def split_jaws(_objs):
    zc = [rad.ObjGeoLim(o)[4] + rad.ObjGeoLim(o)[5] for o in _objs]
    return [o for o, z in zip(_objs, zc) if z < 0], [o for o, z in zip(_objs, zc) if z > 0]

def comp_force_only(_p, _gap, _hwMain, _hlMain, _k, _moment=False):
    """Fz [N] on the lower compensation arrays from the upper ones, for the compensation arrays alone (fast model; tapered
    as the main arrays, version n); with _moment also the pitch moment Tx [N.mm] about the x axis through the centre."""
    rad.UtiDelAll()
    cg, ci = build_comp(_p, _gap, _hwMain, _hlMain, comp_gapfun(_p, _gap))
    rad.RlxAuto(rad.RlxPre(cg), _p['relaxPrec'], _p['relaxMaxIter'])
    lo, up = split_jaws(free_copies(cg))
    F = rad.FldEnrFrc(rad.ObjCnt(lo), rad.ObjCnt(up), 'fz', _k)
    return (F, rad.FldEnrTrq(rad.ObjCnt(lo), rad.ObjCnt(up), 'tx', [0, 0, 0], _k)) if _moment else F

def optimize_comp(_p, _gaps, _args, _comm, _size):
    """Force compensation design: (1) attractive force F_main(g) of the main arrays alone at the gaps _gaps (model with
    --comp-opt-nper periods, scaled to the full length); (2) bounded Nelder-Mead over --comp-vars of the compensation-only
    model, minimizing  sum_g (F_main + F_comp)^2 / sum_g F_main^2. All processes take part (the gaps are shared)."""
    import numpy as np
    t0 = time.time()
    saved = dict(_GROUP)
    if((_comm is not None) and (_size > 1)): _GROUP.update(comm=_comm, rank=_comm.Get_rank(), size=_size)
    try:
        k = list(_args.force_k)
        q0 = dict(_p); q0['comp'] = 'none'
        rad.UtiDelAll(); g0, info0 = BuildUndulator(q0, _gaps[0]); hl = info0['halfLength']; hw = info0['halfWidth'] #full-length geometry
        mom = has_taper(_p) and _p.get('compTaper', 'follow') == 'follow' and _args.comp_w_moment > 0 #version n: pitch moment term
        nOpt = _args.comp_opt_nper if (_args.comp_opt_nper > 0 and not has_taper(_p)) else int(q0['nPer']) #taper: full length (gap slope)
        qm = dict(q0); qm['nPer'] = nOpt
        def fmain(g):
            rad.UtiDelAll(); grp, info = BuildUndulator(qm, g)
            rad.RlxAuto(rad.RlxPre(grp), qm['relaxPrec'], qm['relaxMaxIter'])
            lo, up = split_jaws(free_copies(grp))
            T = rad.FldEnrTrq(rad.ObjCnt(lo), rad.ObjCnt(up), 'tx', [0, 0, 0], k) if mom else 0.
            return rad.FldEnrFrc(rad.ObjCnt(lo), rad.ObjCnt(up), 'fz', k), info['halfLength'], T
        FM = pmap(fmain, list(_gaps))
        scale = [hl/v[1] for v in FM]; Fm = np.array([v[0]*s for v, s in zip(FM, scale)]); Tm = np.array([v[2] for v in FM])
        tMain = time.time() - t0
        names = [v for v in _args.comp_vars if not (v.startswith('compPole') and _p['compType'] != 'hybrid')]
        lo_, hi_, x0 = [], [], []
        for n in names:
            a, b = COMP_BOUNDS[n]
            if(n == 'compGapOfs'): a = 0.5 - min(_gaps)
            if(n == 'compPer'): a, b = 0.4*_p['per'], 2.5*_p['per']
            if(n in ('compWidth', 'compHeight')): a = max(a, comp_chamfers(_p)['xz']/0.45 + 0.1) #version t: chamfer-compatible size
            if(n == 'compLength'): a, b = 0.1*2.*hl, 2.*hl
            v = comp_period(_p) if n == 'compPer' else (_p[n] if (n != 'compLength' or _p[n] > 0) else 2.*hl)
            lo_.append(a); hi_.append(b); x0.append(min(b, max(a, v)))
        q = dict(_p); q['comp'] = 'on'
        best = {'f':None}
        def fc_all(x, _withT=False):
            for n, v in zip(names, x): q[n] = float(v)
            R = pmap(lambda g: comp_force_only(q, g, hw, hl, k, mom), list(_gaps))
            Fc_ = np.array([r_[0] if mom else r_ for r_ in R]); Tc_ = np.array([r_[1] if mom else 0. for r_ in R])
            return (Fc_, Tc_) if _withT else Fc_
        lev = hl/2. #lever arm for the normalization of the moment term (quarter of the length)
        nBad = [0]
        def invalid(x, e_): #version t: any build/relaxation error of a trial geometry -> penalty
            if(isinstance(e_, (KeyboardInterrupt, MemoryError))): raise e_
            nBad[0] += 1
            if(_GROUP['rank'] == 0): print('  Warning: invalid trial geometry (%s): %s; penalty' % (', '.join('%s = %.5g' % (n_, v_) for n_, v_ in zip(names, x)), str(e_).strip().splitlines()[-1][:90]), flush=True)
            return 1.e3
        def obj(x):
            if(mom):
                try: Fc, Tc = fc_all(x, True)
                except Exception as e_: return invalid(x, e_)
                return float(np.sum((Fm + Fc)**2)/max(1.e-30, np.sum(Fm**2)) +
                             _args.comp_w_moment*np.sum((Tm + Tc)**2)/max(1.e-30, np.sum((Fm*lev)**2)))
            try: Fc = fc_all(x)
            except Exception as e_: return invalid(x, e_) #invalid geometry (chamfer too large, Radia polygon error, ...)
            return float(np.sum((Fm + Fc)**2)/max(1.e-30, np.sum(Fm**2)))
        f0 = obj(x0); Fc0 = fc_all(x0)
        if(names): x, f, hist = nelder_mead(obj, x0, lo_, hi_, _args.comp_maxeval, 1.e-5)
        else: x, f, hist = np.array(x0), f0, []
        Fc, Tc = fc_all(x, True); Tc0 = fc_all(x0, True)[1]
        return {'Tmain':Tm.tolist(), 'Tcomp':Tc.tolist(), 'Tcomp0':Tc0.tolist(), 'moment':bool(mom), 'vars':{n:float(v) for n, v in zip(names, x)}, 'f':float(f), 'f0':float(f0), 'gaps':list(_gaps), 'Fmain':Fm.tolist(),
                'Fcomp':Fc.tolist(), 'Fcomp0':Fc0.tolist(), 'nEval':len(hist), 'nInvalid':nBad[0], 'nPerMain':nOpt, 'tMain':tMain, 'time':time.time() - t0,
                'bounds':{n:(a, b) for n, a, b in zip(names, lo_, hi_)}, 'start':{n:float(v) for n, v in zip(names, x0)}}
    finally:
        _GROUP.clear(); _GROUP.update(saved)

#*********************************Process Groups (version k)
#With fewer cases than processes (e.g. one gap on 24 cores), version j left most processes idle. In version k the
#processes are split into groups (--par split / auto); all processes of a group build and relax the same case (Radia
#itself is serial), then share the point-wise work (field integrals vs x, multipole circle, dynamic-integral trajectories,
#profiles, cross-sectional and 3D field grids) through pmap/pfld. Every process of a group gets the full results.
_GROUP = {'comm':None, 'rank':0, 'size':1, 'shared':0, 'tShared':0.}
#version o: field maps on a GPU (or NumPy) instead of rad.Fld; 'on' is the same on all processes of a group, the evaluators
#exist on the group leader only (the others get the values by broadcast)
_FAST = {'on':False, 'ff':{}, 'map':'fp32', 'info':'', 'data':None}

def pmap(_f, _items):
    """[_f(item) for item in _items], shared round-robin among the processes of the current group (identical result on all)."""
    g = _GROUP['comm']; n = _GROUP['size']
    if((g is None) or (n < 2) or (len(_items) < 2)): return [_f(it) for it in _items]
    t0 = time.time(); r = _GROUP['rank']; mine = []; err = None
    try: mine = [(i, _f(_items[i])) for i in range(r, len(_items), n)]
    except Exception:
        import traceback; err = traceback.format_exc()
    parts = g.allgather((mine, err)) #collective: every process of the group reaches this call with the same items
    errs = [e for _, e in parts if e]
    if(errs): raise RuntimeError('error in the shared part of a case (process of the group):\n' + errs[0])
    out = [None]*len(_items)
    for part, _ in parts:
        for i, v in part: out[i] = v
    _GROUP['shared'] += len(_items); _GROUP['tShared'] += time.time() - t0
    return out

def fast_fld(_comp, _pts, _prec=None):
    """Field values from the fast evaluator (version o) for a list of points; collective within the group."""
    prec = _prec or _FAST['map']
    g = _GROUP['comm']; n = _GROUP['size']
    res = None
    if(_GROUP['rank'] == 0 or g is None or n < 2):
        ff = _FAST['ff'].get(prec)
        if(ff is None):
            import radia_fastfield as rf
            ff = _FAST['ff'][prec] = rf.FastField(_FAST['data'], _FAST['backend'], prec)
        res = ff.fld(_comp, _pts)
    if(g is not None and n > 1): res = g.bcast(res, root=0)
    return res

def pfld(_grp, _comp, _pts, _per=4, _prec=None):
    """rad.Fld(_grp, _comp, _pts) for a list of points, split into chunks shared by the group (about _per chunks per process).
    Version o: with --field-backend cuda|numpy the fast evaluator is used (precision _prec, default --field-precision)."""
    if(_FAST['on']): return fast_fld(_comp, _pts, _prec)
    pts = [list(map(float, q)) for q in _pts]
    n = _GROUP['size']
    if(n < 2 or len(pts) < 2*n): return as_list(rad.Fld(_grp, _comp, pts)) if len(pts) > 1 else [rad.Fld(_grp, _comp, pts)]
    m = max(2, -(-len(pts)//(n*_per)))
    chunks = [pts[k:k + m] for k in range(0, len(pts), m)]
    if(len(chunks[-1]) == 1 and len(chunks) > 1): chunks[-2] = chunks[-2] + chunks[-1]; chunks = chunks[:-1]
    out = []
    for part in pmap(lambda c: as_list(rad.Fld(_grp, _comp, c)), chunks): out.extend(part)
    return out

def physical_cores():
    """Number of physical cores (None if unknown): psutil, else sysctl (macOS) or /proc/cpuinfo (Linux)."""
    try:
        import psutil; n = psutil.cpu_count(logical=False)
        if(n): return int(n)
    except Exception: pass
    try:
        if(sys.platform == 'darwin'):
            import subprocess; return int(subprocess.check_output(['sysctl', '-n', 'hw.physicalcpu']).strip())
        if(sys.platform.startswith('linux')):
            ids = set(); core = phys = None
            for line in open('/proc/cpuinfo'):
                if(line.startswith('physical id')): phys = line.split(':')[1].strip()
                elif(line.startswith('core id')): core = line.split(':')[1].strip(); ids.add((phys, core))
            return len(ids) or None
    except Exception: pass
    return None

def plan_parallel(_args, _nCases, _size, _radiaMPI):
    """Parallel layout: returns (mode, nGroups, my group id or -1, ranks per group) for this process."""
    if(_radiaMPI or _size < 2): return ('radia' if _radiaMPI else 'serial'), 1, 0, _size
    mode = _args.par
    if(mode == 'auto'): mode = 'gaps' if _nCases >= _size else 'split'
    if(mode == 'gaps'): return 'gaps', min(_nCases, _size), None, 1
    rpc = _args.ranks_per_case if _args.ranks_per_case > 0 else max(1, _size//max(1, _nCases))
    nG = max(1, min(_nCases, _size//rpc))
    return 'split', nG, None, rpc

#*********************************Long Devices and Fast Field Maps (version o)
def relax_from(_grp, _info, _p, _gap, _args):
    """Relax a short model (--relax-from NS periods) and copy its magnetization into the unrelaxed full model _grp.
    Elements within NE = --relax-from-end periods of an end get the M of the element at the same distance from the end of
    the short model; all others the M of the element of the short model's central period at y mod per (same x, z).
    Returns (relaxation result of the short model, info)."""
    import numpy as np
    import radia_fastfield as rf
    from scipy.spatial import cKDTree
    if(has_taper(_p) or _p.get('fullY')): raise ValueError('--relax-from needs a periodic structure: not with a gap taper or --full-y')
    if(_p.get('comp', 'none') != 'none'): raise ValueError('--relax-from is not available with the force compensation arrays (--comp on)')
    nF = int(_p['nPer']); nS = int(_args.relax_from); nE = int(_args.relax_from_end); per = _p['per']
    if(nS >= nF): raise ValueError('--relax-from %d must be smaller than --nper %d' % (nS, nF))
    if((nF - nS) % 2): nS += 1 #same parity: same end blocks and the same element at the centre
    t0 = time.time()
    pS = dict(_p); pS['nPer'] = nS
    gS, iS = BuildUndulator(pS, _gap)
    relax = rad.RlxAuto(rad.RlxPre(gS), pS['relaxPrec'], pS['relaxMaxIter'])
    hS = iS['halfLength']; hF = _info['halfLength']
    if(hS - nE*per < per): raise ValueError('--relax-from %d is too short for --relax-from-end %d: use NS >= %d' % (nS, nE, 2*nE + 3))
    lS = rf.leaves(rad, gS); mS = rad.ObjM(gS)[:len(lS)]
    CS = np.array([q[0] for q in mS], float); MS = np.array([q[1] for q in mS], float)
    lF = rf.leaves(rad, _grp); CF = np.array([q[0] for q in rad.ObjM(_grp)[:len(lF)]], float)
    tree = cKDTree(CS); miss = 0; nEnd = 0; nAnti = 0
    for leaf, c in zip(lF, CF):
        d = hF - abs(c[1]); sg = 1. if c[1] >= 0 else -1.
        if(d < nE*per + 1.e-6): yS = sg*(hS - d); nEnd += 1
        else:
            #version r: central periods from the first half of the short model's central period; the second half of every
            #period is its negative (M(y + per/2) = -M(y) in an undulator), so each copied period has a zero field integral
            r_ = abs(c[1]) - np.floor(abs(c[1])/per + 1.e-9)*per
            if(r_ >= 0.5*per - 1.e-9):
                dist, j = tree.query([c[0], sg*(r_ - 0.5*per), c[2]])
                if(dist <= 1.e-5): rad.ObjSetM(leaf, (-MS[j]).tolist()); nAnti += 1; continue
            yS = sg*r_
        dist, j = tree.query([c[0], yS, c[2]])
        if(dist > 1.e-5): miss += 1; continue
        rad.ObjSetM(leaf, MS[j].tolist())
    if(miss): raise ValueError('--relax-from: %d of %d elements have no counterpart in the %d-period model' % (miss, len(lF), nS))
    #convergence indicator: M of the central period against the next period of the short model
    dM = []
    for i, c in enumerate(CS):
        if(0. <= c[1] < per - 1.e-6):
            dist, j = tree.query([c[0], c[1] + per, c[2]])
            if(dist < 1.e-5 and hS - abs(CS[j][1]) > nE*per): dM.append(float(np.abs(MS[j] - MS[i]).max()))
    dM = np.array(dM) if dM else np.array([float('nan')])
    conv = float(np.sqrt((dM**2).mean())); rel = conv/max(1.e-12, float(np.sqrt((MS**2).sum(1).mean()))); p99 = float(np.percentile(dM, 99))
    rad.UtiDel(gS)
    txt = ('relaxation: %d-period model, magnetization copied into %d periods (%d end elements from %d end periods, %d from the central period, of them %d as -M of the first half-period); '
           'central period vs the next one in the short model: rms|dM| = %.2g T (%.2g %% of rms|M|), 99th percentile %.2g T; %.1f s'
           % (nS, nF, nEnd, nE, len(lF) - nEnd, nAnti, conv, 100.*rel, p99, time.time() - t0))
    return relax, {'nS':nS, 'nE':nE, 'nElem':len(lF), 'nEnd':nEnd, 'nAnti':nAnti, 'dM':conv, 'dMrel':rel, 'dM99':p99, 'time':time.time() - t0, 'text':txt}

def setup_fast(_grp, _gap, _args):
    """Version o: prepare the fast field evaluator for this case (collective within the group); None for --field-backend radia."""
    free_fast()
    be = _args.field_backend
    if(be == 'radia'): return None
    g = _GROUP['comm']; n = _GROUP['size']
    st = None
    if(_GROUP['rank'] == 0 or g is None or n < 2):
        t0 = time.time()
        try:
            import radia_fastfield as rf
            if(be in ('auto', 'cuda')):
                ok, why = rf.cuda_available()
                if(not ok): raise RuntimeError('CUDA not usable (%s)' % why)
                be = 'cuda'
            D = rf.extract(rad, _grp)
            tol = {'fp64':1.e-7, 'fp32':5.e-5}
            errs = {}
            for pr in sorted(set([_args.field_precision, 'fp64'])):
                ff = rf.FastField(D, be, pr)
                errs[pr], bmax = rf.validate(rad, _grp, ff, as_list(rad.ObjGeoLim(_grp)), _gap)
                if(errs[pr] > tol[pr]): raise RuntimeError('%s deviation %.2g T from rad.Fld exceeds %.0e T' % (pr, errs[pr], tol[pr]))
                _FAST['ff'][pr] = ff
            _FAST.update(data=D, backend=be)
            st = {'on':True, 'backend':be, 'prec':_args.field_precision, 'err':errs, 'nElem':D['nelem'], 'nTri':D['ntri'], 'nEdge':D['nedge'],
                  'tSetup':time.time() - t0,
                  'text':'field maps: %s %s (fp64 for numeric integrals); %d elements, %d triangles, %d edges; check vs rad.Fld: %s; setup %.1f s'
                         % (be, _args.field_precision, D['nelem'], D['ntri'], D['nedge'], ', '.join('%s %.1e T' % kv for kv in sorted(errs.items())), time.time() - t0)}
        except Exception as e:
            free_fast()
            st = {'on':False, 'backend':'radia', 'text':'field maps: rad.Fld (--field-backend %s not used: %s)' % (_args.field_backend, str(e).split('\n')[0][:160])}
    if(g is not None and n > 1): st = g.bcast(st, root=0)
    _FAST['on'] = st['on']; _FAST['map'] = _args.field_precision
    return st

def free_fast():
    """Release the evaluators (and the GPU memory) of the previous case."""
    _FAST['ff'] = {}; _FAST['data'] = None; _FAST['on'] = False
    try:
        if('cupy' in sys.modules): sys.modules['cupy'].get_default_memory_pool().free_all_blocks()
    except Exception: pass

def calc_case(_case, _base, _args, _ptsLong, _ptsTran, _xsI):
    """Build, relax and analyse one case = {'gap':g, 'par':{name:value}, 'tag':str}."""
    t0 = time.time()
    p = dict(_base); p.update(_case['par'])
    gap = _case['gap']
    termOpt = None
    if(_args.term_opt == 'case'):
        termOpt = optimize_termination(p, gap, _args); p.update(termOpt['vars']); p['term'] = 'on'
    rad.UtiDelAll() #free the memory of the previous case's structure, interaction matrix and materials
    grp, info = BuildUndulator(p, gap)
    rfInfo = None
    if(_args.relax_from > 0): relax, rfInfo = relax_from(grp, info, p, gap, _args) #version o
    else:
        IM = rad.RlxPre(grp)
        relax = rad.RlxAuto(IM, p['relaxPrec'], p['relaxMaxIter'])
    fbInfo = setup_fast(grp, gap, _args) #version o: field maps on the GPU / NumPy (validated against rad.Fld)
    r = {'case':_case, 'gap':gap, 'p':{k:p[k] for k in SCAN_KEYS if k in p}, 'info':info, 'relax':relax, 'relaxFrom':rfInfo, 'fieldBackend':fbInfo}
    r['comp'] = dict({k:p[k] for k in COMP_KEYS}, compType=p['compType'], compMode=p['compMode'], compTaper=p.get('compTaper', '')) if p.get('comp', 'none') != 'none' else None
    r['compOpt'] = _base.get('_compOpt')
    r['describe'] = Describe(p, info) + ([comp_text(p, info)] if p.get('comp', 'none') != 'none' else []) + \
                    ([rfInfo['text']] if rfInfo else []) + ([fbInfo['text']] if fbInfo else [])
    r['Bz0'] = rad.Fld(grp, 'bz', [0,0,0])
    r['BzL'] = pfld(grp, 'bz', _ptsLong)
    r['BzT'] = pfld(grp, 'bz', _ptsTran)
    r['K'] = 0.0934*abs(r['Bz0'])*p['per']
    r['B0an'] = AnalyticB0(p, gap) if AnalyticB0 is not None else None
    r.update(rolloff_analysis([q[0] for q in _ptsTran], r['BzT']))
    r.update(harmonic_analysis(grp, p, _args))
    r['taperPct'] = p['taperPct']; r['taperMM'] = p['taperMM']; r['taper'] = has_taper(p); r['per'] = p['per']
    r['term'] = {n_:p[n_] for n_, lo, hi, x0 in TERM_VARS} if p.get('term', 'none') != 'none' else None
    r['termOpt'] = termOpt if termOpt is not None else _base.get('_termOptRef')
    r['taperDG'] = taper_delta(p, gap)
    r.update(taper_analysis([q[1] for q in _ptsLong], r['BzL'], p, gap))
    if(not _args.no_int): r.update(integral_analysis(grp, p, info, gap, _xsI))
    if(not _args.no_traj):
        tT = time.time(); r['traj'] = trajectory_analysis(grp, p, info, gap, _args, r['Keff_z']); r['tTraj'] = time.time() - tT
    if(not _args.no_dyn):
        tD = time.time(); r['dyn'] = dynamic_integral_analysis(grp, p, info, gap, _args); r['tDyn'] = time.time() - tD
    if(not _args.no_mp):
        tM = time.time(); r['mp'] = multipole_analysis(grp, gap, _args, [q[0] for q in _ptsTran], r['BzT']); r['tMp'] = time.time() - tM
    if(_args.force):
        tF = time.time(); r['force'] = force_analysis(grp, _args.force_k); r['tForce'] = time.time() - tF
    if(_args.kick and ((not _args.kick_gaps) or any(abs(gap - g) < 1.e-9 for g in _args.kick_gaps))):
        tK = time.time(); r['kick'] = kick_analysis(grp, p, gap, _args); r['tKick'] = time.time() - tK
    if(_args.xsec and ((not _args.xsec_gaps) or any(abs(gap - g) < 1.e-9 for g in _args.xsec_gaps))):
        tX = time.time(); r['xsec'] = xsec_analysis(grp, p, info, gap, _args); r['tXsec'] = time.time() - tX
    if(_args.field3d and any(abs(gap - g) < 1.e-9 for g in (_args.f3d_gaps or []))):
        tF = time.time(); r['field3d'] = field3d_analysis(grp, p, info, gap, _args); r['tF3d'] = time.time() - tF
    if(_FAST['on']): r['fieldBackend']['nEval'] = sum(f.nEval for f in _FAST['ff'].values()); r['fieldBackend']['tEval'] = sum(f.tEval for f in _FAST['ff'].values())
    free_fast()
    r['time'] = time.time() - t0
    return r

#*********************************Cases
def parse_value(_name, _s):
    v = float(_s)
    return int(round(v)) if _name in INT_KEYS else v

def make_cases(_args):
    if(_args.gaps): gaps = sorted(set(_args.gaps))
    else:
        n = int(round((_args.gap_max - _args.gap_min)/_args.gap_step)) + 1
        gaps = [round(_args.gap_min + i*_args.gap_step, 6) for i in range(n)]
    fixed = {}
    for s in (_args.set or []):
        name, val = s.split('=', 1)
        if(name not in SCAN_KEYS): raise ValueError('unknown parameter in --set: %s (choose from %s)' % (name, ', '.join(SCAN_KEYS)))
        fixed[name] = parse_value(name, val)
    if(_args.scan):
        if(_args.scan not in SCAN_KEYS): raise ValueError('unknown parameter in --scan: %s (choose from %s)' % (_args.scan, ', '.join(SCAN_KEYS)))
        if(not _args.values): raise ValueError('--scan needs --values')
        vals = [parse_value(_args.scan, v) for v in _args.values]
    else: vals = [None]
    cases = []
    for v in vals:
        for g in gaps:
            par = dict(fixed)
            tag = 'g%g' % g
            if(v is not None): par[_args.scan] = v; tag = '%s%g_%s' % (_args.scan, v, tag)
            cases.append({'gap':g, 'par':par, 'tag':tag, 'val':v})
    return cases, gaps, vals

#*********************************Output
def mp_cols(_mp):
    """Multipole columns of the summary: circle b/a, mid-plane b/a (dipole..octupole), peak b, r0."""
    if(_mp is None): return [''] * (8 + 8 + 4 + 1)
    out = []
    for m in ['circle', 'midplane']:
        for b, a in _mp[m]: out += [b, a]
    return out + list(_mp['peak']) + [_mp['r0']]

def dyn_cols(_d):
    """Dynamic field integral columns of the summary."""
    if(_d is None): return [''] * 14
    return [_d['E']] + list(_d['bDyn']) + [_d['bStat'][1], _d['bStat'][2], _d['Gx'], _d['Gz'], _d['fx'], _d['fz'], _d['dIzMax'], _d['dIzOscMax'], _d['GxOsc']]

def traj_cols(_t):
    """Trajectory columns of the summary (um, urad)."""
    if(_t is None): return [''] * 11
    return [_t['E'], _t['gamma'], 1.e3*_t['xAmp'], 1.e3*_t['xAmpPred'], 1.e6*_t['xpAmp'], 1.e6*_t['xpAmpPred'],
            1.e3*_t['xExit'], 1.e6*_t['xpExit'], 1.e6*_t['xpExitPred'], 1.e3*_t['zExit'], 1.e6*_t['zpExit']]

def save_results(_out, _res, _ysL, _xsT, _xsI, _scan):
    import csv
    def fmt(v): return '' if v is None else v
    hdr = ([_scan] if _scan else []) + ['gap_mm'] + ['term_' + v[0] for v in TERM_VARS] + ['term_I1z_none_Tmm', 'term_I2half_Tmm2', 'term_I2half_none_Tmm2', 'taper_pct', 'taper_mm', 'gap_entrance_mm', 'gap_exit_mm', 'K_entrance', 'K_exit', 'dK_over_K_pct',
           'Bz0_T', 'K', 'B1_T', 'B3_T', 'B5_T', 'Beff_T', 'Keff', 'K1', 'Beff_x_T', 'Keff_x', 'B0_analytic_T', 'rolloff_5mm_pct', 'rolloff_10mm_pct',
           'goodfield_halfwidth_0.1pct_mm', 'goodfield_halfwidth_1pct_mm',
           'I1z_Tmm', 'I1x_Tmm', 'I1z_numeric_Tmm', 'I1x_numeric_Tmm', 'I2z_centre_Tmm2', 'I2x_centre_Tmm2', 'I2z_exit_Tmm2', 'I2x_exit_Tmm2',
           'int_halfrange_Y_mm'] + ['%s_%s_%s' % (m, nm, u.replace('/', 'per').replace('^', '')) for m in ['circle', 'midplane']
           for k, (nm, u) in enumerate(zip(MP_NAMES, MP_UNITS_INT)) for nm in ['b_' + nm, 'a_' + nm]] + \
           ['peak_b_%s_%s' % (nm, u.replace('/', 'per').replace('^', '')) for nm, u in zip(MP_NAMES, MP_UNITS_LOC)] + ['mp_r0_mm', 'E_GeV', 'gamma', 'x_amp_um', 'x_amp_pred_um', 'xp_amp_urad', 'xp_amp_pred_urad',
           'x_exit_um', 'xp_exit_urad', 'xp_exit_from_I1_urad', 'z_exit_um', 'zp_exit_urad',
           'dyn_E_GeV', 'dyn_b1_Tm', 'dyn_b2_T', 'dyn_b3_Tperm', 'dyn_b4_Tperm2', 'stat_b2_T', 'stat_b3_Tperm',
           'dyn_Gx_T', 'dyn_Gz_T', 'dyn_fx_m', 'dyn_fz_m', 'dyn_minus_static_at_xmax_Tmm', 'dyn_osc_part_at_xmax_Tmm', 'dyn_Gx_osc_T', 'Fx_lower_N', 'Fy_lower_N', 'Fz_lower_N', 'Fz_upper_N', 'Fz_main_N', 'Fz_comp_N', 'Fz_cross_N', 'Fx_comp_N', 'Fy_comp_N', 'Tx_net_Nm', 'Tx_main_Nm', 'Tx_comp_Nm', 'compTaper',
           'comp', 'compType', 'compMode'] + list(COMP_KEYS) + ['compOpt_objective',
           'relax_iter', 'relax_from_nper', 'relax_from_dM_T', 'field_backend', 'field_check_T', 'time_s']
    with open(_out + '_summary.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr)
        for r in _res:
            F = r.get('force') or {}; fl = F.get('F_lower') or [None]*3; fu = F.get('F_upper') or [None]*3
            to = r.get('termOpt') or {}
            row = ([r['case']['val']] if _scan else []) + [r['gap']] + [(r['term'][v[0]] if r.get('term') else '') for v in TERM_VARS] + \
                  [to.get('I1none', ''), to.get('I2half', ''), to.get('I2halfNone', ''), r['taperPct'], r['taperMM'], fmt(r.get('tapGapIn')), fmt(r.get('tapGapOut')), fmt(r.get('tapKin')), fmt(r.get('tapKout')), fmt(r.get('tapdKK')),
                   r['Bz0'], r['K'], r['Bn_z'][0], r['Bn_z'][2] if len(r['Bn_z']) > 2 else '', r['Bn_z'][4] if len(r['Bn_z']) > 4 else '',
                   r['Beff_z'], r['Keff_z'], r['K1'], r['Beff_x'], r['Keff_x'], fmt(r['B0an']), r['ro5'], r['ro10'], r['gfw01'], r['gfw1'],
                   fmt(r.get('I1z')), fmt(r.get('I1x')), fmt(r.get('I1zNum')), fmt(r.get('I1xNum')), fmt(r.get('I2z')), fmt(r.get('I2x')),
                   fmt(r.get('I2zE')), fmt(r.get('I2xE')), fmt(r.get('intRange'))] + mp_cols(r.get('mp')) + traj_cols(r.get('traj')) + dyn_cols(r.get('dyn')) + [
                   fmt(fl[0]), fmt(fl[1]), fmt(fl[2]), fmt(fu[2]), fmt((F.get('F_main') or [None]*3)[2]), fmt((F.get('F_comp') or [None]*3)[2]),
                   fmt((F.get('F_cross') or [None]*3)[2]), fmt((F.get('F_comp') or [None]*3)[0]), fmt((F.get('F_comp') or [None]*3)[1]),
                   fmt(1.e-3*F['T_lower'] if F.get('T_lower') is not None else None), fmt(1.e-3*F['T_main'] if F.get('T_main') is not None else None),
                   fmt(1.e-3*F['T_comp'] if F.get('T_comp') is not None else None), (r.get('comp') or {}).get('compTaper', ''),
                   'on' if r.get('comp') else 'none', (r.get('comp') or {}).get('compType', ''), (r.get('comp') or {}).get('compMode', '')] + \
                  [((r.get('comp') or {}).get(k_, '')) for k_ in COMP_KEYS] + [(r.get('compOpt') or {}).get('f', ''), int(r['relax'][3]) if len(r['relax']) > 3 else '',
                   (r.get('relaxFrom') or {}).get('nS', ''), (r.get('relaxFrom') or {}).get('dM', ''),
                   ('%s %s' % (r['fieldBackend']['backend'], r['fieldBackend'].get('prec', '')) if r.get('fieldBackend') else 'radia').strip(),
                   max(((r.get('fieldBackend') or {}).get('err') or {}).values() or [''], key=lambda v: v if v != '' else -1), round(r['time'], 3)]
            w.writerow(row)
    def table(_name, _xname, _xs, _key):
        with open(_out + _name, 'w', newline='') as f:
            w = csv.writer(f); w.writerow([_xname] + [r['case']['tag'] for r in _res])
            for i, x in enumerate(_xs): w.writerow([x] + [r[_key][i] for r in _res])
    table('_long.csv', 'y_mm', _ysL, 'BzL')
    table('_tran.csv', 'x_mm', _xsT, 'BzT')
    table('_rolloff.csv', 'x_mm', _xsT, 'rolloff')
    if(all('I1z_x' in r for r in _res)): table('_I1x.csv', 'x_mm', _xsI, 'I1z_x')
    if(all('I1x_x' in r for r in _res)): table('_I1xBx.csv', 'x_mm', _xsI, 'I1x_x')
    if(all('dyn' in r for r in _res)):
        with open(_out + '_dynint.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['case', 'gap_mm', 'E_GeV', 'scan', 'offset_mm', 'I_static_Tmm', 'I_dynamic_tracked_Tmm', 'I_dynamic_2nd_order_estimate_Tmm', 'dynamic_minus_static_Tmm', 'oscillation_part_Tmm', 'walkoff_part_Tmm'])
            for r in _res:
                d = r['dyn']
                for x, a, b, c in zip(d['xs'], d['IzStat'], d['IzDyn'], d['IzEst']): w.writerow([r['case']['tag'], r['gap'], d['E'], 'x (I1z)', x, a, b, c, b - a, c - a, b - c])
                for z, a, b, c in zip(d['zs'], d['IxStat'], d['IxDyn'], d['IxEst']): w.writerow([r['case']['tag'], r['gap'], d['E'], 'z (I1x)', z, a, b, c, b - a, c - a, b - c])
    if(any(r['taper'] for r in _res)):
        with open(_out + '_taper.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['case', 'gap_mm', 'taper_pct', 'taper_mm', 'gap_change_DG_mm', 'y_peak_mm', 'Bpeak_T', 'K_local'])
            for r in _res:
                for y, b in zip(r['tapPeaksY'], r['tapPeaksB']): w.writerow([r['case']['tag'], r['gap'], r['taperPct'], r['taperMM'], r['taperDG'], y, b, 0.0934*b*r['per']])
    if(all('traj' in r for r in _res)):
        with open(_out + '_traj.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['case', 'gap_mm', 'E_GeV', 'y_mm', 'x_mm', 'xp_rad', 'z_mm', 'zp_rad'])
            for r in _res:
                t = r['traj']
                for i in range(len(t['y'])): w.writerow([r['case']['tag'], r['gap'], t['E'], t['y'][i], t['x'][i], t['xp'][i], t['z'][i], t['zp'][i]])
    if(all('mp' in r for r in _res)):
        with open(_out + '_multipoles.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(([_scan] if _scan else []) + ['gap_mm', 'method', 'n', 'multipole', 'normal_b', 'skew_a', 'unit', 'r0_mm', 'B_n_at_r0_Tmm', 'A_n_at_r0_Tmm'])
            for r in _res:
                mp = r['mp']; pre = ([r['case']['val']] if _scan else []) + [r['gap']]
                for k in range(4):
                    w.writerow(pre + ['circle', k + 1, MP_NAMES[k], mp['circle'][k][0], mp['circle'][k][1], MP_UNITS_INT[k], mp['r0'], mp['circleR0'][k][0], mp['circleR0'][k][1]])
                for k in range(4):
                    w.writerow(pre + ['midplane', k + 1, MP_NAMES[k], mp['midplane'][k][0], mp['midplane'][k][1], MP_UNITS_INT[k], '', '', ''])
                for k in range(4):
                    w.writerow(pre + ['peak', k + 1, MP_NAMES[k], mp['peak'][k], '', MP_UNITS_LOC[k], '', '', ''])
    for r in _res:
        if('kick' in r):
            kk = r['kick']; base = _out + '_kick_' + r['case']['tag']
            with open(base + '.txt', 'w') as f: f.write(kk['text'])
            for key in ['kx', 'kz', 'pot']:
                with open(base + '_' + key + '.csv', 'w', newline='') as f:
                    w = csv.writer(f); w.writerow(['z_mm\\x_mm'] + list(kk['x']))
                    for j, z in enumerate(kk['z']): w.writerow([z] + list(kk[key][j]))

def plot_results(_out, _P, _res, _ysL, _xsT, _xsI, _gaps, _vals, _scan, _show, _trajInit=(0, 0, 0, 0)):
    import matplotlib
    if(not _show): matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    per = _P['per']
    cmap = plt.get_cmap('viridis')
    def col(i, n): return cmap(i/max(1, n - 1))
    groups = [[r for r in _res if r['case']['val'] == v] for v in _vals] #one group (curve family) per scanned value
    vlab = (lambda v: '%s = %g' % (_scan, v)) if _scan else (lambda v: '')
    #Profiles: all gaps of the first group (gap scan), or the smallest gap of every group (dimension scan)
    prof = groups[0] if not _scan else [g[0] for g in groups]
    plab = (lambda r: '%g mm' % r['gap']) if not _scan else (lambda r: vlab(r['case']['val']))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for i, r in enumerate(prof):
        ax[0].plot(_ysL, r['BzL'], color=col(i, len(prof)), lw=0.9, label=plab(r))
        ax[1].plot(_xsT, r['BzT'], color=col(i, len(prof)), lw=1.2, label=plab(r))
    ax[0].set_xlabel('Longitudinal position y [mm]'); ax[0].set_ylabel('Bz [T]'); ax[0].set_title('Longitudinal profile Bz(y), x = z = 0')
    ax[1].set_xlabel('Transverse position x [mm]'); ax[1].set_ylabel('Bz [T]'); ax[1].set_title('Transverse profile Bz(x), y = z = 0')
    if(len(prof) <= 12): ax[1].legend(title=('gap' if not _scan else 'gap %g mm' % prof[0]['gap']), fontsize=8, loc='lower center', ncol=2)
    for i, g in enumerate(groups):
        c = 'C0' if len(groups) == 1 else col(i, len(groups))
        ax[2].plot([r['gap'] for r in g], [abs(r['Bz0']) for r in g], 'o-', color=c, ms=4, label=('Radia |Bz0|' if not _scan else vlab(g[0]['case']['val'])))
        ax[2].plot([r['gap'] for r in g], [r['Beff_z'] for r in g], 'd:', color=c, ms=4, label=('B_eff (harmonics)' if not _scan else vlab(g[0]['case']['val']) + ', B_eff'))
        if((g[0]['B0an'] is not None) and (len(groups) == 1)):
            ax[2].plot([r['gap'] for r in g], [r['B0an'] for r in g], '--', color='C7', label='analytic (ideal)')
    ax[2].set_xlabel('Gap [mm]'); ax[2].set_ylabel('Peak field B0, effective field B_eff [T]'); ax[2].set_title('B0, B_eff and K, K_eff vs gap')
    axK = ax[2].twinx(); lo, hi = ax[2].get_ylim(); axK.set_ylim(0.0934*lo*per, 0.0934*hi*per); axK.set_ylabel('K')
    ax[2].legend(fontsize=8)
    for a_ in ax: a_.grid(alpha=0.3)
    title = '%s undulator, period %g mm, %d periods' % (UND_TYPE, per, _P['nPer'])
    if('M' in _P and UND_TYPE == 'PPM'): title += ', M = %d' % int(_P['M'])
    fig.suptitle(title); fig.tight_layout(); fig.savefig(_out + '_scan.png', dpi=130)

    #Analysis: roll-off, good-field width, integrals, force
    hasInt = all('I1z' in r for r in _res); hasF = any(r.get('force') for r in _res)
    fig2, bx = plt.subplots(2, 3, figsize=(16, 8.5))
    for i, r in enumerate(prof):
        bx[0,0].plot(_xsT, r['rolloff'], color=col(i, len(prof)), lw=1.2, label=plab(r))
    bx[0,0].set_ylim(-5, 1); bx[0,0].axhline(-0.1, color='gray', ls=':', lw=0.8); bx[0,0].axhline(-1, color='gray', ls=':', lw=0.8)
    bx[0,0].set_xlabel('x [mm]'); bx[0,0].set_ylabel('dBz/Bz0 [%]'); bx[0,0].set_title('Transverse roll-off of the peak field')
    if(len(prof) <= 12): bx[0,0].legend(fontsize=7, ncol=2)
    for i, g in enumerate(groups):
        c = 'C0' if len(groups) == 1 else col(i, len(groups)); lab = vlab(g[0]['case']['val'])
        gg = [r['gap'] for r in g]
        bx[0,1].plot(gg, [r['gfw01'] for r in g], 'o-', color=c, ms=4, label=('0.1 %' + ('' if not _scan else ', ' + lab)))
        bx[0,1].plot(gg, [r['gfw1'] for r in g], 's--', color=c, ms=4, label=('1 %' + ('' if not _scan else ', ' + lab)))
        if(hasInt):
            bx[1,0].plot(gg, [r['I1z'] for r in g], 'o-', color=c, ms=4, label=('I1z' if not _scan else lab + ', z'))
            bx[1,0].plot(gg, [r['I1x'] for r in g], 's--', color=c, ms=4, label=('I1x' if not _scan else lab + ', x'))
            bx[1,1].plot(gg, [r['I2z'] for r in g], 'o-', color=c, ms=4, label=('I2z centre-referenced' if not _scan else lab + ', centre'))
            bx[1,1].plot(gg, [r['I2zE'] for r in g], 's--', color=c, ms=4, label=('I2z at exit y = Y' if not _scan else lab + ', exit'))
            bx[1,1].plot(gg, [r['I2x'] for r in g], '^:', color=c, ms=4, label=('I2x centre-referenced' if not _scan else lab + ', x centre'))
            bx[1,1].plot(gg, [r['I2xE'] for r in g], 'v-.', color=c, ms=4, label=('I2x at exit y = Y' if not _scan else lab + ', x exit'))
        if(hasF):
            bx[1,2].plot([r['gap'] for r in g if r.get('force')], [r['force']['F_lower'][2] for r in g if r.get('force')], 'o-', color=c, ms=4,
                         label=(('Fz net (main + compensation)' if any('F_main' in r['force'] for r in g if r.get('force')) else 'Fz on lower array') if not _scan else lab))
            gc_ = [r for r in g if r.get('force') and 'F_main' in r['force']]
            if(gc_): #version l: force compensation
                bx[1,2].plot([r['gap'] for r in gc_], [r['force']['F_main'][2] for r in gc_], 's--', color=c, ms=3, lw=1, label=('main arrays' if not _scan else lab + ', main'))
                bx[1,2].plot([r['gap'] for r in gc_], [r['force']['F_comp'][2] for r in gc_], '^:', color=c, ms=3, lw=1, label=('compensation arrays' if not _scan else lab + ', comp'))
                bx[1,2].axhline(0., color='0.6', lw=0.6)
    bx[0,1].set_xlabel('Gap [mm]'); bx[0,1].set_ylabel('half-width [mm]'); bx[0,1].set_title('Good-field half-width (|dB/B0| <= 0.1 %, 1 %)')
    bx[0,1].legend(fontsize=7)
    if(hasInt):
        for i, r in enumerate(prof):
            bx[0,2].plot(_xsI, r['I1z_x'], 'o-', color=col(i, len(prof)), ms=3, lw=1, label=plab(r))
        bx[0,2].set_xlabel('x [mm]'); bx[0,2].set_ylabel('I1z [T.mm]'); bx[0,2].set_title('First integral I1z(x) (integrated multipoles)')
        bx[1,0].set_xlabel('Gap [mm]'); bx[1,0].set_ylabel('I1 [T.mm]'); bx[1,0].set_title('First field integrals on axis (z, x)'); bx[1,0].legend(fontsize=7)
        bx[1,1].set_xlabel('Gap [mm]'); bx[1,1].set_ylabel('I2 [T.mm^2]'); bx[1,1].set_title('Second field integrals on axis (z, x)'); bx[1,1].legend(fontsize=7)
        if(_scan): bx[1,0].legend(fontsize=7); bx[1,1].legend(fontsize=7)
    else:
        for b_ in [bx[0,2], bx[1,0], bx[1,1]]: b_.text(0.5, 0.5, 'integrals not calculated (--no-int)', ha='center', transform=b_.transAxes)
    if(hasF):
        bx[1,2].set_xlabel('Gap [mm]'); bx[1,2].set_ylabel('Fz [N]'); bx[1,2].set_title('Vertical force between the arrays (attractive > 0)')
        bx[1,2].legend(fontsize=7)
    else: bx[1,2].text(0.5, 0.5, 'force not calculated (use --force)', ha='center', transform=bx[1,2].transAxes)
    for b_ in bx.flat: b_.grid(alpha=0.3)
    fig2.suptitle(title); fig2.tight_layout(); fig2.savefig(_out + '_analysis.png', dpi=130)

    #Multipoles vs gap
    if(all('mp' in r for r in _res)):
        fig4, mx = plt.subplots(2, 2, figsize=(13, 8.5))
        for k, a_ in enumerate(mx.flat):
            for i, g in enumerate(groups):
                c = 'C0' if len(groups) == 1 else col(i, len(groups)); lab = vlab(g[0]['case']['val'])
                gg = [r['gap'] for r in g]; sfx = '' if not _scan else ', ' + lab
                a_.plot(gg, [r['mp']['circle'][k][0] for r in g], 'o-', color=c, ms=4, label='normal b (circle)' + sfx)
                a_.plot(gg, [r['mp']['midplane'][k][0] for r in g], 'x:', color=c, ms=6, label='normal b (mid-plane fit)' + sfx)
                a_.plot(gg, [r['mp']['circle'][k][1] for r in g], 's--', color=c, ms=3, alpha=0.7, label='skew a (circle)' + sfx)
            a_.set_xlabel('Gap [mm]'); a_.set_ylabel('integrated %s [%s]' % (MP_NAMES[k], MP_UNITS_INT[k]))
            a_.set_title('Integrated %s' % MP_NAMES[k] + {0:' (I1z on axis)', 1:' (0 by x-symmetry: numerical noise)', 2:'', 3:' (0 by x-symmetry: numerical noise)'}[k]); a_.grid(alpha=0.3)
            a_.ticklabel_format(axis='y', style='sci', scilimits=(-3, 3))
            if(k == 0 or _scan): a_.legend(fontsize=7)
        fig4.suptitle(title + ' - integrated multipoles (r0 = %s mm)' % ', '.join(sorted(set('%.3g' % r['mp']['r0'] for r in _res))))
        fig4.tight_layout(); fig4.savefig(_out + '_multipole.png', dpi=130)

    #Dynamic field integrals
    if(all('dyn' in r for r in _res)):
        fig7, dx = plt.subplots(1, 3, figsize=(17, 4.8))
        for i, r in enumerate(prof):
            d = r['dyn']; c = col(i, len(prof))
            dx[0].plot(d['xs'], d['IzStat'], '--', color=c, lw=1, label=plab(r) + ' static')
            dx[0].plot(d['xs'], d['IzDyn'], 'o-', color=c, ms=3, lw=1.2, label=plab(r) + ' dynamic')
            dx[1].plot(d['xs'], [b - a for a, b in zip(d['IzStat'], d['IzDyn'])], 'o-', color=c, ms=3, label=plab(r) + ' tracked')
            dx[1].plot(d['xs'], [b - a for a, b in zip(d['IzStat'], d['IzEst'])], ':', color=c, lw=1.5, label=plab(r) + ' oscillation part (2nd order)')
            dx[1].plot(d['xs'], d['IzWalk'], '--', color=c, lw=1, alpha=0.7, label=plab(r) + ' walk-off part (I1 != 0)')
            dx[2].plot(d['zs'], d['IxDyn'], 'o-', color=c, ms=3, label=plab(r) + ' dynamic')
            dx[2].plot(d['zs'], d['IxEst'], ':', color=c, lw=1.5, label=plab(r) + ' estimate')
        d0 = _res[0]['dyn']
        dx[0].set_xlabel('x0 [mm]'); dx[0].set_ylabel('I1z [T.mm]'); dx[0].set_title('Horizontal: static vs dynamic integral')
        dx[1].set_xlabel('x0 [mm]'); dx[1].set_ylabel('I_dyn,z - I1z [T.mm]'); dx[1].set_title('Dynamic part (horizontal)')
        dx[2].set_xlabel('z0 [mm]'); dx[2].set_ylabel('I_dyn,x [T.mm]'); dx[2].set_title('Vertical: dynamic integral (static I1x = 0)')
        for a_ in dx: a_.grid(alpha=0.3); a_.legend(fontsize=6)
        fig7.suptitle(title + ' - dynamic field integrals, E = %g GeV' % d0['E']); fig7.tight_layout()
        fig7.savefig(_out + '_dynint.png', dpi=130)

    #Gap taper: local peak field and K along y
    if(any(r['taper'] for r in _res)):
        fig6, gx = plt.subplots(1, 2, figsize=(14, 4.8))
        allp = _res if len(_res) <= 12 else prof
        for i, r in enumerate(allp):
            c = col(i, len(allp)); lab_ = r['case']['tag'] + ' (taper %+.3g mm)' % r['taperDG']
            gx[0].plot(r['tapPeaksY'], r['tapPeaksB'], 'o', ms=3, color=c, label=lab_)
            if('tapSlope' in r):
                yl = [-_P['nPer']*per/2, _P['nPer']*per/2]
                gx[0].plot(yl, [r['tapB0'] + r['tapSlope']*v for v in yl], '-', lw=0.8, color=c)
                gx[1].plot(yl, [r['tapKin'], r['tapKout']], 'o-', color=c, label=lab_ + ': dK/K = %+.2f %%' % r['tapdKK'])
        gx[0].set_xlabel('y [mm]'); gx[0].set_ylabel('local peak |Bz| [T]'); gx[0].set_title('Field peaks along the undulator (linear fit)')
        gx[1].set_xlabel('y [mm]'); gx[1].set_ylabel('local K'); gx[1].set_title('K at the entrance and exit of the periodic part')
        for a_ in gx: a_.grid(alpha=0.3); a_.legend(fontsize=7)
        fig6.suptitle(title + ' - gap taper'); fig6.tight_layout(); fig6.savefig(_out + '_taper.png', dpi=130)

    #Electron trajectories
    if(all('traj' in r for r in _res)):
        fig5, tx = plt.subplots(2, 2, figsize=(14, 8.5), sharex=True)
        for i, r in enumerate(prof):
            t = r['traj']; c = col(i, len(prof))
            tx[0,0].plot(t['y'], [1.e3*v for v in t['x']], color=c, lw=0.9, label=plab(r))
            tx[0,1].plot(t['y'], [1.e6*v for v in t['xp']], color=c, lw=0.9, label=plab(r))
            tx[1,0].plot(t['y'], [1.e3*v for v in t['z']], color=c, lw=0.9, label=plab(r))
            tx[1,1].plot(t['y'], [1.e6*v for v in t['zp']], color=c, lw=0.9, label=plab(r))
        for a_, lab_ in [(tx[0,0], 'x [um]'), (tx[0,1], "x' [urad]"), (tx[1,0], 'z [um]'), (tx[1,1], "z' [urad]")]:
            a_.set_ylabel(lab_); a_.grid(alpha=0.3)
        tx[1,0].set_xlabel('Longitudinal position y [mm]'); tx[1,1].set_xlabel('Longitudinal position y [mm]')
        tx[0,0].set_title('Horizontal position'); tx[0,1].set_title('Horizontal angle')
        tx[1,0].set_title('Vertical position'); tx[1,1].set_title('Vertical angle')
        if(len(prof) <= 12): tx[0,0].legend(fontsize=7, ncol=2)
        t0_ = _res[0]['traj']
        fig5.suptitle(title + ' - electron trajectory, E = %g GeV (gamma = %.0f), start x0 = %g mm, x0\' = %g mrad, z0 = %g mm, z0\' = %g mrad'
                      % ((t0_['E'], t0_['gamma']) + tuple(_trajInit)))
        fig5.tight_layout(); fig5.savefig(_out + '_traj.png', dpi=130)

    #Kick maps
    for r in _res:
        if('kick' not in r): continue
        kk = r['kick']; ext = [kk['x'][0], kk['x'][-1], kk['z'][0], kk['z'][-1]]
        fig3, cx = plt.subplots(1, 3, figsize=(16, 4.2))
        for a_, key, ttl in [(cx[0], 'kx', 'Horizontal kick'), (cx[1], 'kz', 'Vertical kick'), (cx[2], 'pot', 'Focusing potential (integrated B^2)')]:
            im = a_.imshow(kk[key], extent=ext, origin='lower', aspect='auto', cmap='RdBu_r' if key != 'pot' else 'viridis')
            fig3.colorbar(im, ax=a_, label=(kk['units'] if key != 'pot' else 'T^2.m'))
            a_.set_xlabel('x [mm]'); a_.set_ylabel('z [mm]'); a_.set_title(ttl)
        fig3.suptitle(title + ', ' + r['case']['tag'] + ' (kickmap, periodic part)'); fig3.tight_layout()
        fig3.savefig(_out + '_kick_' + r['case']['tag'] + '.png', dpi=130)
    return plt

def show_geometry(_p, _gap, _out, _interactive):
    """Export the geometry of one case to VTK, save a PNG snapshot with pyvista, and optionally open an interactive window.
    (rad.ObjDrwOpenGL is not implemented in the macOS build of Radia; pyvista works on macOS, Linux and Windows.)"""
    rad.UtiDelAll()
    grp, info = BuildUndulator(_p, _gap)
    try:
        import radia_vtk #requires pyvista
        import pyvista as pv
    except Exception as e:
        if(sys.platform != 'darwin'):
            rad.ObjDrwOpenGL(grp); return
        print('Geometry display skipped (pyvista not available: ' + str(e) + '); install it with: python -m pip install pyvista')
        return
    vtkName = _out + '_geometry'
    radia_vtk.exportGeometryToVTK(grp, vtkName)
    mesh = pv.read(vtkName + '.vtk')
    def add(pl):
        pl.add_mesh(mesh, scalars='Radia_colours', rgb=True, show_edges=True, edge_color='gray', line_width=0.3)
        pl.add_axes(); pl.view_isometric()
    pl = pv.Plotter(off_screen=True, window_size=[1200, 700]); add(pl)
    pl.screenshot(vtkName + '.png'); pl.close()
    print('Geometry at gap %g mm saved to %s.vtk (ParaView / pyvista) and %s.png' % (_gap, vtkName, vtkName))
    if(_interactive):
        print('Opening the pyvista geometry window (close it to continue) ...')
        pl = pv.Plotter(window_size=[1200, 700], title='Radia geometry (gap %g mm)' % _gap); add(pl); pl.show()

#*********************************Scan Driver
def run_scan(_args):
    if(_args.xsec_replot): replot_xsec(_args); return #version p: redraw the cross-sections from CSV, no calculation
    comm, rank, size = init_mpi()
    base = BaseParams(_args)
    cases, gaps, vals = make_cases(_args)
    if(_args.field3d and not _args.f3d_gaps): _args.f3d_gaps = [gaps[0]] #3D field: smallest gap by default
    for c in cases: c['par'] = dict(c['par'])
    radiaMPI = False
    if(_args.par == 'radia'): #version k: Radia's own MPI is not used any more (see the header and the doc)
        if(rank == 0):
            print('Note: --par radia is replaced by --par split in version k. With Radia MPI only rank 0 computed (the other '
                  'processes waited), a 5-period hybrid case took > 12 min instead of 26 s serially, and the field calls returned '
                  'values on rank 0 only, which stopped the analyses on the other ranks (also in version j).')
        _args.par = 'split'
    p0 = dict(base); p0.update(cases[0]['par'])
    if(_args.relax_from > 0): #version o: check the options before any case starts
        nS_ = _args.relax_from + ((int(p0['nPer']) - _args.relax_from) % 2)
        why = None
        if(has_taper(p0) or p0.get('fullY')): why = 'not with a gap taper or --full-y (the structure must be periodic)'
        elif(base.get('comp', 'none') != 'none' or _args.comp_opt != 'none'): why = 'not with the force compensation arrays (--comp on / --comp-opt)'
        elif(nS_ >= int(p0['nPer'])): why = 'NS = %d must be smaller than --nper %d' % (nS_, int(p0['nPer']))
        elif(nS_ < 2*_args.relax_from_end + 3): why = 'NS = %d is too short for --relax-from-end %d: use NS >= %d' % (nS_, _args.relax_from_end, 2*_args.relax_from_end + 3)
        if(why): raise SystemExit('--relax-from: ' + why)
    out = _args.out if _args.out else DefaultOut(p0) + (('_' + _args.scan) if _args.scan else '')

    #Calculation points (from the default/fixed parameters; a scan of 'per' keeps the same points)
    per = p0['per']; nPer = p0['nPer']
    yMax = 0.7*nPer*per
    ny = int(1.4*nPer*_args.ny_per) + 1
    ysL = linspace(-yMax, yMax, ny); ptsLong = [[0, y, 0] for y in ysL]
    xMax = base['xMax']; nx = base['nx']
    xsT = linspace(-xMax, xMax, nx); ptsTran = [[x, 0, 0] for x in xsT]
    xsI = linspace(-xMax, xMax, _args.nx_int)

    if(rank == 0):
        print('Python Example: Parallel (MPI based) Scan of a %s Undulator: field, roll-off, integrals, multipoles, force, kickmaps' % UND_TYPE)
        print('Run in parallel with:  mpiexec -n 4 python ' + os.path.basename(sys.argv[0]) + ' [options]   (-h for options)')
        print('')
        print('Number of processes:', size)
        print('Parallelization:', 'Radia (built with MPI), one case at a time' if radiaMPI else
              ('cases distributed among processes' if size > 1 else 'none (serial run)'))
        print('Gaps [mm]:', gaps)
        if(_args.scan): print('Scan of %s (%s):' % (_args.scan, SCAN_KEYS[_args.scan]), vals)
        if(_args.set): print('Fixed changes:', _args.set)
        if(_args.relax_from > 0): print('Relaxation: short model of %d periods, magnetization copied into the %d-period model (end region %d periods; version o)'
                                        % (_args.relax_from + ((int(p0['nPer']) - _args.relax_from) % 2), int(p0['nPer']), _args.relax_from_end))
        if(_args.field_backend != 'radia'): print('Field maps: --field-backend %s, --field-precision %s (checked against rad.Fld for every case; version o)'
                                                % (_args.field_backend, _args.field_precision))
        print(taper_text(p0))
        print(term_text(dict(p0, term='on' if (_args.term == 'on' or _args.term_opt != 'none') else 'none')) +
              ('' if _args.term_opt == 'none' else ' (start values; optimized: %s)' % _args.term_opt))
        print('Cases:', len(cases), '; analyses: profiles, roll-off, B_eff/K_eff' + ('' if _args.no_int else ', integrals (z, x)') + ('' if _args.no_mp else ', multipoles') +
              ('' if _args.no_dyn else ', dynamic integrals (E = %g GeV)' % _args.energy) +
              ('' if _args.no_traj else ', trajectory (E = %g GeV)' % _args.energy) +
              (', force' if _args.force else '') + (', kickmaps' if _args.kick else '') + (', cross-sectional field maps' if _args.xsec else '') +
              (', 3D field distribution at %s mm' % ', '.join('%g' % g for g in _args.f3d_gaps) if _args.field3d else ''))
        print('')

    if(_args.term_opt == 'ref'):
        gRef = _args.term_gap if _args.term_gap > 0 else gaps[0]
        pRef = dict(base); pRef.update(cases[0]['par'])
        res = None
        if(radiaMPI or rank == 0):
            if(rank == 0): print('Optimizing the end termination at gap %g mm (Nelder-Mead, max %d evaluations) ...' % (gRef, _args.term_maxeval), flush=True)
            try:
                res = optimize_termination(pRef, gRef, _args)
            except Exception:
                import traceback; traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
                if((comm is not None) and (size > 1)): comm.Abort(1) #do not leave the other processes waiting
                raise
        if((comm is not None) and (size > 1) and (not radiaMPI)): res = comm.bcast(res, root=0)
        base.update(res['vars']); base['term'] = 'on'; base['_termOptRef'] = res
        if(rank == 0):
            print('  -> %s; %d evaluations on %d periods in %.0f s' % (', '.join('%s = %.4g' % kv for kv in res['vars'].items()), res['nEval'], res['nPerOpt'], res['time']))
            print('     I1z: %.4g -> %.4g T.mm, I2half: %.4g -> %.4g T.mm^2 (without -> with termination, at the optimization gap)'
                  % (res['I1none'], res['I1'], res['I2halfNone'], res['I2half']))
            print('')

    if(_args.comp_opt != 'none'): #version l: design of the force compensation arrays
        gO = sorted(set(_args.comp_opt_gaps)) if _args.comp_opt_gaps else list(gaps)
        pC = dict(base); pC.update(cases[0]['par'])
        if(rank == 0): print('Optimizing the force compensation arrays at gaps %s mm (variables %s; Nelder-Mead, max %d evaluations) ...'
                             % (', '.join('%g' % g for g in gO), ' '.join(_args.comp_vars), _args.comp_maxeval), flush=True)
        try: resC = optimize_comp(pC, gO, _args, comm, size)
        except Exception:
            import traceback; traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
            if((comm is not None) and (size > 1)): comm.Abort(1)
            raise
        base.update(resC['vars']); base['comp'] = 'on'; base['_compOpt'] = resC
        if(rank == 0):
            print('  -> %s; objective %.3g -> %.3g; %d evaluations (%d invalid trial geometries); main forces on %d periods (%.0f s); total %.0f s'
                  % (', '.join('%s = %.4g' % kv for kv in resC['vars'].items()) or 'no variables', resC['f0'], resC['f'], resC['nEval'], resC.get('nInvalid', 0),
                     resC['nPerMain'], resC['tMain'], resC['time']))
            print('  %7s %12s %12s %12s %9s   (compensation-only model, Fz on the lower girder; attractive > 0)' % ('gap[mm]', 'F_main[N]', 'F_comp[N]', 'F_net[N]', 'net/main'))
            for i_, (g_, fm_, fc_) in enumerate(zip(resC['gaps'], resC['Fmain'], resC['Fcomp'])):
                print('  %7.2f %12.1f %12.1f %12.1f %8.1f%%' % (g_, fm_, fc_, fm_ + fc_, 100.*(fm_ + fc_)/fm_ if fm_ else float('nan')) +
                      ('   Tx main %.3g, comp %.3g, net %.3g N.m' % (1.e-3*resC['Tmain'][i_], 1.e-3*resC['Tcomp'][i_], 1.e-3*(resC['Tmain'][i_] + resC['Tcomp'][i_])) if resC['moment'] else ''))
            print('')
    if(base.get('comp', 'none') != 'none' and not _args.force):
        _args.force = True
        if(rank == 0): print('Note: --comp on: the jaw force is calculated for every case (main, compensation and cross terms)\n')
    if(_args.comp_opt != 'none' and _args.comp_opt_only): #version s: save the compensation design and stop (no field scan)
        if(rank == 0):
            import csv
            pD = dict(base, **cases[0]['par']); r_ = base['_compOpt']
            with open(out + '_compopt.csv', 'w', newline='') as fo:
                w_ = csv.writer(fo)
                w_.writerow(['gap_mm', 'F_main_N', 'F_comp_N', 'F_net_N', 'net_over_main_pct'] + list(COMP_KEYS))
                for g_, fm_, fc_ in zip(r_['gaps'], r_['Fmain'], r_['Fcomp']):
                    w_.writerow(['%g' % g_, '%.2f' % fm_, '%.2f' % fc_, '%.2f' % (fm_ + fc_), '%.2f' % (100.*(fm_ + fc_)/fm_ if fm_ else float('nan'))] + [pD.get(k_, '') for k_ in COMP_KEYS])
            print(comp_text(pD))
            print('Compensation design saved to %s_compopt.csv (--comp-opt-only: no field scan)' % out, flush=True)
        return
    if(rank == 0 and base.get('comp', 'none') != 'none'): print(comp_text(dict(base, **cases[0]['par'])) + '\n') #incl. --set values
    mode, nG, _g, rpc = plan_parallel(_args, len(cases), size, radiaMPI)
    leader = True
    if(mode == 'gaps'): myCases = cases[rank::size]
    elif(mode == 'split'):
        gid = rank % nG if rank < nG*rpc else -1 #processes beyond nG*rpc stay idle
        from mpi4py import MPI
        sub = comm.Split(gid if gid >= 0 else MPI.UNDEFINED, rank)
        myCases = cases[gid::nG] if gid >= 0 else []
        if(sub != MPI.COMM_NULL):
            _GROUP.update(comm=sub, rank=sub.Get_rank(), size=sub.Get_size())
            leader = (sub.Get_rank() == 0)
        else: leader = False
    else: myCases = cases
    if(rank == 0):
        nPhys = physical_cores(); nLog = os.cpu_count()
        try:
            from mpi4py import MPI as _M; lib = _M.Get_library_version().strip().split('\n')[0][:70]
        except Exception: lib = 'mpi4py not available'
        print('Parallel layout: %s; %d process(es), %d case(s); %s' % (mode, size, len(cases),
              {'gaps':'one case per process (%d busy, %d idle)' % (min(size, len(cases)), max(0, size - len(cases))),
               'split':'%d group(s) x %d process(es) sharing each case%s' % (nG, rpc, ', %d idle' % (size - nG*rpc) if size > nG*rpc else ''),
               'radia':'Radia MPI on every call', 'serial':'serial'}[mode]))
        print('  platform %s, Python %s, %s; CPU: %s logical, %s physical cores' % (sys.platform, sys.version.split()[0], lib, nLog, nPhys if nPhys else '?'))
        if(nPhys and size > nPhys):
            print('  Note: %d processes > %d physical cores: hyper-threads add little for Radia (floating point bound); '
                  'use -n %d or fewer' % (size, nPhys, nPhys))
        if(mode == 'split'):
            print('  Note: in split mode every process holds a full model (memory x %d); relaxation, the trajectory, force, kickmap and '
                  'termination search are not shared, only point-wise work (integrals vs x, multipoles, profiles, dynamic integrals, '
                  '--xsec, --field3d). Use --par gaps to keep one process per case.' % rpc)
        print('', flush=True)
    tStart = time.time()
    myRes = []; tBusy = 0.
    for c in myCases:
        r = calc_case(c, base, _args, ptsLong, ptsTran, xsI)
        tBusy += r['time']
        if(leader): myRes.append(r)
        if(((not radiaMPI) or (rank == 0)) and leader):
            extra = ''
            if('I1z' in r): extra += ', I1z = %.3g, I1x = %.2g T.mm' % (r['I1z'], r['I1x'])
            if('mp' in r): extra += ', b3 = %.3g T/m' % r['mp']['circle'][2][0]
            if('traj' in r): extra += ", x'exit = %.3g urad" % (1.e6*r['traj']['xpExit'])
            if('dyn' in r): extra += ', b2dyn = %.3g T' % r['dyn']['bDyn'][1]
            if(r.get('force')): extra += ', Fz = %.1f N' % r['force']['F_lower'][2] + (' (main %.1f, comp %.1f)' % (r['force']['F_main'][2], r['force']['F_comp'][2]) if 'F_main' in r['force'] else '')
            print('  [rank %d] %-22s Bz0 = %.5f T%s, %.1f s' % (rank, r['case']['tag'] + ':', r['Bz0'], extra, r['time']), flush=True)
        if(rank == 0 and len(myRes) == 1): print('  ' + '\n  '.join(r['describe']), flush=True)

    if(radiaMPI or (comm is None) or (size == 1)): allRes = myRes
    else:
        gathered = comm.gather(myRes, root=0)
        allRes = [r for chunk in gathered for r in chunk] if rank == 0 else None
        busy = comm.gather((tBusy, len(myCases), _GROUP['shared'], _GROUP['tShared']), root=0)
        if(rank == 0):
            wall = time.time() - tStart
            tb = [b[0] for b in busy]
            print('')
            print('Process use: wall %.1f s; busy per process min/mean/max %.1f / %.1f / %.1f s; %d of %d processes worked; '
                  'busy fraction %.0f %%' % (wall, min(tb), sum(tb)/len(tb), max(tb), sum(1 for t in tb if t > 0), len(tb),
                                            100.*sum(tb)/max(1.e-9, wall*len(tb))))
            if(mode == 'split'):
                print('  shared items per process: %s (time in shared parts: %.1f s on rank 0)' % (', '.join(str(b[2]) for b in busy), busy[0][3]))

    if(rank == 0):
        order = {id(c):i for i, c in enumerate(cases)}
        key = {c['tag']:i for i, c in enumerate(cases)}
        allRes.sort(key=lambda r: key[r['case']['tag']])
        print('')
        print('Scan finished in %.1f s (wall clock)' % (time.time() - tStart))
        sc = _args.scan
        print(('%10s ' % sc[:10] if sc else '') + '%7s %9s %7s %9s %9s %8s %8s %10s %11s %11s %9s' %
              ('gap[mm]', 'Bz0[T]', 'K', 'B0ideal', 'ro10mm%', 'gfw.1%', 'gfw1%', 'Beff[T]', 'Keff', 'K1', 'Fz[N]'))
        for r in allRes:
            f = r.get('force'); s = ('%10g ' % r['case']['val']) if sc else ''
            print(s + '%7.2f %9.5f %7.4f %9s %9.4f %8.2f %8.2f %10s %11s %11s %9s' %
                  (r['gap'], r['Bz0'], r['K'], ('%.5f' % r['B0an']) if r['B0an'] is not None else '-', r['ro10'], r['gfw01'], r['gfw1'],
                   '%.5f' % r['Beff_z'], '%.4f' % r['Keff_z'], '%.4f' % r['K1'],
                   ('%.1f' % f['F_lower'][2]) if f else '-'))
        if(any(r.get('term') for r in allRes)):
            print('')
            print('End termination:')
            names = [v[0] for v in TERM_VARS]
            print(('%10s ' % sc[:10] if sc else '') + '%7s ' % 'gap[mm]' + ' '.join('%9s' % n_ for n_ in names) +
                  ' %11s %11s %12s %12s' % ('I1z[T.mm]', 'I1z_none', 'I2half', 'I2half_none'))
            for r in allRes:
                if(not r.get('term')): continue
                to = r.get('termOpt') or {}; s_ = ('%10g ' % r['case']['val']) if sc else ''
                print(s_ + '%7.2f ' % r['gap'] + ' '.join('%9.4f' % r['term'][n_] for n_ in names) +
                      ' %11.4g %11s %12s %12s' % (r.get('I1z', float('nan')), ('%.4g' % to['I1none']) if to else '-',
                                                   ('%.4g' % to['I2half']) if to else '-', ('%.4g' % to['I2halfNone']) if to else '-'))
            print('I1z: first integral of the full model; I1z_none, I2half(_none): from the termination optimization '
                  '(on --term-nper periods at the optimization gap; I2half = Brho x trajectory offset at the centre)')
        if(any(r['taper'] for r in allRes)):
            print('')
            print('Gap taper (local peak field fitted along the periodic part, L = %g mm):' % (p0['nPer']*per))
            print(('%10s ' % sc[:10] if sc else '') + '%7s %8s %9s %10s %10s %10s %10s %11s' %
                  ('gap[mm]', 'taper%', 'DG[mm]', 'gapIn[mm]', 'gapOut[mm]', 'K_in', 'K_out', 'dK/K[%]'))
            for r in allRes:
                s_ = ('%10g ' % r['case']['val']) if sc else ''
                if('tapSlope' in r):
                    print(s_ + '%7.2f %8.3g %9.4g %10.4f %10.4f %10.4f %10.4f %11.4f' %
                          (r['gap'], 100.*r['taperDG']/r['gap'], r['taperDG'], r['tapGapIn'], r['tapGapOut'], r['tapKin'], r['tapKout'], r['tapdKK']))
                else: print(s_ + '%7.2f %8.3g   (too few periods for the taper fit: use nper >= 5)' % (r['gap'], r['taperPct']))
        if(any('I1z' in r for r in allRes)):
            print('')
            print('Field integrals on axis (vertical z and horizontal x):')
            print(('%10s ' % sc[:10] if sc else '') + '%7s %11s %11s %11s %11s %11s %11s %11s %11s' %
                  ('gap[mm]', 'I1z[T.mm]', 'I1x[T.mm]', 'I1zN[T.mm]', 'I1xN[T.mm]', 'I2zc[Tmm2]', 'I2xc[Tmm2]', 'I2zE[Tmm2]', 'I2xE[Tmm2]'))
            for r in allRes:
                if('I1z' not in r): continue
                s_ = ('%10g ' % r['case']['val']) if sc else ''
                print(s_ + '%7.2f %11.4g %11.3g %11.4g %11.3g %11.3g %11.3g %11.4g %11.3g' %
                      (r['gap'], r['I1z'], r['I1x'], r['I1zNum'], r['I1xNum'], r['I2z'], r['I2x'], r['I2zE'], r['I2xE']))
        if(any('traj' in r for r in allRes)):
            t0_ = [r for r in allRes if 'traj' in r][0]['traj']
            print('')
            print('Electron trajectory: E = %g GeV, gamma = %.1f, B rho = %.4f T.m; start x0 = %g mm, x0\' = %g mrad, z0 = %g mm, z0\' = %g mrad'
                  % ((t0_['E'], t0_['gamma'], t0_['Brho']) + tuple(_args.traj_init)))
            print(('%10s ' % sc[:10] if sc else '') + '%7s %10s %10s %11s %11s %10s %11s %11s %10s %11s' %
                  ('gap[mm]', 'xAmp[um]', 'pred[um]', "x'Amp[urad]", 'pred K/gam', 'xExit[um]', "x'Exit[urad]", 'I1/Brho', 'zExit[um]', "z'Exit[urad]") +
                  " x'(inf)[urad]  Y[mm]")
            for r in allRes:
                if('traj' not in r): continue
                t = r['traj']; s_ = ('%10g ' % r['case']['val']) if sc else ''
                print(s_ + '%7.2f %10.4f %10.4f %11.3f %11.3f %10.3f %11.4f %11.4f %10.3g %11.3g' %
                      (r['gap'], 1.e3*t['xAmp'], 1.e3*t['xAmpPred'], 1.e6*t['xpAmp'], 1.e6*t['xpAmpPred'],
                       1.e3*t['xExit'], 1.e6*t['xpExit'], 1.e6*t['xpExitPred'], 1.e3*t['zExit'], 1.e6*t['zpExit']) +
                      ('%14.4f' % (-1.e3*r['I1z']/t['Brho']) if 'I1z' in r else '%14s' % '-') + '%7.0f' % t['Y'])
            print('Amplitudes of the oscillating part (smooth trend removed) over the central %d period(s); pred = K_eff*per/(2*pi*gamma) and K_eff/gamma; I1/Brho = |exit angle| expected '
                  'from I1z over the same range (y = -Y..Y); x\'(inf) = -I1z(infinite line)/(B rho) = angle far downstream' % allRes[0]['nPerHarm'])
        if(any('dyn' in r for r in allRes)):
            d0 = [r for r in allRes if 'dyn' in r][0]['dyn']
            print('')
            print('Dynamic field integrals: E = %g GeV, B rho = %.4f T.m; tracked |y| <= Y (+ straight-line tail); |x0| <= %g mm, |z0| <= %g mm'
                  % (d0['E'], d0['Brho'], _args.dyn_x, max(abs(z) for z in d0['zs'])))
            print(('%10s ' % sc[:10] if sc else '') + '%7s %11s %11s %11s %11s %11s %11s %11s %10s %10s %13s %13s' %
                  ('gap[mm]', 'b2stat[T]', 'b2dyn[T]', 'b3stat[T/m]', 'b3dyn[T/m]', 'Gx_dyn[T]', 'Gx_osc[T]', 'Gz_dyn[T]', 'fx[m]', 'fz[m]', 'dI(xmax)[Tmm]', 'osc(xmax)'))
            for r in allRes:
                if('dyn' not in r): continue
                d = r['dyn']; s_ = ('%10g ' % r['case']['val']) if sc else ''
                print(s_ + '%7.2f %11.3e %11.3e %11.4g %11.4g %11.3e %11.3e %11.3e %10.4g %10.4g %13.4g %13.4g' %
                      (r['gap'], d['bStat'][1], d['bDyn'][1], d['bStat'][2], d['bDyn'][2], d['Gx'], d['GxOsc'], d['Gz'], d['fx'], d['fz'], d['dIzMax'], d['dIzOscMax']))
            print('b2, b3: polynomial coefficients of I1z(x) (static, straight line) and I_dyn,z(x) (tracked); G_x = dI_dyn,z/dx, '
                  'G_z = dI_dyn,x/dz; focal lengths f = Brho/G (> 0: focusing); dI(xmax) = I_dyn,z - I1z at x0 = %g mm (tracked);\n'
                  'Gx_osc, osc(xmax): oscillation (2nd-order, Elleaume) part only; the rest is trajectory walk-off from I1 != 0 '
                  '(vanishes in a terminated device)' % _args.dyn_x)
        if(any('mp' in r for r in allRes)):
            print('')
            print('Integrated multipoles (circle method; normal b / skew a): dipole [T.m], quadrupole [T], sextupole [T/m], octupole [T/m^2]')
            print(('%10s ' % sc[:10] if sc else '') + '%7s %6s %11s %11s %11s %11s %11s %11s %11s %11s' %
                  ('gap[mm]', 'r0[mm]', 'b1', 'b2', 'b3', 'b4', 'a1', 'a2', 'a3', 'a4'))
            for r in allRes:
                if('mp' not in r): continue
                m = r['mp']['circle']; s_ = ('%10g ' % r['case']['val']) if sc else ''
                print(s_ + '%7.2f %6.2f ' % (r['gap'], r['mp']['r0']) + ' '.join('%11.3e' % m[k][0] for k in range(4)) + ' ' + ' '.join('%11.2e' % m[k][1] for k in range(4)))
            print('Check with the mid-plane fit (normal b1..b4):')
            for r in allRes:
                if('mp' not in r): continue
                m = r['mp']['midplane']; s_ = ('%10g ' % r['case']['val']) if sc else ''
                print(s_ + '%7.2f %6s ' % (r['gap'], '') + ' '.join('%11.3e' % m[k][0] for k in range(4)))
            print('Peak-field (local) normal multipoles at y = 0: dipole [T], quadrupole [T/m], sextupole [T/m^2], octupole [T/m^3]:')
            for r in allRes:
                if('mp' not in r): continue
                s_ = ('%10g ' % r['case']['val']) if sc else ''
                print(s_ + '%7.2f %6s ' % (r['gap'], '') + ' '.join('%11.3e' % v for v in r['mp']['peak']))
        if(any('I2z' in r for r in allRes)):
            print('I2c = -integral(y*B dy) (centre-referenced, 0 for a symmetric field); I2E = integral from y = -%.0f mm to the exit y = Y,'
                  ' Y = %s mm' % (max(r['intFar'] for r in allRes if 'intFar' in r), ', '.join('%.0f' % r['intRange'] for r in allRes if 'intRange' in r)))
        print('Beff, Keff from the harmonics of Bz(y) over %d central period(s); K from Bz0, K1 from the fundamental only'
              % allRes[0]['nPerHarm'])
        if(any(r.get('force') and 'F_main' in r['force'] for r in allRes)):
            print('')
            print('Force compensation (Fz on the lower girder, combined model incl. interactions; attractive > 0):')
            hasT = any(r.get('force') and 'T_main' in r['force'] for r in allRes)
            print(('%10s ' % sc[:10] if sc else '') + '%7s %12s %12s %12s %12s %9s' % ('gap[mm]', 'F_main[N]', 'F_comp[N]', 'F_cross[N]', 'F_net[N]', 'net/main') +
                  (' %12s %12s %12s' % ('Tx_main[Nm]', 'Tx_comp[Nm]', 'Tx_net[Nm]') if hasT else ''))
            for r in allRes:
                if(not (r.get('force') and 'F_main' in r['force'])): continue
                F = r['force']; s_ = ('%10g ' % r['case']['val']) if sc else ''
                print(s_ + '%7.2f %12.1f %12.1f %12.1f %12.1f %8.1f%%' % (r['gap'], F['F_main'][2], F['F_comp'][2], F['F_cross'][2], F['F_lower'][2],
                                                                        100.*F['F_lower'][2]/F['F_main'][2] if F['F_main'][2] else float('nan')) +
                      (' %12.4g %12.4g %12.4g' % (1.e-3*F['T_main'], 1.e-3*F['T_comp'], 1.e-3*F['T_lower']) if 'T_main' in F else ''))
            if(hasT): print('Tx: pitch moment of the lower girder about the x axis through the centre (gap taper; > 0 lifts the downstream end '
                            'towards the upper girder). Without the compensation taper (--comp-taper none) Tx_comp ~ 0.')
        if(any(r.get('force') for r in allRes)):
            print('Force check (Fz on lower + Fz on upper should be ~0):',
                  ', '.join('%g mm: %.2g N' % (r['gap'], r['force']['F_lower'][2] + r['force']['F_upper'][2]) for r in allRes if r.get('force')))

        for nt in Notes(p0, gaps, _args): print(nt)
        save_results(out, allRes, ysL, xsT, xsI, sc)
        print('Results saved to %s_summary.csv (and _long, _tran, _rolloff%s%s%s csv files)' % (out, '' if _args.no_int else ', _I1x, _I1xBx',
              '' if _args.no_mp else ', _multipoles', '' if _args.no_traj else ', _traj') +
              ('; kickmaps to %s_kick_<case>.txt/.csv' % out if _args.kick else ''))
        plt = None
        try:
            plt = plot_results(out, p0, allRes, ysL, xsT, xsI, gaps, vals, sc, not _args.no_plot, _args.traj_init)
            if(_args.no_result_plots and (plt is not None)): plt.close('all') #PNG files are saved; only field and geometry windows open
            print('Plots saved to %s_scan.png, %s_analysis.png' % (out, out) + ('' if _args.no_mp else ', %s_multipole.png' % out) +
                  (', %s_taper.png' % out if any(r['taper'] for r in allRes) else '') +
                  ('' if _args.no_traj else ', %s_traj.png' % out) + ('' if _args.no_dyn else ', %s_dynint.png' % out) + (' and %s_kick_<case>.png' % out if _args.kick else ''))
        except Exception as e:
            import traceback; traceback.print_exc()
            print('Plotting skipped (' + str(e) + ')')

        if(any('xsec' in r for r in allRes)):
            print('')
            print('Cross-sectional field maps (grid step, evaluated points, time; max |B| in the air / in the material):')
            for r in allRes:
                if('xsec' not in r): continue
                X = r['xsec']
                print('  %s, gap %g mm: step %.3g mm, %.1f s; ' % (r['case']['tag'], r['gap'], X['step'], r['tXsec']) +
                      '; '.join('%s %dx%d (%d pts) %.3g / %.3g T' % ((k, len(P['h']), len(P['v']), P['nEval']) + xsec_stats(P)) for k, P in X['planes'].items()))
            try:
                fx = save_xsec(out, allRes); fp = plot_xsec(out, allRes, _args, '%s undulator, period %g mm' % (UND_TYPE, p0['per']))
                print('Cross-sectional maps saved to %s (and %d csv files %s_xsec_<case>_<plane>.csv)' % (', '.join(fp), len(fx), out))
            except Exception as e:
                import traceback; traceback.print_exc()
                print('Cross-sectional maps skipped (' + str(e) + ')')
            if(plt is None):
                import matplotlib.pyplot as plt
        f3dDone = []
        if(any('field3d' in r for r in allRes)):
            print('')
            print('3D field distribution (grid nx x ny x nz, step, evaluated points, time; max |B| in the air / in the material):')
            for r in allRes:
                if('field3d' not in r): continue
                F = r['field3d']; import numpy as np
                Bm = np.linalg.norm(F['B'], axis=3); mat = np.linalg.norm(F['M'], axis=3) > 0.02
                print('  %s, gap %g mm: %d x %d x %d, step %.3g mm, %d pts, %.1f s; %.3g / %.3g T; x %.4g..%.4g, y %.4g..%.4g, z %.4g..%.4g mm'
                      % (r['case']['tag'], r['gap'], len(F['x']), len(F['y']), len(F['z']), F['step'], F['nEval'], r['tF3d'],
                         Bm[~mat].max() if (~mat).any() else float('nan'), Bm[mat].max() if mat.any() else float('nan'),
                         F['x'][0], F['x'][-1], F['y'][0], F['y'][-1], F['z'][0], F['z'][-1]))
            try:
                f3dDone = save_field3d(out, allRes, _args)
                for tag_, files_, base_ in f3dDone: print('  %s: %s' % (tag_, ', '.join(os.path.basename(f_) for f_ in files_)))
                pvexe = ('"C:\\Program Files\\ParaView <version>\\bin\\pvpython.exe"' if os.name == 'nt' else
                         ('/Applications/ParaView-<version>.app/Contents/bin/pvpython' if sys.platform == 'darwin' else 'pvpython'))
                print('ParaView: run the written script (same arrow view, also saves a PNG):\n  %s %s_paraview.py   (or in ParaView: View > Python Shell > Run Script)\n'
                      'pyvista:  import pyvista as pv; g = pv.read(\'%s.vti\'); g.glyph(orient=\'B\', scale=\'Bmod\', factor=2).plot()' % (pvexe, f3dDone[0][2], f3dDone[0][2]))
            except Exception as e:
                import traceback; traceback.print_exc()
                print('3D field files skipped (' + str(e) + ')')
        if(f3dDone and not _args.no_display):
            r0_ = [r for r in allRes if 'field3d' in r][0]
            print('Opening the interactive 3D field window for %s (close it to continue) ...' % r0_['case']['tag'])
            show_field3d(f3dDone[0][2], r0_['field3d'], '%s %s, gap %g mm' % (UND_TYPE, r0_['case']['tag'], r0_['gap']), _args)
        if(not _args.no_geom):
            show_geometry(p0, cases[0]['gap'], out, not _args.no_display)
        if((plt is not None) and (not _args.no_plot)): plt.show()

    #End MPI
    if(radiaMPI): rad.UtiMPI('off')

def make_parser(_descr, _with_M):
    keys = '; '.join('%s: %s' % kv for kv in SCAN_KEYS.items())
    p = argparse.ArgumentParser(description=_descr, epilog='Parameters for --scan / --set: ' + keys)
    if(_with_M): p.add_argument('--M', type=int, default=4, help='number of magnets per period (>= 2; default 4)')
    p.add_argument('--nper', type=int, default=49, help='number of periods (default 49: about 1 m with the 20 mm template period)')
    p.add_argument('--gap-min', type=float, default=5., help='smallest gap [mm] (default 5)')
    p.add_argument('--gap-max', type=float, default=20., help='largest gap [mm] (default 20)')
    p.add_argument('--gap-step', type=float, default=1., help='gap step [mm] (default 1)')
    p.add_argument('--gaps', type=float, nargs='+', help='explicit list of gaps [mm] (overrides --gap-min/max/step)')
    p.add_argument('--scan', default=None, help='name of a dimension/material parameter to scan (see list below)')
    p.add_argument('--values', nargs='+', help='values of the scanned parameter')
    p.add_argument('--set', nargs='+', metavar='NAME=VALUE', help='change parameters for all cases, e.g. --set magHeight=25 magBr=1.3')
    p.add_argument('--ny-per', type=int, default=50, help='longitudinal points per period of the profile (default 50)')
    p.add_argument('--nx-int', type=int, default=21, help='number of x points for the first integral I1z(x) (default 21)')
    p.add_argument('--no-int', action='store_true', help='skip the field integrals')
    p.add_argument('--no-mp', action='store_true', help='skip the multipole analysis')
    p.add_argument('--taper-pct', type=float, default=0., help='gap taper: total gap change from entrance to exit in %% of the gap '
                   '(gap(y) = gap*(1 + P/100*y/(nper*per)); default 0); also scannable as --scan taperPct')
    p.add_argument('--taper', type=float, default=0., help='gap taper: total gap change DG [mm] from entrance to exit '
                   '(gap(y) = gap + DG*y/(nper*per); default 0; alternative to --taper-pct); also scannable as --scan taperMM')
    p.add_argument('--full-y', action='store_true', help='build the whole length even without taper (check of the y-symmetric build)')
    p.add_argument('--term', choices=['none', 'on'], default='none', help='end termination with the parameters TERM_VARS (set with --set/--scan); default none')
    p.add_argument('--term-opt', choices=['none', 'ref', 'case'], default='none', help='optimize the termination: once at --term-gap (ref) or for every case (case)')
    p.add_argument('--term-gap', type=float, default=0., help='gap of the reference termination optimization [mm] (default: smallest gap)')
    p.add_argument('--term-nper', type=int, default=0, help='periods of the model used in the termination optimization (default 0: nper if <= 4, else 3 or 4 with the same parity)')
    p.add_argument('--term-vars', nargs='+', default=None, help='termination variables to optimize (default: all); the others keep their --set values')
    p.add_argument('--term-maxeval', type=int, default=40, help='maximum objective evaluations of the Nelder-Mead search (default 40)')
    p.add_argument('--term-w-half', type=float, default=1., help='weight of the centre offset term I2half in the objective (default 1)')
    p.add_argument('--no-dyn', action='store_true', help='skip the dynamic field integrals')
    p.add_argument('--dyn-x', type=float, default=10., help='half-range of the horizontal offsets x0 for the dynamic integrals [mm] (default 10)')
    p.add_argument('--dyn-nx', type=int, default=21, help='number of horizontal offsets (default 21)')
    p.add_argument('--dyn-z', type=float, default=0., help='half-range of the vertical offsets z0 [mm] (default 0: 0.4*gap; always <= 0.45*gap)')
    p.add_argument('--dyn-nz', type=int, default=9, help='number of vertical offsets (default 9)')
    p.add_argument('--dyn-range', type=float, default=0., help='tracked range |y| <= Y [mm] (default 0: just beyond the fringe field; the tail is added as a straight-line integral)')
    p.add_argument('--dyn-ppp', type=int, default=40, help='tracking points per period for the dynamic integrals (default 40)')
    p.add_argument('--no-traj', action='store_true', help='skip the electron trajectory')
    p.add_argument('--traj-init', type=float, nargs=4, default=[0., 0., 0., 0.], metavar=('X0', 'XP0', 'Z0', 'ZP0'),
                   help="initial trajectory x0 [mm], x0' [mrad], z0 [mm], z0' [mrad] at the entrance y = -Y (default 0 0 0 0)")
    p.add_argument('--traj-ppp', type=int, default=40, help='trajectory points per period (default 40)')
    p.add_argument('--traj-range', type=float, default=0., help='trajectory from y = -Y to Y [mm] (default 0: just beyond the fringe field;'
                   ' the end field decays slowly, so the angle far downstream is -I1z(inf)/(B rho), printed as x\'(inf))')
    p.add_argument('--keff-nper', type=int, default=3, help='central periods used for the effective field (default 3; at most nper - 2)')
    p.add_argument('--keff-nh', type=int, default=15, help='number of harmonics in the effective field (default 15)')
    p.add_argument('--mp-r0', type=float, default=0., help='reference radius of the circle method [mm] (default 0: 0.4*gap; always <= 0.45*gap)')
    p.add_argument('--mp-n', type=int, default=32, help='number of points on the circle (default 32)')
    p.add_argument('--mp-xfit', type=float, default=0., help='half-range of the mid-plane polynomial fit [mm] (default 0: = r0)')
    p.add_argument('--mp-order', type=int, default=6, help='polynomial order of the mid-plane fit (>= 3; default 6)')
    p.add_argument('--comp', choices=['none', 'on'], default='none', help='force compensation arrays beside the main arrays (parameters comp*, see -h list; version l)')
    p.add_argument('--comp-type', choices=['ppm', 'hybrid'], default='ppm', help='compensation array type: ppm (Halbach, compM per period) or hybrid (iron poles + magnets)')
    p.add_argument('--comp-mode', choices=['repel', 'attract'], default='repel', help='repel (default: like poles facing) or attract (as the main arrays, check)')
    p.add_argument('--comp-opt', choices=['none', 'force'], default='none', help='optimize the compensation arrays for the smallest net force over --comp-opt-gaps')
    p.add_argument('--comp-opt-gaps', type=float, nargs='+', help='gaps of the compensation optimization [mm] (default: the scan gaps)')
    p.add_argument('--comp-opt-only', action='store_true', help='version s: with --comp-opt, write PREFIX_compopt.csv (forces per gap and the comp* values) and stop without the field scan (use with the full --nper)')
    p.add_argument('--comp-opt-nper', type=int, default=0, help='periods of the main-force model of the optimization (default 0: --nper; forces scaled to the full length)')
    p.add_argument('--comp-vars', nargs='+', default=['compBr', 'compGapOfs', 'compHeight'], choices=sorted(COMP_BOUNDS),
                   help='compensation variables to optimize (default compBr compGapOfs compHeight; compPole* only for the hybrid type)')
    p.add_argument('--comp-div', type=int, nargs=3, default=[2, 2, 3], metavar=('NX', 'NY', 'NZ'), help='subdivision of the compensation magnets (default 2 2 3; 1 1 2 overestimates the repulsion by ~9 %%)')
    p.add_argument('--comp-taper', choices=['follow', 'none'], default='follow', help='with a gap taper: the compensation arrays follow it (default) or keep the nominal gap (as versions l, m)')
    p.add_argument('--comp-w-moment', type=float, default=1., help='weight of the pitch-moment term in the compensation optimization with a taper (0: forces only; default 1)')
    p.add_argument('--comp-maxeval', type=int, default=60, help='maximum Nelder-Mead evaluations of the compensation optimization (default 60)')
    p.add_argument('--force', action='store_true', help='calculate the magnetic force between the upper and lower arrays')
    p.add_argument('--force-k', type=int, nargs=3, default=[1,1,1], metavar=('KX', 'KY', 'KZ'),
                   help='extra subdivision of each destination element for the force integration (default 1 1 1)')
    p.add_argument('--kick', action='store_true', help='calculate kickmaps (Radia FldFocKickPer)')
    p.add_argument('--kick-gaps', type=float, nargs='+', help='gaps at which kickmaps are calculated (default: all)')
    p.add_argument('--kick-range', type=float, nargs=2, default=[20., 0.], metavar=('RX', 'RZ'),
                   help='full transverse ranges of the kickmap grid [mm] (default 20 x 0.8*gap; RZ <= 0 means 0.8*gap)')
    p.add_argument('--kick-np', type=int, nargs=2, default=[21, 11], metavar=('NX', 'NZ'), help='kickmap grid points (default 21 11)')
    p.add_argument('--kick-units', choices=['T2m2', 'rad', 'microrad'], default='T2m2', help='kick units (default T2m2)')
    p.add_argument('--kick-nh', type=int, default=5, help='number of field harmonics for the kickmap (default 5)')
    p.add_argument('--kick-nps', type=int, default=40, help='longitudinal points per period for the kickmap (default 40)')
    p.add_argument('--xsec', action='store_true', help='cross-sectional field maps of the relaxed structure (planes --xsec-planes)')
    p.add_argument('--xsec-planes', nargs='+', choices=['xz', 'yz', 'yzend', 'xy'], default=['xz', 'yz', 'yzend'],
                   help='planes: xz (transverse at y = --xsec-y), yz (longitudinal, centre), yzend (longitudinal, downstream end), '
                        'xy (horizontal at z = --xsec-z); default xz yz yzend')
    p.add_argument('--xsec-comp', nargs='+', choices=['b', 'bx', 'by', 'bz'], default=['b', 'bz'], help='field components: b (|B|), bx, by, bz (default b bz)')
    p.add_argument('--xsec-gaps', type=float, nargs='+', help='gaps at which the maps are calculated (default: all)')
    p.add_argument('--xsec-y', type=float, default=0., help='y of the transverse (xz) plane [mm] (default 0: centre, field peak)')
    p.add_argument('--xsec-x', type=float, default=0., help='x of the longitudinal (yz, yzend) planes [mm] (default 0)')
    p.add_argument('--xsec-z', type=float, default=0., help='z of the horizontal (xy) plane [mm] (default 0: mid-plane)')
    p.add_argument('--xsec-yper', type=float, default=1., help='half-range of the yz and xy planes around the centre in periods (default 1)')
    p.add_argument('--xsec-yrange', type=float, nargs=2, metavar=('Y1', 'Y2'), help='y range of the yz and xy planes [mm] (overrides --xsec-yper)')
    p.add_argument('--xsec-step', type=float, default=0., help='grid step [mm] (default 0: auto from --xsec-n)')
    p.add_argument('--xsec-n', type=int, default=100, help='auto grid: cells across the larger transverse extent (default 100)')
    p.add_argument('--xsec-margin', type=float, default=5., help='air margin around the structure in x and z [mm] (default 5)')
    p.add_argument('--xsec-full', action='store_true', help='evaluate the whole planes (no use of the x and z mirror symmetries)')
    p.add_argument('--xsec-no-lines', action='store_true', help='no field lines on the maps')
    p.add_argument('--xsec-no-arrows', action='store_true', help='no magnetization arrows on the maps')
    #version p: plot layout and styles of the cross-sectional maps (all sizes in inches unless stated)
    g = p.add_argument_group('cross-section plot layout and style (version p)')
    g.add_argument('--xsec-arrange', choices=['planes-rows', 'comps-rows'], default='planes-rows', help='planes-rows: one row per plane, one column per component (default); comps-rows: the transpose')
    g.add_argument('--xsec-panel-size', type=float, default=4.0, help='panel width (planes-rows) or height (comps-rows) [in] (default 4.0); the other side follows the plane with equal axes')
    g.add_argument('--xsec-hgap', type=float, default=0.25, help='extra horizontal gap between panels [in] (default 0.25; axis labels and colorbar have their own room)')
    g.add_argument('--xsec-vgap', type=float, default=0.25, help='extra vertical gap between panels [in] (default 0.25)')
    g.add_argument('--xsec-margins', type=float, nargs=4, default=[0., 0., 0., 0.], metavar=('L', 'R', 'B', 'T'), help='extra figure margins [in] (default 0 0 0 0)')
    g.add_argument('--xsec-cbar-width', type=float, default=0.12, help='colorbar width [in] (default 0.12); its height is always the panel height')
    g.add_argument('--xsec-fontsize', type=float, default=9., help='font size [pt] (default 9); label room scales with it')
    g.add_argument('--xsec-no-title', dest='xsec_title', action='store_false', help='no figure title/legend line')
    g.add_argument('--xsec-no-panel-titles', dest='xsec_panel_titles', action='store_false', help='no titles above the panels')
    g.add_argument('--xsec-dpi', type=float, default=140., help='resolution of the image [dpi] (default 140)')
    g.add_argument('--xsec-format', choices=['png', 'pdf', 'svg'], default='png', help='file format of the figure (default png)')
    g.add_argument('--xsec-cmap', default='viridis', help='colour map of |B| (default viridis). ' + XSEC_CMAPS_HELP)
    g.add_argument('--xsec-cmap-comp', default='RdBu_r', help='colour map of Bx, By, Bz (default RdBu_r, diverging around 0)')
    g.add_argument('--xsec-crange', default='auto', help='colour range: auto (each panel, 99.5th percentile; default), shared (one range per component for all planes) or a value V [T] (|B|: 0..V, components: -V..V)')
    g.add_argument('--xsec-cscale', choices=['lin', 'log'], default='lin', help='colour scale: lin (default) or log (|B| logarithmic, components symmetric-log)')
    g.add_argument('--xsec-log-decades', type=float, default=1.e-3, help='log scale: lower end as a fraction of the maximum (default 1e-3: three decades)')
    g.add_argument('--xsec-clevels', type=int, default=0, help='number of discrete colour bands (default 0: continuous; linear scale only)')
    g.add_argument('--xsec-outline-color', default='k', help='colour of the material outline (default k = black)')
    g.add_argument('--xsec-outline-width', type=float, default=0.7, help='line width of the material outline [pt] (default 0.7; 0: none)')
    g.add_argument('--xsec-outline-m', type=float, default=0.02, help='|mu0 M| [T] above which a point counts as material (default 0.02)')
    g.add_argument('--xsec-overlay', choices=['first', 'all'], default='first', help='field lines and arrows on the first panel of each plane (default) or on all panels')
    g.add_argument('--xsec-line-density', type=float, default=1.3, help='field-line density (Matplotlib streamplot; default 1.3; 2 = about twice as many)')
    g.add_argument('--xsec-line-width', type=float, default=0.5, help='field-line width [pt] (default 0.5)')
    g.add_argument('--xsec-line-color', default='w', help='field-line colour (default w = white)')
    g.add_argument('--xsec-line-strength', choices=['none', 'width', 'color', 'both'], default='none', help='show the in-plane field strength by the line width (0.3-2 x width), the line colour (--xsec-line-cmap), both, or none (default)')
    g.add_argument('--xsec-line-cmap', default='Greys_r', help='colour map of the field lines with --xsec-line-strength color|both (default Greys_r)')
    g.add_argument('--xsec-line-arrow', type=float, default=0.6, help='size of the arrow heads on the field lines (default 0.6; 0: none)')
    g.add_argument('--xsec-b-arrows', action='store_true', help='field arrows (in-plane B) on a regular grid, in addition to or instead of the lines (--xsec-no-lines)')
    g.add_argument('--xsec-b-step', type=float, default=0., help='spacing of the field arrows [mm] (default 0: 1/24 of the larger plane side)')
    g.add_argument('--xsec-b-scale', type=float, default=0.9, help='length of the longest field arrow as a fraction of the spacing (default 0.9)')
    g.add_argument('--xsec-b-width', type=float, default=0.8, help='shaft width of the field arrows [pt] (default 0.8)')
    g.add_argument('--xsec-b-head', type=float, default=3.5, help='head size of the field arrows in shaft widths (default 3.5)')
    g.add_argument('--xsec-b-color', default='w', help='colour of the field arrows (default w)')
    g.add_argument('--xsec-b-mode', choices=['len', 'dir'], default='len', help='len: arrow length proportional to |B| (default); dir: equal length (direction only)')
    g.add_argument('--xsec-b-min', type=float, default=1.e-3, help='no field arrow where the in-plane |B| is below this [T] (default 0.001)')
    g.add_argument('--xsec-m-step', type=float, default=0., help='spacing of the magnetization arrows [mm] (default 0: about 22 x 14 arrows per plane, as before)')
    g.add_argument('--xsec-m-scale', type=float, default=0.85, help='length of the longest magnetization arrow as a fraction of the spacing (default 0.85)')
    g.add_argument('--xsec-m-width', type=float, default=1.2, help='shaft width of the magnetization arrows [pt] (default 1.2)')
    g.add_argument('--xsec-m-head', type=float, default=3.5, help='head size of the magnetization arrows in shaft widths (default 3.5)')
    g.add_argument('--xsec-m-color', default='tab:red', help='colour of the magnetization arrows (default tab:red)')
    g.add_argument('--xsec-m-mode', choices=['len', 'dir'], default='len', help='len: arrow length proportional to |mu0 M| (default); dir: equal length')
    g.add_argument('--xsec-m-min', type=float, default=0.05, help='no magnetization arrow where the in-plane |mu0 M| is below this [T] (default 0.05)')
    #version q: flux lines, shading, labels, panels with overlays, settings for the component panels
    g.add_argument('--xsec-line-style', choices=['stream', 'flux'], default='stream', help='field lines as streamlines (default) or as flux lines: contours of the flux function (out-of-plane vector potential) at equal steps, so their spacing shows |B|')
    g.add_argument('--xsec-flux-levels', type=int, default=40, help='number of flux lines (equal steps of the flux function; default 40)')
    g.add_argument('--xsec-flux-negative', choices=['dashed', 'solid'], default='dashed', help='flux lines with a negative flux function dashed (default) or solid')
    g.add_argument('--xsec-shading', choices=['nearest', 'gouraud'], default='nearest', help='colour map cells: nearest (one colour per grid cell, default) or gouraud (smooth, interpolated)')
    g.add_argument('--xsec-cbar-label', default=None, help='colorbar label of the |B| panels (default "|B| [T]"), e.g. "Magnetic flux density [T]"')
    g.add_argument('--xsec-cbar-label-comp', default=None, help='colorbar label of the Bx/By/Bz panels; {comp} is replaced by the component (default "{comp} [T]")')
    g.add_argument('--xsec-outline-alpha', type=float, default=1., help='opacity of the material outline (0..1; default 1)')
    g.add_argument('--xsec-overlay-on', nargs='+', choices=['b', 'bx', 'by', 'bz'], default=None, help='components whose panels get lines and arrows, e.g. b bz (overrides --xsec-overlay)')
    for nm_, tp_, hl_ in [('line-color', str, 'field/flux-line colour'), ('line-width', float, 'field/flux-line width [pt]'), ('b-color', str, 'field-arrow colour'),
                          ('b-width', float, 'field-arrow shaft width [pt]'), ('m-color', str, 'magnetization-arrow colour'), ('m-width', float, 'magnetization-arrow shaft width [pt]'),
                          ('outline-color', str, 'outline colour'), ('outline-width', float, 'outline width [pt]')]:
        g.add_argument('--xsec-%s-comp' % nm_, type=tp_, default=None, help='%s on the Bx/By/Bz panels (default: as --xsec-%s)' % (hl_, nm_))
    g.add_argument('--xsec-replot', default=None, metavar='PREFIX', help='only redraw PREFIX_xsec_<case>.<fmt> from the saved PREFIX_xsec_<case>_<plane>.csv with the current plot options (no calculation; --out sets another prefix for the figure)')
    p.add_argument('--field3d', action='store_true', help='3D field distribution: VTK (.vtk legacy, .vti XML) and NumPy (.npz) files, pyvista snapshot and view')
    p.add_argument('--f3d-gaps', type=float, nargs='+', help='gaps with a 3D field [mm] (default: the smallest gap)')
    p.add_argument('--f3d-region', choices=['centre', 'end', 'all'], default='centre',
                   help='y range: centre (|y| <= --f3d-yper periods), end (downstream end + fringe), all (whole device + fringe); default centre')
    p.add_argument('--f3d-yper', type=float, default=1., help='half-range of the centre region in periods (default 1)')
    p.add_argument('--f3d-yrange', type=float, nargs=2, metavar=('Y1', 'Y2'), help='explicit y range [mm] (overrides --f3d-region)')
    p.add_argument('--f3d-box', type=float, nargs=2, metavar=('HX', 'HZ'), help='half-widths in x and z [mm] (default: the structure + --f3d-margin)')
    p.add_argument('--f3d-margin', type=float, default=5., help='air margin around the structure in x and z [mm] (default 5)')
    p.add_argument('--f3d-step', type=float, default=0., help='grid step [mm] (default 0: auto from --f3d-n)')
    p.add_argument('--f3d-n', type=int, default=40, help='auto grid: cells across the larger transverse extent (default 40)')
    p.add_argument('--f3d-full', action='store_true', help='evaluate the whole grid (no use of the x and z mirror symmetries)')
    p.add_argument('--f3d-format', nargs='+', choices=['vtk', 'vti', 'npz'], default=['vtk', 'vti', 'npz'], help='file formats (default: all three)')
    p.add_argument('--f3d-no-snapshot', action='store_true', help='no pyvista PNG snapshot')
    p.add_argument('--f3d-arrow-step', type=int, default=0, help='arrows on every N-th grid point in x, y and z (default 0: auto, about 18 along the longest axis)')
    p.add_argument('--f3d-arrow-scale', type=float, default=1., help='arrow length factor (1: the 99.5th-percentile |B| spans 0.9 of the arrow spacing)')
    p.add_argument('--f3d-geo-opacity', type=float, default=0.15, help='opacity of the geometry in the 3D view and the ParaView script (0: hidden; default 0.15)')
    p.add_argument('--f3d-no-paraview', action='store_true', help='do not write the ParaView script PREFIX_field3d_<case>_paraview.py')
    p.add_argument('--energy', type=float, default=3.0, help='electron energy [GeV] for the trajectory, the dynamic integrals and kicks in rad/microrad (default 3.0)')
    p.add_argument('--ranks-per-case', type=int, default=0, help='--par split: processes per case group (default 0: processes // cases)')
    p.add_argument('--par', choices=['auto', 'gaps', 'split', 'radia'], default='auto', help='parallelization: auto (gaps if cases >= processes, else split; default), gaps (one case per process), split (process groups share each case), radia (version k: same as split, Radia MPI is not used)')
    p.add_argument('--relax-from', type=int, default=0, metavar='NS', help='version o: relax a short model of NS periods and copy its magnetization '
                   'into the full model (no full-length relaxation; same parity as --nper; not with taper, --full-y, --comp on; default 0: off)')
    p.add_argument('--relax-from-end', type=int, default=3, metavar='NE', help='--relax-from: periods at each end taken from the ends of the short model (default 3)')
    p.add_argument('--field-backend', choices=['radia', 'auto', 'cuda', 'numpy'], default='radia', help='version o: field maps (profiles, harmonics, '
                   'numeric integrals, --xsec, --field3d) with rad.Fld (default), on an NVIDIA GPU (cuda; CuPy), with NumPy (slow, for checks) '
                   'or auto (cuda if usable, else rad.Fld); validated against rad.Fld for every case')
    p.add_argument('--field-precision', choices=['fp32', 'fp64'], default='fp32', help='precision of the fast field maps (default fp32, ~2e-6 T; '
                   'numeric integrals always fp64)')
    p.add_argument('--out', default=None, help='prefix of the output files')
    p.add_argument('--no-result-plots', action='store_true', help='do not open the result windows (scan, analysis, multipoles, trajectory, taper, '
                   'dynamic integrals, kickmaps; PNGs are still saved); field windows (--xsec, --field3d) and the geometry (unless --no-display) still open')
    p.add_argument('--no-plot', action='store_true', help='do not open plot windows (PNG files are still saved)')
    p.add_argument('--no-display', action='store_true', help='do not open the interactive geometry window (VTK/PNG are still saved)')
    p.add_argument('--no-geom', action='store_true', help='do not export the geometry at all')
    return p

#*********************************All Calculations
if __name__=="__main__":
    args = make_parser('Parallel (MPI) scan of a hybrid undulator with Radia: field, roll-off, integrals, multipoles, trajectory, gap taper, dynamic integrals, end termination, force, kickmaps, cross-sectional field maps, 3D field distribution, force compensation.', False).parse_args()
    run_scan(args)
