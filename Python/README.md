# radia-id-template

Parallel [Radia](https://github.com/ochubar/Radia) models of planar in-vacuum insertion devices, from the first design to the files the beam-dynamics and beamline teams need. It covers hybrid and pure-permanent-magnet (PPM) undulators and wigglers, with or without arrays that compensate the magnetic attraction between the jaws.

The codes come from the specification work for the in-vacuum devices of SPS-II, a 3 GeV storage ring. They keep the same command-line options and output files, so results made with either set feed the same tools.

| What you get | From |
|---|---|
| Field, K, harmonics, roll-off, good-field width versus gap | run A |
| Electron trajectory: exit angle and offset | run B |
| Dynamic field integrals, focusing, magnetic force, kick maps | run C (short models scaled to full length) |
| Field quality with a fine pole mesh, cross-section maps, 3D field | run D |
| Force compensation design and its effect on the beam | steps 1a, E / E0 |
| End termination | step 1b |
| Magic fingers, steering correctors, gap feed-forward | correction/ (optional) |
| Gap taper: K spread, pitch moment | step 4 |
| elegant kick maps (UKICKMAP), U4Opt presets, taper spectra | tools/, flux/ |

## Contents

| Path | Purpose |
|---|---|
| `RADIA_HybTemplate_mpi4py.py` | hybrid device: iron poles + magnets; force compensation of ppm or hybrid type |
| `RADIA_PPMTemplate_mpi4py.py` | PPM (Halbach) device with M magnets per period (`--M`); force compensation of ppm or hybrid type |
| `radia_fastfield.py`, `radia_vtk.py` | GPU/NumPy field maps of a relaxed structure (`--field-backend`); geometry export of every run (needs pyvista; `--no-geom` switches it off) |
| `tools/RADIA_MeasureRun_a.py` | wall time and peak memory of any command |
| `tools/RADIA_ScaleLength_b.py` | scale run C (dynamic integrals, force, kick maps) from short models to the full length |
| `tools/RADIA_KickMap2Elegant_c.py` | kick maps to elegant UKICKMAP SDDS files, with CSV/PNG inspection copies and optional mesh-ripple smoothing |
| `tools/RADIA_GFRGap_a.py` | good-field region over the gap range, weighted by K² (what the beam sees) |
| `tools/RADIA_TaperSpectrum_a.py` | undulator spectrum of a gap taper from a K(gap) table |
| `tools/RADIA_EnvReport_a.py` | record of the computing environment and code checksums |
| `correction/` | optional: `RADIA_IDCorrection_b.py` (target → magic fingers → steering correctors → feed-forward), with `RADIA_MagicFinger_d.py` and `RADIA_SteeringCoils_a.py` |
| `flux/RADIA_U4OptPresets_b.py` | optional: U4Opt v3 presets (flux, brilliance, power) fitted to the Radia field versus gap |
| `examples/HYB_commands.txt`, `examples/PPM_commands.txt` | complete command sets for the workflow below, with `<placeholders>` |
| `validation/` | `run_validation.py` (cases V1–V9), `compare_runs.py` |

## Installation

Python 3.8 or later with NumPy, SciPy and Matplotlib (`pip install -r requirements.txt`).

- **Radia.** Use a compiled Radia build ([build procedure](https://github.com/hidecode221b/Radia/blob/master/Rebuilding_Radia_with_MPI.md)) on PYTHONPATH; the pip package (pip install radia) is not suited to in-vacuum undulator fields. The field codes also look in the folder named by the environment variable `RADIA_PATH` and in the current folder.
- **MPI (optional).** An MPI library (MS-MPI, Open MPI or MPICH) and `mpi4py` are needed to run several gaps in parallel with `mpiexec`. Without them, every code runs serially with `python`.
- **Optional packages.** pyvista (geometry export), cupy (GPU field maps), psutil (environment report), SciPy 1.9 or later for the magic-finger MILP (`scipy.optimize.milp`), and U4Opt v3 (flux presets).

Check the installation with `python RADIA_HybTemplate_mpi4py.py -h`. It lists every option and every parameter that `--set` and `--scan` accept.

## The two models

Both codes build the lower jaw of the device (a quarter when the symmetries allow it), complete it by mirror symmetries, relax it in Radia and evaluate the field. Every dimension and material value can be changed with `--set NAME=VALUE`, or scanned with `--scan NAME --values V1 V2 …`.

| | Hybrid template | PPM template |
|---|---|---|
| Period, length | 20 mm, `--nper 49` (about 1.0 m with the termination) | 20 mm, `--nper 49` |
| Magnetic circuit | pole W46 × H23 × L3 mm, CoFe (B(H) table from a NEOMAX datasheet); magnet W56 × H31 mm, length per/2 − poleThick − 2 × 0.05 mm | `--M 4` blocks per period (2, 4, 6, 8 …), W40 × H15 mm, length per/M − 0.05 mm |
| Magnets | NdFeB, Br 1.24 T, χ∥/χ⊥ 0.05/0.15 | the same |
| Main parameters | `per`, `poleThick`, `poleWidth`, `poleHeight`, `magWidth`, `magHeight`, `magBr`, `npx` (pole cells across x), chamfers | `per`, `magWidth`, `magHeight`, `magBr`, chamfers |
| End termination | `termP1`, `termM1`, `termDz` (end pole, end magnet, end-pole recess) | `termL1`, `termL2` (relative lengths of the two outermost magnets) |
| Default output prefix | `HybT` | `PPMT_M<M>` |

When the period changes in the hybrid, set `poleThick` too, so that the magnet length stays positive.

**Force compensation** (`--comp on`) adds arrays beside the main arrays. Their repulsion cancels the attraction between the jaws over the gap range.

- `--comp-type ppm`: Halbach rows with `compM` magnets per period, independent of the main `--M`.
- `--comp-type hybrid`: iron poles and magnets.
- Parameters: `compBr`, `compPer` (0 = main period), `compM`, `compGapOfs` (compensation gap = main gap + offset), `compWidth`, `compHeight`, `compXClear`, `compLength`, `compEnd` and `compPole*Frac`.
- `--comp-mode repel` is the default. `attract` is meant as a check.
- `--comp-opt force` optimizes the parameters for the smallest net force over `--comp-opt-gaps`. `--comp-opt-only` stops after the design and writes `PREFIX_compopt.csv`.

With repelling compensation the upper jaws of both the main and the compensation arrays are built explicitly, rather than by Radia's z-symmetry. The symmetric model forces the upper jaw to respond to the compensation field with the wrong parity, which puts a false vertical field on the beam axis. The explicit model costs about 4× the memory, so use 9-period models for the compensated runs.

## General workflow

| Step | Purpose | Model | Needed for |
|---|---|---|---|
| 0 | memory and time (`tools/RADIA_MeasureRun_a.py`) | short model; the full length once | every new device |
| 1a | compensation design: `--comp-opt force --comp-opt-only` over the gap range | full-length compensation-only model, main force from 9 periods | compensated devices |
| 1b | end termination: `--term-opt ref --term-gap <operating gap>` | 3-period optimization, 9-period check | every device |
| 2 A | gap scan: Bz0, B_eff, K_eff, harmonics, I1, I2 (on axis and versus x), multipoles | full length, about 13 gaps | all |
| 2 B | trajectory: exit angle and offset | full length, 3 gaps | all |
| 2 C | dynamic integrals, force, kick maps (±50 mm); scaled with `RADIA_ScaleLength_b.py` | 21 and 15 periods, 3 gaps | all |
| 2 CF | kick maps with the fine pole mesh (`npx=12`, 0.5 mm x step); scaled proportionally | 15 periods, 3 gaps | hybrids, for tracking |
| 2 D | field quality with the fine pole mesh, cross-sections, 3D map | 9 periods, 2 gaps | all |
| 2 E / E0 | effect of the compensation on the beam and the force, with and without | 9 periods, about 6 gaps | compensated devices |
| 3 | magic fingers, steering correctors, feed-forward (`correction/RADIA_IDCorrection_b.py`) | from A and scaled C (+ E − E0 offset) | as needed |
| 4 | gap taper: allowed range, K spread, pitch moment | 9 periods, ΔG = 1 mm | as needed |
| 5 | kick maps for elegant, presets for U4Opt, good-field region over the gap | from A and C | as needed |

Runs A–D model the main arrays alone, which is fast. The compensation enters through step 1a (force), runs E/E0 (beam effect) and step 3 (`--offset-ref <E> --offset-base <E0>`).

**Why run C is scaled.** Dynamic integrals, kick maps and the force grow linearly with the number of periods, plus a constant end part. Two lengths give both parts: Q(N) = Q(21) + (Q(21) − Q(15))/(21 − 15) · (N − 21). `RADIA_ScaleLength_b.py` applies this per gap. A kick map is computed from the central period × N, so it scales exactly in proportion, and one length is enough for it. Static integrals are set by the ends and are taken from run A.

**Kick-map grid.** `--kick-range 100 0 --kick-np 101 21` gives x = −50 … +50 mm in 1 mm steps over 0.8 × gap vertically. With the fine pole mesh use `--kick-np 201 21` (0.5 mm steps).

**Mesh ripple of hybrid kick maps.** Radia magnetizes each pole cell uniformly. The kick map therefore carries a ripple along x with period P = poleWidth / (2 npx), strongest on the rows nearest the poles (y = ±0.4 g).

- A finer pole mesh (`npx=12`) removes the ripple on the mid-plane but not on the edge rows.
- `RADIA_KickMap2Elegant_c.py --smooth-period P` replaces each kick by its average over exactly one ripple period. This cancels the ripple and changes a smooth kick only by about P²/24 times its curvature.
- PPM models have no poles and need no smoothing.

## Running

- **Write every command in full.** The end termination needs `--term on` together with its `--set` values; without `--term on` they are ignored, and the log prints "End termination: …" when it is active. Give every run its own `--out`, and `--no-plot --no-display` so that it finishes without waiting for plot windows.
- **Processes.** `mpiexec -n <n> python … --par gaps` gives each process whole gaps, so more processes help only when there are more gaps. Each process holds its own model: n ≤ usable memory / peak memory of one process (measure it in step 0), and n ≤ number of gaps.
- **Scaling with length.** Memory and time grow roughly as length^1.9 and length^2.3. The explicit compensation model needs about 3.4× the memory of a symmetric one, and a gap taper about 4×.
- **`--relax-from NS`** relaxes an NS-period model and copies its magnetization into the full length, so memory no longer grows with the length. It does not work with compensation or a taper. It leaves a small offset in I1z, which the correction step removes with a fully relaxed reference.
- **Shell.** Quote arguments that contain braces, e.g. `--out 'HybT_{N}_C'`.

The complete command sets are in `examples/HYB_commands.txt` and `examples/PPM_commands.txt`. A typical hybrid with compensation looks like this:

```
python RADIA_HybTemplate_mpi4py.py --nper 49 --gaps 6 --comp-opt force --comp-opt-only --set compM=2 compBr=1.24 --comp-opt-gaps 5 6 7 8 10 12 16 20 30 --comp-vars compGapOfs compHeight compWidth compPer --comp-maxeval 100 --comp-opt-nper 9 --no-dyn --no-traj --no-plot --no-display --out HybT_S1_comp
python RADIA_HybTemplate_mpi4py.py --nper 9 --gaps 6 --term-opt ref --term-gap 6 --no-dyn --no-traj --no-plot --no-display --out HybT_S1_term
mpiexec -n <n> python RADIA_HybTemplate_mpi4py.py --nper 49 --gaps 5 6 7 8 9 10 12 14 16 18 20 25 30 --term on --set termP1=<termP1> termM1=<termM1> termDz=<termDz> --par gaps --no-dyn --no-traj --no-plot --no-display --out HybT_49_A
```

## Output files

Each run writes `PREFIX_summary.csv` (one row per case: field, K, roll-off, integrals, multipoles, dynamic integrals, forces, compensation values, time) and the detailed tables:

- `_long.csv` (longitudinal profile), `_tran.csv`, `_rolloff.csv`
- `_I1x.csv` (I1z(x)), `_I1xBx.csv` (I1x(x)), `_multipoles.csv`
- `_dynint.csv` (dynamic integrals)
- `_kick_g<gap>.txt` (kick maps in the Radia/Elleaume text format) with CSV copies
- figures `_scan.png`, `_analysis.png`, `_multipole.png`, `_dynint.png`, `_kick_g<gap>.png`

Optional outputs are `_compopt.csv` (step 1a), cross-section maps (`--xsec`) and 3D field files (`--field3d`). `python <code> -h` lists them all. The tools read these files by prefix.

## Validation

`validation/run_validation.py` runs short cases and compares their outputs with `validation/compare_runs.py`.

- **Run location.** Start it from a folder that holds the reference codes (`RADIA_HybParallel23t_mpi4py.py`, `RADIA_PPMParallel32r_mpi4py.py`) and the Radia module.
- **Checking an installation.** Without the reference codes, run only `--only V6 V7 V8 V9`.

| Case | Check | Expected |
|---|---|---|
| V1 | hybrid, no compensation: template (per 23, poleThick 4.5) against the reference hybrid code | identical |
| V2 | hybrid with ppm compensation (explicit upper jaws) | identical |
| V3 | hybrid with hybrid compensation | identical |
| V4 | PPM, no compensation: template (per 32, 46 × 12 mm, Br 1.20 T) against the reference PPM code | identical |
| V5 | PPM with compensation: explicit upper jaws (template) against z-symmetries (reference) | close, not identical: the reference uses the symmetric model |
| V6 | PPM template, compensation on against off | field and K within 0.1 % |
| V7 | `mpiexec -n 2 --par gaps` against serial, both templates | identical (skipped without mpiexec) |
| V8 | tool chain: ScaleLength, KickMap2Elegant (smoothing), GFRGap | runs |
| V9 | compensation optimizer on the PPM template | runs, writes `_compopt.csv` |

```
python radia-id-template/validation/run_validation.py --list
python radia-id-template/validation/run_validation.py --only V1 V4 --dry-run
python radia-id-template/validation/run_validation.py
```

## Compatibility with the SPS-II codes

| Template | SPS-II code | Template equals it with |
|---|---|---|
| `RADIA_HybTemplate_mpi4py.py` | `RADIA_HybParallel23t_mpi4py.py` (0.24t), `RADIA_HybParallel20t_mpi4py.py` | `--set per=23 poleThick=4.5` (23t); the defaults (20t) |
| `RADIA_PPMTemplate_mpi4py.py` | `RADIA_PPMParallel32r_mpi4py.py` (0.20r) | `--set per=32 magWidth=46 magHeight=12 magBr=1.20`, no compensation; with compensation the template uses the explicit upper jaws of 23s/23t |
| tools, correction, flux | the same files, generic defaults; `RADIA_U4OptPresets_b.py` takes the devices and the ring on the command line | — |

The scan and analysis code is identical line for line in both templates, and identical to the SPS-II codes. Only the device definition, the defaults and the PPM compensation build differ.

## License and citation

BSD 3-Clause License (`LICENSE`). Radia is developed at the ESRF and is distributed under its own license. If you use these codes in a publication, please cite Radia (O. Chubar, P. Elleaume, J. Chavanne, J. Synchrotron Rad. 5 (1998) 481) and this repository.
