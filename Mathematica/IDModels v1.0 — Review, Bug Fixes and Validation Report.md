# IDModels v1.0 — Review, Bug Fixes and Validation Report

Nov 28, 2026 · @Hideki

## Summary

The v0.7 notebook was split into a package (IDModels.wl, 840 lines) and a driver notebook (IDModels\_Driver.nb, 16 sections). All 15 model variants now come from one builder, and nine bugs were fixed. The new geometry matches the original block for block, except where a bug was deliberately fixed.

- **Files** (in your radia\_math folder, next to the original, which is unchanged): IDModels.wl, IDModels\_Driver.nb, IDModels\_validation.zip.
- **Biggest physics fixes:** the force target was an un-relaxed copy (or both girders in the even models). The per-period kick map integrated outside the magnet (0.03 % of the central ∫Bz²). The magic-finger optimiser had sign, kernel and placement errors.
- **Biggest speed-ups:** the 3D map needed 74,115 build+solve cycles and now needs 1 solve. The field integral vs x went from 21 solves to 1. Scans, field maps, kick maps and force can run in parallel on 8 kernels.
- **Reference values** from an independent solver (no Radia), default model at 5.2 mm gap: Bz0 ≈ 0.95–0.98 T, K ≈ 1.7, Fz ≈ −580 N on the upper girder.
- **Not done here:** this sandbox has no Mathematica or Radia, so nothing was run in Radia. Sec. 15 of the notebook carries the checks to run on your PC.

## Your validation run (Radia 4.32, 8 kernels)

The serial results confirm the refactor: the field matches the independent reference, the quarter and full models agree to 3×10⁻⁶, and no model has duplicate objects. Every parallel call failed, because the master's Radia link was copied into the sub-kernels. v1.0.1 fixes this. Sections 5–14 were not run.

| Check | Result | Verdict |
| --- | --- | --- |
| Build, Odd\_pole\_C, subDiv 6 | 9 poles, 85.5 mm, 54 objects, 69,984 DOF, 0 duplicates | OK |
| Solve (4) | 1,108 s, 436 iterations, stability 0.0003 T, max \|M\| 2.29 T | converged |
| Central field (4) | Bz0 = 0.9757 T, peak 0.9904 T, K = 1.731 | within the 0.95–0.98 T reference |
| A vs C, subDiv 3 (15.1) | Bz0 0.957516 vs 0.957520 T (3.4×10⁻⁶); Fz −703.18 vs −702.82 N (5×10⁻⁴) | symmetry handling validated |
| Duplicates, all 15 models (15.2) | 0 everywhere; odd 5 poles / 47.5 mm, even 4 / 38 mm, FCS rows 148–152 mm | OK |
| Parallel share (4.1), 3D map (15.4) | “LinkObject\[…Radia.exe, 460, 15\] has an invalid LinkObject number”; parallel map returned $Failed | failed, fixed in v1.0.1 |
| Serial vs parallel scan (15.4) | idScan stayed unevaluated: scanPars is defined in Sec. 12, which was skipped | notebook fixed |
| 3D map, serial (15.4) | 31×81×5 points in 137.9 s from one solve | OK (v0.7 would need 37,665 solves) |

Segmentation study (15.3, model C):

| subDiv | Solve time \[s\] | Bz0 \[T\] |
| --- | --- | --- |
| 1 | 0.02 | 0.8641 |
| 2 | 0.88 | 0.9604 |
| 3 | 10.4 | 0.9642 |
| 4 | 62.7 | 0.9568 |
| 6 | 1,113 | 0.9757 |

What this means:

- **Accuracy:** from subDiv 2 on, Bz0 stays within ±1 %, but it is not monotone (0.957 at 4, 0.976 at 6). Uniform cubes do not resolve the pole tip well. Use finer z-segmentation in the poles instead, e.g. "np" -> {3, 3, 8}, "nm" -> {2, 3, 2}, and check convergence on those.
- **Cost:** solve time grows about 18× per subDiv step above 3. For studies, use Odd\_pole\_A, which gives the same answer (15.1) with about 8× fewer unknowns. Keep Odd\_pole\_C for error and misalignment runs.
- **Force:** Radia gives Fz = −703 N at subDiv 3. My independent estimate was ≈ −580 N, but that solver capped iron permeability and used a coarser mesh, so I trust the Radia value. Sec. 10 and 10.1 (energy vs Maxwell stress, old vs new target) are still to run.

The parallel failure and its fix:

- With the default $DistributedContexts ("Global\`"), each parallel call copied the master's rad\* definitions into the sub-kernels. Those definitions point to the master's Radia link, which the sub-kernels cannot use.
- idParallelSetup now sets $DistributedContexts = None and checks that Radia answers in every kernel. idParallelShare refuses to run if a kernel's link is broken.
- 15.4 now defines scanPars itself.
- Own helper functions for parallel use: define them with ParallelEvaluate\[f\[x\_\] := …\], not DistributeDefinitions.
- Files: IDModels.wl (updated in place) and IDModels\_Driver\_v1.0.1.nb. Your run notebook is untouched.

Next run: start a fresh kernel session, then run 1, 1.1, 2, 3, 4, 4.1, 10, 10.1 and 15.4.

## Validation runs v1.0.1 to v1.1.3

Fifteen runs on the PC (Odd\_pole\_C, gap 5.2 mm, subDiv 6, 8 kernels) took the package from a broken parallel layer to a fully validated workflow in v1.1.3. Every run reproduced the same solve: Bz0 = 0.97569 T, K = 1.731, 436 iterations. The open problems were all in the parallel layer and the kick maps.

| Run | What the run showed | Fix in the next version |
| --- | --- | --- |
| v1.1.3 | Kick-map calibration agrees to 1 % (kick x 0.998, kick z 1.009) | Final |
| v1.1.2 | 11.3 completes in minutes; vertical calibration spoiled by the z = ±2 mm rows of the reference map (ratio 20) | Calibration grid z ±1.5 mm, reference at 0.5 mm step; field-integral map exported |
| v1.1.1 | Crash during 11.3 (34 000 radFldInt calls) | Field-integral kick map from one radFldLst per line; reference map parallel |
| v1.1.0 | Full-length map completes; x axis of its files wrong; 11.3 still running after 47 min | Global x grid in strip maps; 11.3 parallel |
| v1.0.11 | Session crashed, notebook unsaved | Autosave, solved-device checkpoint (idSaveDevice / idLoadDevice), job time limit, light graphics |
| v1.0.10 | Radia Error000 on full-length maps through every route | Real cause: L computed from per, undefined when Sec. 5 is skipped; numeric argument checks |
| v1.0.5 to v1.0.9 | Safety tests: one-period maps crash Radia.exe only for x ±100 mm; all full-length probes pass | x range limited to ±50 mm; kick maps kept in sub-kernels with automatic restart |
| v1.0.3, v1.0.4 | Share works; Radia.exe in the master crashes in the kick map; share check compared floats exactly | Kick maps moved to sub-kernels; tolerant device fingerprint |
| v1.0.2 | Old idParallelShare survived a package reload in the same kernel | Package clears its symbols on load |
| v1.0.1 | Parallel scans work (5.3x); device copy to sub-kernels fails (radUtiDmpPrs needs a byte string) | Dump transferred through a file, as Radia's RadUtiSave/RadUtiLoad |

The kick-map "crashes" reported between v1.0.6 and v1.0.9 were mostly the undefined per (an immediate Error000), labelled as crashes by the package. Only the one-period map at x ±100 mm really stops Radia.exe.

## Validated results (v1.1.3)

All analyses run end to end in v1.1.3 without errors, and the two kick-map methods agree to within 1 %.

| Analysis | Result | Time |
| --- | --- | --- |
| Solve (subDiv 6) | Bz0 0.97569 T, peak 0.99036 T, K 1.731 | 900 to 1220 s |
| Checkpoint save | Checkpoint\_Odd\_pole\_C.rad (19.6 MB) | seconds |
| Share with 8 sub-kernels | Field check OK (relative tolerance 1e-9) | 10 to 14 s |
| Gap scan, 4 gaps (subDiv 3) | 5.3x faster than serial, max difference 1e-7 T | 7.6 s |
| Force on upper girder | Fz -765.86 N, parallel identical, 4.9x faster | 488 s |
| 3D field map, 24 705 points | Matches serial to 2e-8 T, 6.5x faster | 34 to 41 s |
| Kick map, one period (x ±30, z ±2 mm) | Vertical focusing 3.68e-5 T²m² at z = 1 mm; thin-lens estimate 3.7e-5 | 6 min |
| Kick map, full length (x ±30, z ±1.5 mm) | Kick x odd in x to 2e-8; focusing 1.16x the 4-period map (9 poles + ends) | 7 min |
| Kick map from field integrals (x ±30, z ±1.5 mm) | Exported as \*\_FI\_T2m2.dat | 409 s |

Calibration of the field-integral map against radFldFocKick (x ±10 mm, z ±1.5 mm, reference at 0.5 mm step):

| Quantity | Ratio FocKick / field integral | Residual |
| --- | --- | --- |
| Kick x | 0.998 | 8.6 % |
| Kick z | 1.009 | 9.8 % |
| Kick z, rows z = ±0.5 and ±1 mm | 1.052 | 0.9 to 1.8 % |
| Potential | 9.5e4 (units factor; set uFac -> 95275) | 3.0 % |

Known limits:

- One-period kick map: x within ±50 mm; x ±100 mm stops Radia.exe (refused unless Force -> True).
- Full-length kick map: z within ±1.5 mm at a 1 mm longitudinal step; at z = ±2 mm the step is too coarse near the poles.
- A restored checkpoint keeps und and top but not the material keys, so Sec. 6 needs a fresh build.
- Fz by Maxwell stress on the mid-plane (-616 N) is 20 % below the energy method (-766 N); not yet resolved.

## New structure

The package holds all physics and no global state. The notebook only sets parameters, calls functions and plots or exports results. That is why the same call behaves identically on the master kernel and on every sub-kernel.

1. **Parameters:** one Association from idDefaults\[\]. Change it with idSet\[pars, key -> value\]. Automatic entries (pole length, half gaps, FCS poles, segmentation) are derived by idDerive\[\], and idCheck\[\] warns about degenerate inputs.
2. **Build:** idBuild\[pars\] replaces the 15 wig\[\] cells. It uses a single layout engine (the y bookkeeping of poles and half-magnets for odd and even pole numbers) and returns a device Association with und, top (the force target), lengths and pole counts.
3. **Solve and analyse:** idSolve, idCentralField, idPeakField, idFieldProfile, idFieldIntegralX, idTrajectory, idForce, idKickMapPeriod, idKickMapFull, idKickMapFI, idFieldMap3D.
4. **Parallel:** idParallelSetup\[8\] loads Radia and the package in each kernel. idParallelShare\[dev\] copies the solved device by binary dump. idScan rebuilds and solves inside the sub-kernels.
5. **Compensation:** idCheckerGrid, idGreedyCompensate, idApplyFingers.

| Model | Family | Pole / magnet shape | FCS |
| --- | --- | --- | --- |
| Odd\_pole\_A, Odd\_pole\_B | Quarter + mirror symmetries | A top chamfer; B bottom chamfer + clamp | none |
| Odd\_pole\_A\_2m | Quarter main array + explicit FCS rows | A | vertical PPM rows at ±x |
| Odd\_pole\_C, Odd\_pole\_D | Full (errors possible) | A; D = Proterial polygon magnets | none |
| Odd\_pole\_C\_2m / C\_2h | Full | A | vertical PPM rows / hybrid rows at ±x |
| Odd\_pole\_C\_1m4, 1s2, 1m2, 2m2 | FCS rows only (tests) | — | Halbach or vertical rows |
| Even\_pole\_A, B / C, D | Quarter / Full | as above | none |

Renamed or changed parameters:

- gapoffset is now split into dzPole and dzMagnet. The old code applied it to poles in some models and to magnets in others.
- sdsy (relative, multiplied a zero spacing) is replaced by sddy, an absolute y error in mm.
- The PPM FCS row length is now fcsLength. lms\[\[2\]\] keeps only its hybrid meaning (2× block length), so lms={26,6,12.5} by default.
- Old file names are kept (Field\_y\_…, Kickmap\_…, Trajectory\_…), and each exported table gets a header row with units.

## Bugs found and fixed

The force, kick-map and magic-finger bugs change results. The rest only affect specific models or edge cases. Rows 1–3 were confirmed from the Radia reference guide or by simulation, and Sec. 10.1 of the notebook re-checks row 1 in Radia.

| # | Where | Problem | Impact | Fix |
| --- | --- | --- | --- | --- |
| 1 | Force, C/D/FCS models | undfrc = radObjCutMag\[und,…\] is made inside wig\[\], before RadSolve. The cut creates new objects, so poles keep M = 0 and magnets stay at remanence. | Pole forces (the dominant part in a hybrid) are missing | Force target = the relaxed upper-girder pieces |
| 2 | Kick map per period | radFldFocKickPer integrates ONE period from y1 = −per·NumPer. That is −76 mm for a 43 mm half-length. | ∫Bz² is 0.03 % of the central period, so kicks are about 0 | y1 = −per/2 (central period) |
| 3 | GreedyCompensate | The kernel included the whole undulator, used residual − K (wrong sign), placed the last-tested candidate, ignored the measured input and leaked Radia objects | On synthetic data: rms 0.0219 → 0.0187 with 10 fingers | Kernel of the finger alone, cached; residual + K; best candidate placed; target = model or measured |
| 4 | Even A/B/C/D | RadMatNdFeB\[mt\] with mt undefined | No magnet material applied | mmmt |
| 5 | Even C/D force | undfrc = {pole, magnet} holds both girders | Fz ≈ 0 | upper girder only |
| 6 | C\_2m | magnet0s/magnet1s added to und twice | 19 of 110 FCS blocks counted twice (one quadrant row) | removed |
| 7 | C\_2h | Centre pole of the −x hybrid rows added twice; ys+=lm\[\[2\]\]/4 used instead of lms | Duplicate iron; wrong spacing when lms≠lm | fixed |
| 8 | Unit models (NumPer=0) | Centre pole (odd) or end group (even) duplicated; A skipped the lower girder | Iron counted twice | both girders, no duplicates |
| 9 | Geometry details | Even-D polygon typo (−a, y+L−c); C end magnet used sx\*sp1; A\_2m crashed for NumPer≤1; even total length counted an unused end group (57 vs 38 mm) | Small geometry or reporting errors | fixed |

Also fixed:

- Scan cells used AFK502 and Br = 1.34 while the main cells used the M(H) table and Br = 1.24. Scans now inherit pars.
- magicMag clobbered the global loop variable i.
- The A\_2m force target had a different name (undfrc1), so the force scan silently used a stale object.

## Performance

Most of the speed-up comes from not re-solving when the geometry does not change, not from more cores. The counts below are exact. Wall-clock times have to be measured on your PC with Sec. 15.4.

| Task | v0.7 | v1.0 |
| --- | --- | --- |
| 3D field map, 61×81×5 grid | 74,115 build+solve (F\[\] called 3× per point) | 1 solve + 305 radFldLst lines, parallel over 8 kernels |
| Field integral vs x (21 points) | 21 build+solve | 1 solve, optional parallel |
| Magic fingers | full-undulator field integral per probe, per candidate, per iteration | one small-magnet kernel per position, reused for both polarities; loop is pure arithmetic |
| Parameter scans | serial, or parallel through DistributeDefinitions of globals | ParallelMap, each point built from pars inside its kernel; master device untouched |
| Force | serial | idForceParallel splits destination pieces (exact, since force is additive) |
| Kick maps | parallel strips (period map only had overlap) | both maps use overlapping strips, with a serial fallback |

Every parallel function falls back to serial with a message when no kernels are running.

## Validation

The refactored geometry is identical to v0.7 for every model, and the independent physics checks agree with known scalings to within 2–8 %. Three tests were run without Radia; the scripts are in IDModels\_validation.zip.

**1. Geometry equivalence.** Both the original wig\[\] cells and IDModels.wl were run under a Radia mock (Mathics), which records every block. Each result was then compared with fingerprints that do not depend on how blocks are split:

- B from all magnets at their initial magnetisation, at 290 points
- B from all iron pieces with a fictitious M = (0, 0, 1)
- volumes and lengths

| Models | Result |
| --- | --- |
| Odd A, B, C, D (NumPer 2–3, ending 0 and 1); Even A, B, C (ending 1) | identical, max relative difference ≤ 3×10⁻¹⁴ |
| FCS rows 1m4, 1s2, 1m2, 2m2 | identical (old code reported wrong lengths: 192/148 mm vs 132/104 mm) |
| A\_2m | main array identical; FCS row now 9 blocks per quadrant (was 8) so its length matches C\_2m |
| C\_2m, C\_2h, Even D, unit models | differ only by the duplicate and typo fixes in Bugs rows 6–9 |
| Even C/D force target | differs by the fix in row 5 (old target held both girders) |

**2. Independent physics.** A separate collocation solver uses analytic polyhedron fields, the same M(H) table and NdFeB χ∥ = 0.06, χ⊥ = 0.17. It was run on the A/C geometry (NumPer 4). The table compares it with the Elleaume hybrid fit B = 3.694·exp(−5.068 g/λ + 1.52 (g/λ)²):

| Gap \[mm\] | Bz0 solver \[T\] | Elleaume fit \[T\] |
| --- | --- | --- |
| 5.2 | 0.953–0.978 | 1.034 |
| 7 | 0.661 | 0.702 |
| 10 | 0.382 | 0.391 |
| 15 | 0.161 | 0.174 |

- The 5.2 mm range spans segmentations from 2×2×5 to 3×3×8 per pole layer. The solver caps iron χ at 120–400 (≈2 % low).
- Fz on the upper girder at 5.2 mm is ≈ −580 N, from Maxwell stress on the mid-plane.
- Halbach PPM row (1m4, Br 1.24 T, gap 3.4 mm, λ 16 mm): 1.121 T vs 1.137 T from the infinite-width formula. With fcsMode = 1, Bz on axis vanishes as expected.

**3. Magic-finger algorithm.** On a synthetic target with Gaussian kernels:

- Corrected greedy (Python reference): rms 0.0219 → 0.0017 T·mm with 5 fingers.
- idGreedyCompensate (mocked kernels): reproduces this exactly.
- Original logic: only 0.0187 after 10 fingers, and its internal residual drifted to 0.123.

Finally, every notebook cell and the package parse without syntax errors.

## Decisions to confirm and next steps

Six choices kept or changed v0.7 behaviour where your intent was unclear. Please confirm or reverse them.

- [ ] HYB FCS rows have no array factor on My (top and bottom have the same sign, so they repel). This is kept as in v0.7; "fcsHybSymmetry" -> "Attractive" switches it.
- [ ] The unit model (NumPer = 0, ending = 0) in model A now has both girders. v0.7 skipped the z-mirror.
- [ ] With ending = 0, the half end magnet sits one air gap sp\[\[2\]\] after the last pole. C/D used 2·sp\[\[2\]\]; this only matters when sp\[\[2\]\] ≠ 0.
- [ ] HYB FCS magnets use the FCS segmentation and colour (nms, cms) instead of the main nm, cm.
- [ ] Model D: corner chamfer chmkCorner defaults to chmk\[\[1\]\] = 3 mm, which equals the block length lm\[\[2\]\]/2 and makes degenerate polygons. idCheck stops the build; set e.g. "chmkCorner" -> 1.
- [ ] The "side field" print now uses the FCS row centre (lm1/2 + lms1/2 + sps1 = 49 mm). v0.7 used sp1, giving 39 mm.

On the PC (Mathematica 15 + Radia):

1. Open IDModels\_Driver.nb from the radia\_math folder and run Sec. 1–4 serially first. Then run idParallelSetup\[8\] and idParallelShare\[dev\].
2. Run Sec. 15. Model A vs model C (with matched mesh) should agree to the solver precision, and no model should report duplicates. Compare Bz0 and Fz with the reference values in Validation.
3. Run Sec. 10.1 to see the old cut-before-solve force next to the new one in Radia itself.
4. If any cell fails (Radia 4.32 argument forms, VectorFieldPlots, export formats), send me the message and I will patch the package.
