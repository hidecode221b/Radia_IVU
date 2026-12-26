(* ::Package:: *)

(* =====================================================================================
   IDModels.wl  --  Radia model library for hybrid (HYB) and pure-permanent-magnet (PPM)
                    insertion devices, incl. magnetic force-compensation (FCS) arrays.

   Version 1.1.3 (refactored from Example#3hyb19_noc_pgn_nos_for_mgc_wok_mpi.nb, v0.7)
   Target      : Mathematica 15, Radia 4.32 (Windows), up to 8 parallel sub-kernels

   Conventions
     units        mm, T, T*mm, N (Radia defaults)
     axes         x = horizontal (transverse), y = longitudinal (beam), z = vertical (gap)
     array  a     +1 = upper girder (z>0), -1 = lower girder (z<0)
     side   s     +1 = downstream half (y>0), -1 = upstream half (y<0)
     trans  t     +1 / -1 = FCS row at +x / -x
     All geometry is driven by ONE parameter Association (see idDefaults[]). Nothing in this
     package reads or writes global variables, so the same call works identically on the
     master kernel and on every parallel sub-kernel.

   Load order (master kernel)
     <<Radia`;                         (* must be loaded first *)
     Get["...\\IDModels.wl"];
   ===================================================================================== *)

(* v1.0.3: clear old definitions so that re-loading the package in a running kernel cannot leave
   definitions of an earlier version active (in v1.0.2 the old one-argument idParallelShare survived a reload). *)
Quiet[Unprotect["IDModels`*", "IDModels`Private`*"]; ClearAll["IDModels`*", "IDModels`Private`*"]];
BeginPackage["IDModels`"];

(* Radia (init.m) defines its symbols in Global`. Make them visible inside this package. *)
If[Names["Global`radObjCnt"] === {},
  Print["IDModels: Radia is not loaded. Evaluate <<Radia` before loading IDModels.wl"]];
$ContextPath = DeleteDuplicates[Append[$ContextPath, "Global`"]];
(* make sure every Radia symbol used below resolves to Global` (never to a private copy) *)
Scan[Symbol["Global`" <> #] &, {"RadMatAFK1", "RadMatAFK502", "RadMatNdFeB", "RadMatSteel37", "RadMatSteel42",
   "RadMatXc06", "RadSolve", "RadTrfZerPara", "RadTrfZerPerp", "radFld", "radFldEnrFrc", "radFldFocKick",
   "radFldFocKickPer", "radFldInt", "radFldLst", "radFldPtcTrj", "radMatApl", "radMatSatIso", "radObjAddToCnt",
   "radObjCnt", "radObjCntStuf", "radObjDegFre", "radObjDivMag", "radObjDrw", "radObjDrwAtr", "radObjMltExtPgn",
   "radObjMltExtRtg", "radUtiDel", "radUtiDelAll", "radUtiDmp", "radUtiDmpPrs"}];

(* ------------------------------ public symbols ------------------------------------- *)
idDefaults::usage = "idDefaults[] returns the default parameter Association (IVU-type hybrid, 19 mm period, 5.2 mm gap).";
idSet::usage = "idSet[pars, key -> value, ...] returns pars with the given keys replaced (pure, no side effects).";
idDerive::usage = "idDerive[pars] resolves all Automatic entries (pole length from period, half gaps, FCS dimensions, segmentation ...).";
idCheck::usage = "idCheck[pars] prints warnings for non-physical or degenerate parameter combinations and returns True if no fatal problem was found.";
idModels::usage = "idModels[] lists the available model names; idModels[name] gives the model description.";
idBuild::usage = "idBuild[pars] builds the Radia geometry of the model pars[\"model\"] and returns a device Association with keys \"und\" (whole device), \"top\" (upper girder, force target), \"halfLength\", \"length\", \"nPoles\", \"lengthFCS\", ...";
idSaveDevice::usage = "idSaveDevice[dev, file] writes the SOLVED device (Radia binary dump of und + top) and its parameters to file.rad / file.m, so that a crashed session can resume without re-solving.";
idLoadDevice::usage = "idLoadDevice[file] restores a device saved with idSaveDevice in the current kernel (seconds instead of a full solve). Load Radia and IDModels first.";
$idJobTimeLimit::usage = "$idJobTimeLimit: time limit [s] for one sub-kernel kick-map job (default 3600); a job that exceeds it returns $Failed instead of blocking the session.";
idSolve::usage = "idSolve[dev, prec:0.0003, maxIter:5000] relaxes the device and returns an Association with timing and convergence data.";
idSummary::usage = "idSummary[dev] prints the model summary (lengths, pole counts, dimensions).";
idCentrePoint::usage = "idCentrePoint[dev] the reference point on axis: {0,0,0} (odd pole number) or {0,-per/4,0} (even).";
idCentralField::usage = "idCentralField[dev] gives Bz at the device centre (at y=-per/4 for an even number of poles).";
idPeakField::usage = "idPeakField[dev, n:201] gives max|Bz| on axis over the central period.";
idKValue::usage = "idKValue[B, per] = 0.09336 B[T] per[mm].";
idFieldProfile::usage = "idFieldProfile[dev, \"y\"|\"x\", {u1, u2, du}, comp:\"bz\", {x0,y0,z0}] returns {{u, B}} along a line (uses radFldLst).";
idFieldIntegralX::usage = "idFieldIntegralX[dev, xs, {y1,y2}, comp:\"ibz\", z:0, mode:\"inf\"] returns {{x, I1}} (single solve; optionally parallel).";
idTrajectory::usage = "idTrajectory[dev, E_GeV:3.0, np:1001] returns {{y, x, x', z, z'}} over the device length plus margins.";
idForce::usage = "idForce[dev, k:{1,1,4}] returns {Fx,Fy,Fz} [N] acting on the upper girder (incl. its FCS rows).";
idForceParallel::usage = "idForceParallel[dev, k] splits the force computation over sub-kernels (force is additive over destination pieces).";
idKickMapPeriod::usage = "idKickMapPeriod[dev, opts] wraps radFldFocKickPer (one central period, multiplied by the number of periods).";
idKickMapFull::usage = "idKickMapFull[dev, opts] wraps radFldFocKick over the full device length.";
idKickTestFull::usage = "idKickTestFull[dev] runs six small full-length radFldFocKick maps concurrently in the sub-kernels (grid size, longitudinal step, strip offset) and restarts the sub-kernels if Radia.exe stopped in any of them.";
idKickTest::usage = "idKickTest[dev] runs small radFldFocKickPer / radFldFocKick maps, each in its own sub-kernel, to find which settings Radia.exe survives (the master kernel is never at risk).";
idKickMapFullParallel::usage = "idKickMapFullParallel[opts] parallel version of idKickMapFull over x-strips (device must be shared with idParallelShare first).";
idKickMapPeriodParallel::usage = "idKickMapPeriodParallel[opts] parallel version of idKickMapPeriod over overlapping x-strips.";
idFieldMap3D::usage = "idFieldMap3D[dev, {x0,dx,nx}, {y0,dy,ny}, {z0,dz,nz}, Parallel->False] returns {{{x,y,z},{bx,by,bz}}...} from ONE solved device.";
idScan::usage = "idScan[pars, key|{key,index}, values, measure, Parallel->True] rebuilds+solves the device for every value and returns {{value, measure[dev]}}.";
idParallelSetup::usage = "idParallelSetup[n:8] launches up to n sub-kernels and loads Radia + IDModels in each.";
idParallelRestart::usage = "idParallelRestart[dev, n:8] closes all sub-kernels (e.g. after a Radia.exe crash in one of them), launches n new ones and shares dev again.";
idKickRegion::usage = "idKickRegion[dev] gives {x, z} of the nearest FCS-row faces: kick-map points with |x| >= x and |z| >= z lie in or on the FCS magnets (Radia.exe stopped on such grids).";
idParallelShare::usage = "idParallelShare[dev, Method -> Automatic|\"Dump\"|\"Rebuild\"] copies the solved device (und, top) into every sub-kernel and checks the field against the master; returns the number of kernels ready (0 = failed).";
idOutDir::usage = "idOutDir[] directory used by idExport (notebook directory if available, else current directory). Set $idOutDir to override.";
$idOutDir::usage = "$idOutDir: output directory override for idExport (Automatic = notebook directory).";
idFileStem::usage = "idFileStem[tag, dev, fields] builds the legacy file names, e.g. Field_y_<model>_p009_n6_g5.2 ...";
idExport::usage = "idExport[name, data, header:None] writes a table (Prepends the header row) to idOutDir[].";
idKickMapFI::usage = "idKickMapFI[dev, {rx,nx}, {rz,nz}, {y0, L, n}, Parallel->True, \"kFac\"->-1/2] kick map from first field integrals (focusing potential Phi = Int (I1x^2+I1z^2) dy, kicks = kFac dPhi/dx, kFac dPhi/dz); output layout as radFldFocKick.";
idKickTable::usage = "idKickTable[mat, xs, zs, title] builds the exported kick-map table layout (title row, x row, z column).";
idCylinderMagnet::usage = "idCylinderMagnet[L, R, nphi, nz, {x0,y0,z0}, {mx,my,mz}] creates an extruded-polygon cylinder magnet (axis along z, bottom at z0).";
idCheckerGrid::usage = "idCheckerGrid[{xmin,xmax,dx}, {ymin,ymax,dy}, {zmin,zmax,dz}, Br] candidate magic-finger positions (staggered rows, upper and lower, +/-Br).";
idGreedyCompensate::usage = "idGreedyCompensate[dev, xs, candidates, opts] greedy magic-finger placement minimising the residual field integral I1z(x).";
idApplyFingers::usage = "idApplyFingers[dev, placements, pars] adds placed magic fingers to the device container (re-solve afterwards).";
idDeviceInfo::usage = "idDeviceInfo[dev] returns counts of Radia objects, degrees of freedom and a duplicate-object check.";
idMaterialCurve::usage = "idMaterialCurve[pars] returns the pole-material table {H[T], M[T]} in use (Automatic table or named Radia steel).";
idDrawDevice::usage = "idDrawDevice[dev, opts] returns Graphics3D of the device.";

Begin["`Private`"];

(* ===================================================================================
   1. PARAMETERS
   =================================================================================== *)

(* default pole material: M(H) table of the original notebook (H in A/m, M in T) *)
$poleH = {0.8, 1.5, 2.2, 3.6, 5, 6.8, 9.8, 18, 28, 37.5, 42, 55, 71.5, 80, 85, 88, 92, 100, 120,
   150, 200, 300, 400, 600, 800, 1000, 2000, 4000, 6000, 10000, 25000, 40000};
$poleM = {0.000998995, 0.00199812, 0.00299724, 0.00499548, 0.00699372, 0.00999145, 0.0149877,
   0.0299774, 0.0499648, 0.0799529, 0.0999472, 0.199931, 0.49991, 0.799899, 0.999893, 1.09989,
   1.19988, 1.29987, 1.41985, 1.49981, 1.59975, 1.72962, 1.7995, 1.89925, 1.96899, 1.99874,
   2.09749, 2.19497, 2.24246, 2.27743, 2.28958, 2.28973};

idDefaults[] := <|
  (* ---- model selection ---- *)
  "model" -> "Odd_pole_C",        (* see idModels[] *)
  (* ---- general ---- *)
  "gap" -> 5.2,                   (* magnetic gap [mm] *)
  "NumPer" -> 4,                  (* number of half-period units per side (poles = 2 NumPer + 1 for odd models) *)
  "per" -> 19.,                   (* period [mm] *)
  "ending" -> 0,                  (* 0: half-magnet termination, 1: full magnet + end pole + half magnet *)
  "subDiv" -> 6,                  (* default segmentation (used by nm, np, nms when Automatic) *)
  "sp" -> Automatic,              (* {dx, dy, half gap}; Automatic = {0, 0, gap/2}. sp[[2]] = air gap between blocks *)
  "dzPole" -> 0.,                 (* extra vertical retraction of poles from the gap [mm] (replaces 'gapoffset') *)
  "dzMagnet" -> 0.,               (* extra vertical retraction of magnets from the gap [mm] *)
  (* ---- main magnets: {width x, 2*block length y, height z} ---- *)
  "lm" -> {52., 6.0, 20.5},
  "nm" -> Automatic, "cm" -> {0, 1, 1},
  (* ---- main poles: lp[[2]] Automatic = (per - 2 lm[[2]])/2 ---- *)
  "lp" -> {42., Automatic, 14.},
  "np" -> Automatic, "cp" -> {1, 0, 1},
  "chp" -> {3., 0., 3.},          (* pole chamfer {x, y, z} *)
  "chmk" -> Automatic,            (* magnet chamfer {x, y}; Automatic = chp[[1;;2]] *)
  "chmkCorner" -> Automatic,      (* corner chamfer of model-D polygons; Automatic = chmk[[1]] *)
  "clamp" -> 5.,                  (* model B: clamp flange [mm] *)
  "lep" -> Automatic,             (* end pole; Automatic = lp *)
  "dpm" -> {0., 0.},              (* extra gaps: {before end pole, after end pole} *)
  (* ---- materials ---- *)
  "mmmt" -> 1.24,                 (* main magnet remanence [T] *)
  "mmms" -> 0.01,                 (* FCS magnet remanence [T] *)
  "mmmf" -> 1.20,                 (* magic finger remanence [T] *)
  "poleMaterial" -> "Table",      (* "Table" (M(H) table above), "AFK502", "AFK1", "Xc06", "Steel37", "Steel42" *)
  "poleTable" -> Automatic,       (* {H [A/m] list, M [T] list}; Automatic = built-in table *)
  (* ---- errors (Full models only) ---- *)
  "sd" -> 0,                      (* 1 = apply random errors *)
  "sdr" -> 0.0001,                (* relative SD of remanence *)
  "sdt" -> 0.0001,                (* SD of easy-axis angle [deg] *)
  "sdsx" -> 0.001,                (* SD of x displacement [mm] *)
  "sddy" -> 0.001,                (* SD of y displacement [mm]   (NEW: absolute, replaces relative sdsy) *)
  "sdsz" -> 0.001,                (* relative SD of the half-gap of each block *)
  "seed" -> 12345,                (* random seed (reproducible error realisations) *)
  (* ---- force compensation system (FCS) ---- *)
  "perf" -> 16.,                  (* FCS period [mm] *)
  "fcsg" -> 0.9,                  (* FCS rows are fcsg closer to the mid-plane than the main array *)
  "sps" -> Automatic,             (* {x clearance, dy, half gap}; Automatic = {10, 0, gap/2 - fcsg} *)
  "spsx" -> 10.,                  (* x clearance between main magnet and FCS row [mm] *)
  "fcsLength" -> 150.,            (* PPM-type FCS row total length [mm] *)
  "fcsMode" -> Automatic,         (* 0 = undulator symmetry (attractive), 1 = compensation symmetry (repulsive) *)
  "fcsHybSymmetry" -> "Repulsive",(* HYB FCS: "Repulsive" (original, no array factor) or "Attractive" *)
  "lms" -> {26., 6.0, 12.5},      (* FCS magnets {x, 2*block length (HYB) , z}; PPM rows use lms[[1]], lms[[3]] *)
  "nms" -> Automatic, "cms" -> {0, 1, 0},
  "fcsr" -> {0.5, 1., 1.},        (* FCS pole scale factors w.r.t. main pole *)
  "lps" -> Automatic,             (* {lp1 fcsr1, (perf - 2 lms2)/2 fcsr2, lp3 fcsr3} *)
  "leps" -> Automatic, "cps" -> {1, 0, 1},
  (* ---- magic fingers ---- *)
  "magic" -> {},                  (* list of {x, dy, z, Mz}: y = halfLength + magicGap + dy *)
  "magicGap" -> 50.,
  "magicDims" -> {4., 2., 15, 4}, (* {length, radius, n_phi, n_z} *)
  "nmf" -> {2, 4, 4}, "cmf" -> {0.8, 0.8, 0.8}
|>;

idSet[p_Association, rules___Rule] := Join[p, <|rules|>];
idSet[p_Association, rules_List] := Join[p, <|Sequence @@ rules|>];

iAuto[v_, d_] := If[v === Automatic, d, v];
iRep[list_List, i_Integer, v_] := ReplacePart[list, i -> v];

idDerive[p0_Association] := Module[{p = Join[idDefaults[], p0], gap, per, lm, lp, lep, chp, sub,
    sps, lms, lps, fcsr, perf, mode, model},
  gap = p["gap"]; per = p["per"]; lm = p["lm"]; chp = p["chp"]; sub = p["subDiv"];
  model = p["model"];
  lp = p["lp"]; If[lp[[2]] === Automatic, lp = iRep[lp, 2, (per - 2 lm[[2]])/2]];
  lep = iAuto[p["lep"], lp];
  If[MemberQ[lep, Automatic], lep = MapThread[iAuto, {lep, lp}]];
  sps = iAuto[p["sps"], {p["spsx"], 0., gap/2 - p["fcsg"]}];
  lms = p["lms"]; perf = p["perf"]; fcsr = p["fcsr"];
  lps = iAuto[p["lps"], {lp[[1]] fcsr[[1]], ((perf - 2 lms[[2]])/2) fcsr[[2]], lp[[3]] fcsr[[3]]}];
  mode = iAuto[p["fcsMode"], Switch[model, "Odd_pole_C_1m4" | "Odd_pole_C_1m2", 0, _, 1]];
  Join[p, <|
    "sp" -> iAuto[p["sp"], {0., 0., gap/2}],
    "lp" -> lp, "lep" -> lep,
    "chmk" -> iAuto[p["chmk"], chp[[1 ;; 2]]],
    "chmkCorner" -> iAuto[p["chmkCorner"], iAuto[p["chmk"], chp[[1 ;; 2]]][[1]]],
    "nm" -> iAuto[p["nm"], sub {1, 1, 1}],
    "np" -> iAuto[p["np"], sub {1, 1, 1}],
    "nms" -> iAuto[p["nms"], sub {1, 1, 1}],
    "sps" -> sps, "lps" -> lps,
    "leps" -> iAuto[p["leps"], lep fcsr],
    "fcsMode" -> mode,
    "poleTable" -> iAuto[p["poleTable"], {$poleH, $poleM}]
  |>]
];

(* ----------------------------------------------------------------------------------- *)
(* Model registry.
   family : "Sym"  = quarter model + Radia mirror symmetries (fast, no errors)
            "Full" = every block explicit (random errors, misalignment, FCS rows)
            "FCS"  = force-compensation row(s) alone (test models)
   parity : "Odd" (centre pole at y=0) | "Even" (centre magnet at y=0)
   pole/mag shape : "A" top chamfer, "B" bottom chamfer + clamp, "D" Proterial polygon magnet
   fcs    : None | "MMM" (vertical PPM rows at +/-x) | "HYB" (hybrid rows at +/-x)
            | "V2-1" (1 vertical row on axis) | "H4-1" (1 Halbach row on axis) | "V2-2" (2 rows)   *)
(* ----------------------------------------------------------------------------------- *)
$models = {
  {"Odd_pole_A",     "Sym",  "Odd",  "A", "A", None,   "rtg, top chamfer, quarter model + symmetries"},
  {"Odd_pole_A_2m",  "Sym",  "Odd",  "A", "A", "MMM",  "model A + vertical PPM force-compensation rows"},
  {"Odd_pole_B",     "Sym",  "Odd",  "B", "B", None,   "rtg, bottom chamfer + pole clamp"},
  {"Odd_pole_C",     "Full", "Odd",  "A", "A", None,   "rtg, top chamfer, full model with errors"},
  {"Odd_pole_C_2m",  "Full", "Odd",  "A", "A", "MMM",  "model C + vertical PPM force-compensation rows"},
  {"Odd_pole_C_2h",  "Full", "Odd",  "A", "A", "HYB",  "model C + hybrid force-compensation rows"},
  {"Odd_pole_D",     "Full", "Odd",  "A", "D", None,   "Proterial-type polygon magnets"},
  {"Odd_pole_C_1m4", "FCS",  "Odd",  "A", "A", "H4-1", "test: one Halbach PPM row (4 blocks/period) on axis"},
  {"Odd_pole_C_1s2", "FCS",  "Odd",  "A", "A", "V2-1", "test: one vertical PPM row on axis"},
  {"Odd_pole_C_1m2", "FCS",  "Odd",  "A", "A", "V2-1", "test: one vertical PPM row on axis (undulator symmetry)"},
  {"Odd_pole_C_2m2", "FCS",  "Odd",  "A", "A", "V2-2", "test: two vertical PPM rows at +/-x"},
  {"Even_pole_A",    "Sym",  "Even", "A", "A", None,   "even pole number, top chamfer"},
  {"Even_pole_B",    "Sym",  "Even", "B", "B", None,   "even pole number, clamp"},
  {"Even_pole_C",    "Full", "Even", "A", "A", None,   "even pole number, full model with errors"},
  {"Even_pole_D",    "Full", "Even", "A", "D", None,   "even pole number, Proterial polygon magnets"}
};
idModels[] := $models[[All, 1]];
idModels[name_String] := Module[{r = Select[$models, #[[1]] === name &]},
  If[r === {}, $Failed,
    r = First[r];
    <|"name" -> r[[1]], "family" -> r[[2]], "parity" -> r[[3]], "poleShape" -> r[[4]],
      "magnetShape" -> r[[5]], "fcs" -> r[[6]], "description" -> r[[7]]|>]];

(* ----------------------------------------------------------------------------------- *)
idCheck[p0_Association] := Module[{p = idDerive[p0], ok = True, w, m},
  w[msg__] := Print[Style[Row[{"IDModels warning: ", msg}], Darker[Orange]]];
  m = idModels[p["model"]];
  If[m === $Failed, Print["IDModels: unknown model ", p["model"], ". Available: ", idModels[]]; Return[False]];
  If[p["lp"][[2]] <= 0, w["pole length lp[[2]] = ", p["lp"][[2]], " <= 0 (per too small for lm[[2]])"]; ok = False];
  If[p["lp"][[2]] - 2 p["chp"][[2]] <= 0, w["pole y-chamfer chp[[2]] too large"]; ok = False];
  If[p["lm"][[1]] - 2 p["chmk"][[1]] <= 0, w["magnet x-chamfer chmk[[1]] too large"]; ok = False];
  If[m["magnetShape"] === "D" && p["chmkCorner"] >= p["lm"][[2]]/2,
    w["model D: corner chamfer chmkCorner = ", p["chmkCorner"], " >= block length lm[[2]]/2 = ",
      p["lm"][[2]]/2, " -> degenerate polygons. Set \"chmkCorner\" smaller."]; ok = False];
  If[MemberQ[{"HYB"}, m["fcs"]] && p["lps"][[2]] <= 0,
    w["HYB FCS: pole length lps[[2]] = ", p["lps"][[2]], " <= 0 (perf too small for lms[[2]])"]; ok = False];
  If[m["family"] === "Sym" && p["sd"] =!= 0,
    w["model ", p["model"], " uses mirror symmetries: random errors (sd=1) are ignored. Use a Full model (C/D)."]];
  If[p["sp"][[3]] <= 0, w["half gap <= 0"]; ok = False];
  ok
];

(* ===================================================================================
   2. MATERIALS AND ELEMENTARY PIECES
   =================================================================================== *)

iPoleMaterial[p_] := Switch[p["poleMaterial"],
  "AFK502", RadMatAFK502[], "AFK1", RadMatAFK1[], "Xc06", RadMatXc06[],
  "Steel37", RadMatSteel37[], "Steel42", RadMatSteel42[],
  _, radMatSatIso[N[Transpose[{p["poleTable"][[1]] 4 Pi 10^-7, p["poleTable"][[2]]}]]]];

idMaterialCurve[p0_Association] := Module[{p = idDerive[p0]},
  N[Transpose[{p["poleTable"][[1]] 4 Pi 10^-7, p["poleTable"][[2]]}]]];

(* identical to the old fullMag[]: segmentation, colour, material *)
iFinish[obj_, nd_, col_, mat_] := (radObjDivMag[obj, nd]; radObjDrwAtr[obj, col]; radMatApl[obj, mat]; obj);

(* Layer profiles: {dz, {wx, wy}} measured from the gap-facing surface. *)
iPoleProfile["A", {w_, l_, h_}, ch_, _] := {{0., {w - 2 ch[[1]], l - 2 ch[[2]]}}, {ch[[3]], {w, l}}, {h, {w, l}}};
iPoleProfile["B", {w_, l_, h_}, ch_, clamp_] := {{0., {w - 2 ch[[1]], l - 2 ch[[2]]}}, {ch[[3]], {w, l}},
   {h - clamp, {w, l}}, {h - clamp + 0.1, {w + 2 clamp, l - 2 ch[[2]]}}, {h, {w + 2 clamp, l - 2 ch[[2]]}}};
iMagProfile["A", {w_, l_, h_}, c_] := {{0., {w - 2 c, l}}, {c, {w, l}}, {h, {w, l}}};
iMagProfile["B", {w_, l_, h_}, c_] := {{0., {w - 2 c, l}}, {c, {w, l}}, {h - c, {w, l}}, {h, {w - 2 c, l}}};
iMagProfile["R", {w_, l_, h_}, _] := {{0., {w, l}}, {h, {w, l}}};   (* plain block (PPM rows) *)

(* Extruded-rectangle piece.  cut = {cutX, cutY}: the piece is the x>=0 (y>=0) half aligned on
   the symmetry plane, exactly as in the original quarter models. a = array (+1/-1). *)
iRtgPiece[prof_, {xc_, yc_}, z0_, a_, {cutX_, cutY_}, m_] := radObjMltExtRtg[
   Table[{{If[cutX, lay[[2, 1]]/4, xc], If[cutY, lay[[2, 2]]/4, yc], a (z0 + lay[[1]])},
          {If[cutX, lay[[2, 1]]/2, lay[[2, 1]]], If[cutY, lay[[2, 2]]/2, lay[[2, 2]]]}}, {lay, prof}], N[m]];

(* Proterial (model D) magnet: narrow rectangular step near the gap, chamfered hexagon above.
   end = "lo"|"hi": y-end whose corners are chamfered (the face that does NOT touch a pole). *)
iPgnD[{xc_, y0_, len_}, {w_, h_}, c_, k_, end_, z0_, a_, s_, m_] := Module[{rect, hex, ys},
  ys[pts_] := ({#[[1]] + xc, s #[[2]]} & /@ pts);
  rect = ys[{{-w/2 + c, y0}, {w/2 - c, y0}, {w/2 - c, y0 + len}, {-w/2 + c, y0 + len}}];
  hex = ys[If[end === "hi",
     {{-w/2, y0}, {w/2, y0}, {w/2, y0 + len - k}, {w/2 - k, y0 + len}, {-w/2 + k, y0 + len}, {-w/2, y0 + len - k}},
     {{-w/2 + k, y0}, {w/2 - k, y0}, {w/2, y0 + k}, {w/2, y0 + len}, {-w/2, y0 + len}, {-w/2, y0 + k}}]];
  radObjMltExtPgn[{{rect, a z0}, {rect, a (z0 + c - 0.1)}, {hex, a (z0 + c)}, {hex, a (z0 + h)}}, N[m]]
];

idCylinderMagnet[len_, r_, nphi_Integer, nz_Integer, {x0_, y0_, z0_}, m_List] := Module[{poly},
  poly = Table[{x0 + r Cos[2. Pi k/nphi], y0 + r Sin[2. Pi k/nphi]}, {k, 0, nphi - 1}];
  radObjMltExtPgn[Table[{poly, z0 + len j/nz}, {j, 0, nz}], N[m]]];

(* ------------------------------- random errors ------------------------------------- *)
(* nominal values when sd = 0 *)
iErrPole[p_] := If[p["sd"] == 0, {0., 0., 1.},
   {RandomVariate[NormalDistribution[0, p["sdsx"]]], RandomVariate[NormalDistribution[0, p["sddy"]]],
    RandomVariate[NormalDistribution[1, p["sdsz"]]]}];
(* magnet: {dx, dy, sz, rScale, unit easy-axis {ux, uy, uz} (uy>0)} *)
iErrMag[p_] := Module[{th, ph},
  If[p["sd"] == 0, {0., 0., 1., 1., {0., 1., 0.}},
   th = RandomVariate[NormalDistribution[0, p["sdt"]]] Degree; ph = RandomReal[{0., 2. Pi}];
   {RandomVariate[NormalDistribution[0, p["sdsx"]]], RandomVariate[NormalDistribution[0, p["sddy"]]],
    RandomVariate[NormalDistribution[1, p["sdsz"]]], RandomVariate[NormalDistribution[1, p["sdr"]]],
    {Sin[th] Cos[ph], Cos[th], Sin[th] Sin[ph]}}]];

(* ===================================================================================
   3. LAYOUT ENGINE  (one half of one girder, y >= 0, before mirroring)
   Returns a list of pieces {kind, y0, length, polarity, chamferEnd}
     kind = "M" (magnet half-block), "P" (pole), "EP" (end pole)
     polarity = +1/-1 sign of My (before side/array factors)
     chamferEnd = "lo"/"hi" (only used by model-D polygon magnets)
   The bookkeeping reproduces the original wig[] functions; g = air gap between blocks.
   =================================================================================== *)
iLayout["Odd", n_Integer, ending_, {lmy_, lpy_, lepy_}, g_, {d1_, d2_}] := Module[{c = lpy/2, out = {}, add, pol},
  add[k_, len_, pl_, e_] := (AppendTo[out, {k, c, len, pl, e}]; c += len);
  If[n == 0,
    (* unit model: centre pole + half magnet (polarity as in the original code) *)
    c += g; add["M", lmy/2, -1, "hi"]; Return[out]];
  Do[pol = (-1)^(i + 1);
    c += g; add["M", lmy/2, pol, "hi"]; c += g; add["M", lmy/2, pol, "lo"];
    c += g; add["P", lpy, 0, ""], {i, n}];
  If[ending == 1,
    c += g; add["M", lmy/2, (-1)^n, "hi"]; c += g; add["M", lmy/2, (-1)^n, "lo"];
    c += g + d1; add["EP", lepy, 0, ""];
    c += g + d2; add["M", lmy/2, (-1)^(n + 1), "hi"],
    (* half-magnet termination *)
    c += g; add["M", lmy/2, (-1)^n, "hi"]];
  out];

iLayout["Even", n_Integer, ending_, {lmy_, lpy_, lepy_}, g_, {d1_, d2_}] := Module[{c = 0., out = {}, add},
  add[k_, len_, pl_, e_] := (AppendTo[out, {k, c, len, pl, e}]; c += len);
  Do[
    c += If[i == 1, g/2, g]; add["M", lmy/2, (-1)^(i + 1), "lo"];
    c += g; add["P", lpy, 0, ""];
    c += g; add["M", lmy/2, (-1)^i, "hi"], {i, n}];
  If[n == 0 || ending == 1,
    c += If[n == 0, g/2, g]; add["M", lmy/2, (-1)^n, "lo"];
    c += g + d1; add["EP", lepy, 0, ""];
    c += g + d2; add["M", lmy/2, (-1)^(n + 1), "hi"]];
  out];

iHalfLength[specs_, lpy_, parity_] := If[specs === {}, If[parity === "Odd", lpy/2, 0.],
   Max[#[[2]] + #[[3]] & /@ specs]];

(* ===================================================================================
   4. BUILDERS
   =================================================================================== *)

(* ---- main array (poles + magnets) ---- *)
iBuildMain[p_, mdl_, mats_] := Module[{sym, odd, lm, lp, lep, chp, chmk, sp, np, nm, specs, arrays, sides,
    all = {}, top = {}, e, o, dims, prof, yc, mvec, mat, f, segP, half, main, add, nPol, firstP = None, firstM = None},
  sym = mdl["family"] === "Sym"; odd = mdl["parity"] === "Odd";
  {lm, lp, lep, chp, chmk, sp, np, nm} = p /@ {"lm", "lp", "lep", "chp", "chmk", "sp", "np", "nm"};
  If[mdl["magnetShape"] === "D" && sym, Message[idBuild::symd]; Return[$Failed]];
  specs = iLayout[mdl["parity"], p["NumPer"], p["ending"], {lm[[2]], lp[[2]], lep[[2]]}, sp[[2]], p["dpm"]];
  arrays = If[sym, {1}, {1, -1}]; sides = If[sym, {1}, {1, -1}];
  add[obj_, a_, kind_] := (AppendTo[all, obj]; If[a == 1, AppendTo[top, obj]];
     If[kind === "P" && firstP === None, firstP = obj]; If[kind === "M" && firstM === None, firstM = obj]);
  (* original segmentation rule: quarter models use 2*np[[2]] on full-length poles *)
  segP[cutY_] := If[sym && ! cutY, {np[[1]], 2 np[[2]], np[[3]]}, np];
  Do[
    (* centre pole of an odd device (built once per girder, full length in y) *)
    If[odd,
      e = iErrPole[p];
      o = iRtgPiece[iPoleProfile[mdl["poleShape"], lp, chp, p["clamp"]], {sp[[1]] + e[[1]], 0.},
            e[[3]] sp[[3]] + p["dzPole"], a, {sym, sym}, {0, 0, 0}];
      add[iFinish[o, np, p["cp"], mats["pole"]], a, "P"]];
    Do[
      Do[
        Switch[sp0[[1]],
          "P" | "EP",
            e = iErrPole[p]; dims = If[sp0[[1]] === "P", lp, lep];
            yc = s (sp0[[2]] + sp0[[3]]/2 + e[[2]]);
            o = iRtgPiece[iPoleProfile[mdl["poleShape"], dims, chp, p["clamp"]], {sp[[1]] + e[[1]], yc},
                  e[[3]] sp[[3]] + p["dzPole"], a, {sym, False}, {0, 0, 0}];
            add[iFinish[o, segP[False], p["cp"], mats["pole"]], a, "P"],
          "M",
            e = iErrMag[p];
            f = If[odd, s a, a] sp0[[4]];                       (* sign of My *)
            mvec = p["mmmt"] e[[4]] {e[[5, 1]], f e[[5, 2]], e[[5, 3]]};
            mat = If[p["sd"] == 0, mats["magnet"], RadMatNdFeB[p["mmmt"] e[[4]]]];
            If[mdl["magnetShape"] === "D",
              o = iPgnD[{sp[[1]] + e[[1]], sp0[[2]] + e[[2]], sp0[[3]]}, {lm[[1]], lm[[3]]}, chmk[[1]],
                    p["chmkCorner"], sp0[[5]], e[[3]] sp[[3]] + p["dzMagnet"], a, s, mvec],
              o = iRtgPiece[iMagProfile[mdl["magnetShape"], {lm[[1]], sp0[[3]], lm[[3]]}, chmk[[1]]],
                    {sp[[1]] + e[[1]], s (sp0[[2]] + sp0[[3]]/2 + e[[2]])},
                    e[[3]] sp[[3]] + p["dzMagnet"], a, {sym, False}, mvec]];
            add[iFinish[o, nm, p["cm"], mat], a, "M"]
        ], {sp0, specs}],
      {s, sides}],
    {a, arrays}];
  nPol = Count[specs, {"P" | "EP", ___}];
  If[sym,
    (* quarter -> upper girder (x and y mirrors) -> whole device (z mirror) *)
    half = radObjCnt[all];
    RadTrfZerPerp[half, {0, 0, 0}, {1, 0, 0}];
    If[odd, RadTrfZerPerp[half, {0, 0, 0}, {0, 1, 0}], RadTrfZerPara[half, {0, 0, 0}, {0, 1, 0}]];
    main = radObjCnt[{half}];
    RadTrfZerPara[main, {0, 0, 0}, {0, 0, 1}];
    <|"all" -> main, "top" -> {half}, "pieces" -> Length[all], "specs" -> specs,
      "halfLength" -> iHalfLength[specs, lp[[2]], mdl["parity"]],
      "nPoles" -> 2 nPol + If[odd, 1, 0], "firstPole" -> firstP, "firstMagnet" -> firstM|>,
    <|"all" -> radObjCnt[all], "top" -> top, "pieces" -> Length[all], "specs" -> specs,
      "halfLength" -> iHalfLength[specs, lp[[2]], mdl["parity"]],
      "nPoles" -> 2 nPol + If[odd, 1, 0], "firstPole" -> firstP, "firstMagnet" -> firstM|>]
];
idBuild::symd = "Model-D polygon magnets are only available in Full models.";

(* ---- PPM force-compensation rows: "V2" (vertical, 2 blocks/period) or "H4" (Halbach) ---- *)
iBuildFcsPM[p_, pattern_, xRows_List, mats_] := Module[{perf = p["perf"], lms = p["lms"], sps = p["sps"], nms = p["nms"],
    mode = p["fcsMode"], c, b, n, g, all = {}, top = {}, o, mv, y0, len, k, c0, f, mdir, half},
  {c, b} = If[pattern === "H4", {perf/8, perf/4}, {perf/4, perf/2}];   (* half centre block, block length *)
  n = Max[0, Round[(p["fcsLength"]/2 - c)/b]];
  g = sps[[2]];
  Do[
    c0 = If[mode == 1, a, 1]; f = If[mode == 1, 1, a];
    mdir[kk_] := If[pattern === "V2", {0, 0, c0 (-1)^kk},
       Switch[Mod[kk, 4], 0, {0, 0, c0}, 1, {0, s f, 0}, 2, {0, 0, -c0}, 3, {0, -s f, 0}]];
    Do[
      If[k == 0, y0 = 0.; len = c, y0 = c + k g + (k - 1) b; len = b];
      mv = p["mmms"] mdir[k];
      o = iRtgPiece[iMagProfile["R", {lms[[1]], len, lms[[3]]}, 0], {x, s (y0 + len/2)}, sps[[3]] + p["dzMagnet"],
            a, {False, False}, mv];
      iFinish[o, If[k == 0, nms, {nms[[1]], 2 nms[[2]], nms[[3]]}], p["cms"], mats["fcs"]];
      AppendTo[all, o]; If[a == 1, AppendTo[top, o]],
      {k, 0, n}],
    {a, {1, -1}}, {s, {1, -1}}, {x, xRows}];
  half = c + n (b + g);
  <|"all" -> all, "top" -> top, "halfLength" -> half, "nBlocks" -> 2 (2 n + 1)|>
];

(* ---- hybrid force-compensation rows at +/-x (model C_2h) ---- *)
iBuildFcsHyb[p_, mats_] := Module[{lm = p["lm"], lms = p["lms"], lps = p["lps"], leps = p["leps"], sps = p["sps"],
    chp = p["chp"], chmk = p["chmk"], np = p["np"], nms = p["nms"], nh, specs, all = {}, top = {}, e, o, x0, yc,
    f, mvec, mat, rep},
  nh = Floor[p["per"] p["NumPer"]/p["perf"]];
  specs = iLayout["Odd", nh, p["ending"], {lms[[2]], lps[[2]], leps[[2]]}, sps[[2]], p["dpm"]];
  rep = p["fcsHybSymmetry"] =!= "Attractive";
  Do[
    x0 = t (lm[[1]]/2 + lms[[1]]/2 + sps[[1]]);
    e = iErrPole[p];
    o = iRtgPiece[iPoleProfile["A", lps, chp, 0], {x0 + e[[1]], 0.}, e[[3]] sps[[3]] + p["dzPole"], a, {False, False}, {0, 0, 0}];
    iFinish[o, np, p["cps"], mats["pole"]]; AppendTo[all, o]; If[a == 1, AppendTo[top, o]];
    Do[
      Switch[sp0[[1]],
        "P" | "EP",
          e = iErrPole[p];
          o = iRtgPiece[iPoleProfile["A", If[sp0[[1]] === "P", lps, leps], chp, 0],
                {x0 + e[[1]], s (sp0[[2]] + sp0[[3]]/2 + e[[2]])}, e[[3]] sps[[3]] + p["dzPole"], a, {False, False}, {0, 0, 0}];
          iFinish[o, np, p["cps"], mats["pole"]],
        "M",
          e = iErrMag[p];
          f = s sp0[[4]] If[rep, 1, a];
          mvec = p["mmms"] e[[4]] {e[[5, 1]], f e[[5, 2]], e[[5, 3]]};
          mat = If[p["sd"] == 0, mats["fcs"], RadMatNdFeB[p["mmms"] e[[4]]]];
          o = iRtgPiece[iMagProfile["A", {lms[[1]], sp0[[3]], lms[[3]]}, chmk[[1]]],
                {x0 + e[[1]], s (sp0[[2]] + sp0[[3]]/2 + e[[2]])}, e[[3]] sps[[3]] + p["dzMagnet"], a, {False, False}, mvec];
          iFinish[o, nms, p["cms"], mat]
      ];
      AppendTo[all, o]; If[a == 1, AppendTo[top, o]],
      {s, {1, -1}}, {sp0, specs}],
    {t, {1, -1}}, {a, {1, -1}}];
  <|"all" -> all, "top" -> top, "halfLength" -> iHalfLength[specs, lps[[2]], "Odd"],
    "nPoles" -> 2 Count[specs, {"P" | "EP", ___}] + 1|>
];

(* ---- magic fingers ---- *)
iBuildFingers[p_, yEnd_] := Module[{d = p["magicDims"], mat},
  If[p["magic"] === {}, Return[{}]];
  mat = RadMatNdFeB[p["mmmf"]];
  Table[iFinish[idCylinderMagnet[d[[1]], d[[2]], d[[3]], d[[4]], {mg[[1]], yEnd + p["magicGap"] + mg[[2]], mg[[3]]},
       {0, 0, Sign[mg[[4]]] p["mmmf"]}], p["nmf"], If[mg[[4]] >= 0, {0, 0.5, 0.8}, {0.9, 0.2, 0}], mat],
    {mg, p["magic"]}]];

(* ===================================================================================
   5. idBuild : model dispatcher
   =================================================================================== *)
Options[idBuild] = {"Verbose" -> True, "DeleteAll" -> True};
idBuild[p0_Association, OptionsPattern[]] := Module[{p, mdl, mats, main = None, fcs = None, fingers, und, top, hl,
    hlF = 0., nP = 0, nPF = 0, dev, parts, topParts, t0 = AbsoluteTime[]},
  p = idDerive[p0];
  If[! idCheck[p], Print["IDModels: idBuild aborted (see warnings)."]; Return[$Failed]];
  mdl = idModels[p["model"]];
  If[OptionValue["DeleteAll"], radUtiDelAll[]];
  If[p["sd"] =!= 0, SeedRandom[p["seed"]]];
  mats = <|"pole" -> iPoleMaterial[p], "magnet" -> RadMatNdFeB[p["mmmt"]], "fcs" -> RadMatNdFeB[p["mmms"]]|>;
  parts = {}; topParts = {};
  If[mdl["family"] =!= "FCS",
    main = iBuildMain[p, mdl, mats];
    If[main === $Failed, Return[$Failed]];
    AppendTo[parts, main["all"]]; topParts = Join[topParts, main["top"]]; nP = main["nPoles"]];
  Switch[mdl["fcs"],
    "MMM" | "V2-2", fcs = iBuildFcsPM[p, "V2", {1, -1} (p["lm"][[1]]/2 + p["lms"][[1]]/2 + p["sps"][[1]]), mats],
    "V2-1", fcs = iBuildFcsPM[p, "V2", {p["sps"][[1]]}, mats],
    "H4-1", fcs = iBuildFcsPM[p, "H4", {p["sps"][[1]]}, mats],
    "HYB", fcs = iBuildFcsHyb[p, mats]; nPF = fcs["nPoles"],
    _, Null];
  If[fcs =!= None,
    hlF = fcs["halfLength"];
    AppendTo[parts, radObjCnt[fcs["all"]]]; topParts = Join[topParts, fcs["top"]]];
  hl = If[main =!= None, main["halfLength"], hlF];
  fingers = iBuildFingers[p, hl];
  If[fingers =!= {}, AppendTo[parts, radObjCnt[fingers]]];
  und = radObjCnt[parts];
  top = radObjCnt[topParts];
  dev = <|"und" -> und, "top" -> top, "model" -> p["model"], "family" -> mdl["family"], "parity" -> mdl["parity"],
    "pars" -> p, "halfLength" -> hl, "length" -> 2 hl, "nPoles" -> nP,
    "halfLengthFCS" -> hlF, "lengthFCS" -> 2 hlF, "nPolesFCS" -> nPF,
    "fingers" -> fingers, "materials" -> mats,
    "firstPole" -> If[main =!= None, main["firstPole"], None],
    "firstMagnet" -> If[main =!= None, main["firstMagnet"], If[fcs =!= None, First[fcs["all"]], None]],
    "buildTime" -> AbsoluteTime[] - t0|>;
  If[OptionValue["Verbose"], idSummary[dev]];
  dev
];

idSummary[dev_Association] := Module[{p = dev["pars"]},
  Print["Model type: ", dev["model"], "  (", idModels[dev["model"]]["description"], ")"];
  If[dev["nPoles"] > 0,
    Print["Main array: ", dev["nPoles"], " poles, total length ", NumberForm[dev["length"], {6, 2}], " mm, gap ",
      p["gap"], " mm, period ", p["per"], " mm, subdivision ", p["subDiv"]];
    Print["  pole  L x W x H = ", p["lp"][[2]], " x ", p["lp"][[1]], " x ", p["lp"][[3]], " mm;  magnet block L x W x H = ",
      p["lm"][[2]]/2, " x ", p["lm"][[1]], " x ", p["lm"][[3]], " mm;  Br = ", p["mmmt"], " T"]];
  If[dev["lengthFCS"] > 0,
    Print["FCS: length ", NumberForm[dev["lengthFCS"], {6, 2}], " mm, gap ", 2 p["sps"][[3]], " mm, period ", p["perf"],
      " mm, Br = ", p["mmms"], " T", If[dev["nPolesFCS"] > 0, Row[{", ", dev["nPolesFCS"], " poles per row"}], ""]]];
  If[dev["fingers"] =!= {}, Print["Magic fingers: ", Length[dev["fingers"]]]];
];

(* ===================================================================================
   6. SOLVE AND FIELD ANALYSIS  (all functions take the device Association)
   =================================================================================== *)
Options[idSolve] = {"Verbose" -> True};
idSolve[dev_Association, prec_: 0.0003, maxIter_: 5000, OptionsPattern[]] := Module[{t0 = AbsoluteTime[], re, t, res},
  re = RadSolve[dev["und"], prec, maxIter];
  t = AbsoluteTime[] - t0;
  res = <|"time" -> t, "iterations" -> re[[4]], "avgStability" -> re[[1]], "maxM" -> re[[2]], "maxH" -> re[[3]],
    "converged" -> re[[4]] < maxIter|>;
  If[OptionValue["Verbose"],
    Print["Solved in ", NumberForm[t, {6, 1}], " s, iterations ", re[[4]], ", avg. stability ", N[re[[1]], 2],
      " T, max |M| ", N[re[[2]], 4], " T, max |H| ", N[re[[3]], 4], " T"];
    If[! res["converged"], Print[Style["  WARNING: maximum number of iterations reached - not converged", Red]]]];
  res];

(* True when sub-kernels are available; parallel functions fall back to serial otherwise *)
iPar[] := $KernelCount > 0;
iNoPar[f_String] := (Print["IDModels: no sub-kernels (run idParallelSetup) - ", f, " runs serially."]; True);
(* v1.0.3: parallel field functions run only when THIS solved device was shared successfully;
   the fingerprint is the master field at one point, so a rebuilt or re-solved device is detected too. *)
$idShared = None;
$idSharePoint = {5., 0., 1.};
iFingerprint[dev_] := {dev["und"], Quiet[radFld[dev["und"], "bxbybz", $idSharePoint]]};
iMasterOK[] := NumberQ[Quiet[radUtiVer[]]];
(* v1.0.5: compare the fingerprint with a tolerance - repeated radFld calls on the same solved device
   are not bit-identical (v1.0.4 compared exactly and reported "not shared" right after a successful share) *)
iSameDev[dev_] := Module[{f = iFingerprint[dev]},
  ListQ[$idShared] && $idShared[[1]] === f[[1]] && VectorQ[f[[2]], NumericQ] && VectorQ[$idShared[[2]], NumericQ] &&
   Max[Abs[f[[2]] - $idShared[[2]]]] <= 10^-9 Max[1., Max[Abs[f[[2]]]]]];
iShared[dev_] := iPar[] && iSameDev[dev];
iParDev[dev_, f_String] := Which[
  ! iPar[], iNoPar[f]; False,
  ! iMasterOK[], Print[Style["IDModels: Radia.exe in the master kernel is not responding (it stopped earlier) - quit the kernel and start again.", Red]]; False,
  ! iSameDev[dev],
   Print[Style["IDModels: this device is not shared with the sub-kernels (run idParallelShare[dev]) - " <> f <> " runs serially.", Orange]]; False,
  True, True];

iCentre[dev_] := If[dev["parity"] === "Even" && dev["family"] =!= "FCS", {0., -dev["pars"]["per"]/4, 0.}, {0., 0., 0.}];
idCentrePoint[dev_Association] := iCentre[dev];
idCentralField[dev_Association] := radFld[dev["und"], "bz", iCentre[dev]];
idPeakField[dev_Association, n_Integer: 201] := Module[{per = dev["pars"]["per"]},
  Max[Abs[radFldLst[dev["und"], "bz", {0, -per/2, 0}, {0, per/2, 0}, n, "noarg", 0]]]];
idKValue[b_, per_] := 0.09336 b per;

(* field along a straight line; axis "y" (longitudinal) or "x" (transverse) *)
idFieldProfile[dev_Association, axis_String, {u1_, u2_, du_}, comp_String: "bz", p0_List: {0., 0., 0.}] :=
 Module[{e = If[axis === "x", {1, 0, 0}, If[axis === "z", {0, 0, 1}, {0, 1, 0}]], np, us, vals},
  np = Round[(u2 - u1)/du] + 1; us = N[u1 + du Range[0, np - 1]];
  vals = radFldLst[dev["und"], comp, N[p0 + u1 e], N[p0 + us[[-1]] e], np, "noarg", 0];
  Transpose[{us, vals}]];

(* first field integral vs x from ONE solved device (old code re-solved for every x) *)
Options[idFieldIntegralX] = {"Parallel" -> False};
idFieldIntegralX[dev_Association, xs_List, {y1_, y2_}, comp_String: "ibz", z_: 0., mode_String: "inf", OptionsPattern[]] :=
 If[TrueQ[OptionValue["Parallel"]] && iParDev[dev, "idFieldIntegralX"],
  With[{yy1 = y1, yy2 = y2, cc = comp, zz = z, mm = mode},
   Transpose[{xs, ParallelMap[radFldInt[IDModels`Private`$rUnd, mm, cc, {#, yy1, zz}, {#, yy2, zz}] &, N[xs],
       Method -> "CoarsestGrained"]}]],
  Transpose[{xs, Table[radFldInt[dev["und"], mode, comp, {x, y1, z}, {x, y2, z}], {x, N[xs]}]}]];

(* trajectory: returns {{y, x, x', z, z'}} (Radia 4.3x returns y first; older versions return 4 columns) *)
Options[idTrajectory] = {"Margin" -> Automatic, "Initial" -> {0., 0., 0., 0.}};
idTrajectory[dev_Association, en_: 3.0, np_Integer: 1001, OptionsPattern[]] := Module[{m, y1, tr},
  m = iAuto[OptionValue["Margin"], 2 dev["pars"]["per"]];
  y1 = Max[dev["halfLength"], dev["halfLengthFCS"]] + m;
  tr = radFldPtcTrj[dev["und"], en, OptionValue["Initial"], {-y1, y1}, np];
  If[Length[First[tr]] == 4, MapThread[Prepend, {tr, N[Subdivide[-y1, y1, np - 1]]}], tr]];

(* magnetic force on the upper girder (incl. its FCS rows) from the whole device *)
idForce[dev_Association, k_List: {1, 1, 4}] := radFldEnrFrc[dev["top"], dev["und"], "", k];

(* force is additive over destination pieces -> split the pieces of 'top' over the sub-kernels.
   Only for Full/FCS models (quarter models keep their pieces inside a symmetric container). *)
idForceParallel[dev_Association, k_List: {1, 1, 4}] := Module[{n},
  If[dev["family"] === "Sym" || ! iParDev[dev, "idForceParallel"], Return[idForce[dev, k]]];
  n = ParallelEvaluate[Length[radObjCntStuf[IDModels`Private`$rTop]], First[Kernels[]]];
  With[{kk = k},
    Total[ParallelMap[radFldEnrFrc[radObjCntStuf[IDModels`Private`$rTop][[#]], IDModels`Private`$rUnd, "", kk] &,
      Range[n], Method -> "FinestGrained"]]]];

(* ---------------------------------- kick maps ---------------------------------------- *)
(* Radia: "the longitudinal integration along ONE period starts at {x1,y1,z1}"; the result is
   scaled by nper. The old notebook started at y1 = -per*NumPer, i.e. outside the magnet for the
   default parameters -> kicks ~ 0. Default here: the central period, y1 = -per/2.          *)
Options[idKickMapPeriod] = {"y1" -> Automatic, "nper" -> Automatic, "rx" -> 60., "nx" -> 61, "rz" -> 4., "nz" -> 9, "SubKernel" -> True, "Force" -> False,
   "Extra" -> {"com", {5, 40, 0, 0}, "T2m2", 3, "fix"}};   (* v1.0.7: 5 harmonics, 40 points/period as in the Python runs (was {1, 8}) *)
(* v1.0.6: idKickTest (v1.0.5 run) showed that Radia.exe stops only for the wide grid (rx = 200 mm, rz = 4 mm):
   with the default FCS rows (x = +-36..62 mm, |z| >= gap/2 - fcsg = 1.7 mm) that grid puts points inside the
   FCS magnets and exactly on their side faces x = +-36, +-62 mm. Keep the grid out of the FCS rows. *)
idKickRegion[dev_Association] := Module[{p = dev["pars"], f = idModels[dev["model"]]["fcs"], xc},
  If[dev["lengthFCS"] <= 0, Return[{Infinity, Infinity}]];
  xc = Switch[f, "MMM" | "V2-2", p["lm"][[1]]/2 + p["lms"][[1]]/2 + p["sps"][[1]], "V2-1" | "H4-1", p["sps"][[1]], _, Missing[]];
  {If[NumericQ[xc], xc - p["lms"][[1]]/2, 0.], p["sps"][[3]] + p["dzMagnet"]}];
iKickXZCheck[dev_, rx_, rz_, f_] := Module[{r = idKickRegion[dev]},
  If[rx/2 >= r[[1]] && rz/2 >= r[[2]],
   Print[Style[f <> ": the grid (x +-" <> ToString[rx/2] <> ", z +-" <> ToString[rz/2] <> " mm) reaches the FCS rows (|x| >= " <>
      ToString[r[[1]]] <> ", |z| >= " <> ToString[r[[2]]] <> " mm). Radia.exe stopped on such a grid; use rx < " <>
      ToString[2 r[[1]]] <> " or rz < " <> ToString[2 r[[2]]] <> ".", Red]]; True, False]];
(* v1.0.7: the v1.0.6 idKickTest showed that the crash does not depend on the FCS rows (this model has none):
   rx = 200 mm crashed with rz = 4 and with rz = 3; rx = 60 mm (+-30) is fine. Grids wider than the
   magnets + 4 mm are refused until the safe limit is known ("Force" -> True overrides). *)
$idKickXMargin = 4.;
$idKickXMax = 50.;   (* v1.0.8: idKickTest (v1.0.7 run): +-35 and +-50 mm ran, +-100 mm crashed with 1 and 5 mm steps *)
iKickXWide[dev_, rx_, f_] := Module[{xm = Max[Max[dev["pars"]["lm"][[1]], dev["pars"]["lp"][[1]]]/2 + $idKickXMargin, $idKickXMax]},
  If[rx/2 > xm,
   Print[Style[f <> ": x range +-" <> ToString[rx/2] <> " mm is wider than the magnets + " <> ToString[$idKickXMargin] <>
      " mm (+-" <> ToString[xm] <> " mm). Radia.exe crashed for +-100 mm and ran up to +-50 mm; use idKickTest to probe, or Force -> True.", Red]]; True, False]];
iKickZCheck[dev_, rz_, f_] := If[rz/2 >= dev["pars"]["gap"]/2,
   Print[Style[f <> ": rz = " <> ToString[rz] <> " mm reaches the poles/magnets (gap " <> ToString[dev["pars"]["gap"]] <>
     " mm); use rz < gap (e.g. 0.8 gap).", Orange]]];
(* v1.0.4: Radia.exe stopped inside radFldFocKickPer in two runs, which killed the master's Radia link.
   When the device is shared, the serial kick maps therefore run in ONE sub-kernel (same device, same
   result); if Radia stops there, the master and its solved device survive. The default start point is
   moved 0.001 mm off the pole centre so that no observation point lies exactly on a block face
   (the field is periodic, so the one-period integral does not depend on the start point). *)
$idKickY1Offset = 0.001;
(* v1.0.7: successive kick maps use successive sub-kernels (in v1.0.6 three maps in the same sub-kernel ended
   with a crash in the third, which ran fine in a fresh kernel); after a crash the sub-kernels are restarted and
   the device is shared again automatically, so later parallel work is not lost. *)
$idKickKernel = 0;
$idJobTimeLimit = 3600;
(* time estimate for radFldFocKick from the idKickTestFull runs: about 0.05 s per (x, z) line and longitudinal point *)
iKickEstimate[f_, nlines_, ny_, kernels_] := Print[f, ": ", nlines, " lines x ", ny, " points, estimated ~",
   Round[0.05 nlines ny/Max[1, kernels]/60., 1], " min", If[kernels > 1, " on " <> ToString[kernels] <> " kernels", ""], "."];
(* v1.0.10: the v1.0.9 run settled the integer-L question (the integer case ran in idKickTestFull) and showed that the
   failures are immediate (no crash): the same radFldFocKick call that runs via ParallelSubmit (idKickTestFull) failed
   via ParallelEvaluate[..., kernel] and in ParallelMap strips. The single maps now use the ParallelSubmit/WaitAll
   path of idKickTestFull, Radia's own messages are no longer hidden, and the sub-kernels are restarted only when
   Radia.exe has really stopped. *)
iInSubKernel[dev_, f_String, expr_] := Module[{r, t, alive, job},
  job = With[{e = expr /. "OBJ" :> IDModels`Private`$rUnd},     (* With injects the held call into the sub-kernel code *)
    With[{tl = $idJobTimeLimit},
      ParallelSubmit[{TimeConstrained[Check[ReleaseHold[e], $Failed], tl, $Failed], NumberQ[Quiet[radUtiVer[]]]}]]];
  {r, alive} = WaitAll[job];
  If[! ListQ[r] || ! FreeQ[r, $Failed],
    If[TrueQ[alive],
      Print[Style[f <> ": Radia returned an error (Radia.exe still running) - see the Radia messages above.", Red]],
      Print[Style[f <> ": Radia.exe stopped in a sub-kernel (master kernel and device are intact) - restarting the sub-kernels and sharing the device again.", Red]];
      idParallelRestart[dev]];
    Return[$Failed]];
  r];
(* v1.0.5: with "SubKernel" -> True (default) a kick map is never run in the master kernel: Radia.exe stopped
   there in three runs. Set SetOptions[idKickMapPeriod, "SubKernel" -> False] to force the master. *)
iKickRun[dev_, f_, call_Hold] := Which[
   ! TrueQ[OptionValue[idKickMapPeriod, "SubKernel"]], ReleaseHold[call /. "OBJ" :> dev["und"]],
   iShared[dev], iInSubKernel[dev, f, call],
   True, Print[Style[f <> ": not run - the device is not shared with the sub-kernels (run idParallelSetup[8]; idParallelShare[dev]). " <>
       "Kick maps are kept out of the master kernel because Radia.exe stopped there in earlier runs.", Red]]; $Failed];
idKickMapPeriod[dev_Association, OptionsPattern[]] := Module[{p = dev["pars"], y1, call},
  iKickZCheck[dev, OptionValue["rz"], "idKickMapPeriod"];
  If[(iKickXZCheck[dev, OptionValue["rx"], OptionValue["rz"], "idKickMapPeriod"] || iKickXWide[dev, OptionValue["rx"], "idKickMapPeriod"]) && ! TrueQ[OptionValue["Force"]], Return[$Failed]];
  y1 = N[iAuto[OptionValue["y1"], -p["per"]/2 + $idKickY1Offset]];
  call = With[{a = {0, y1, 0}, per = p["per"], np = iAuto[OptionValue["nper"], p["NumPer"]], rx = OptionValue["rx"],
      nx = OptionValue["nx"], rz = OptionValue["rz"], nz = OptionValue["nz"], ex = OptionValue["Extra"]},
    Hold[radFldFocKickPer["OBJ", N[a], {0., 1., 0.}, N[per], Round[np], {1., 0., 0.}, N[rx], Round[nx], N[rz], Round[nz], Sequence @@ ex]]];
  iKickRun[dev, "idKickMapPeriod", call]];

Options[idKickMapFull] = {"Force" -> False, "rx" -> 60., "L" -> Automatic, "rz" -> 4., "nx" -> Automatic, "nz" -> Automatic, "ny" -> Automatic,
   "Extra" -> {"com", {1, 1}}};
(* v1.0.9: lengths and ranges are passed to Radia as REAL numbers, point counts as integers. In the v1.0.8 run all seven
   full-length test calls (written with N[L]) ran, while the same maps through idKickMapFull (integer L = 162, i.e.
   {0, -81, 0} and {162}) crashed Radia.exe twice and gave Radia::Error000 in every parallel strip (v1.0.7). *)
iKickFullPars[dev_, opts_] := Module[{L, rx, rz},
  L = N[iAuto[OptionValue[idKickMapFull, opts, "L"], 2 Ceiling[Max[dev["halfLength"], dev["halfLengthFCS"]] + 2 dev["pars"]["per"]]]];
  rx = N[OptionValue[idKickMapFull, opts, "rx"]]; rz = N[OptionValue[idKickMapFull, opts, "rz"]];
  {L, rx, rz, Round[iAuto[OptionValue[idKickMapFull, opts, "nx"], Round[rx] + 1]], Round[iAuto[OptionValue[idKickMapFull, opts, "nz"], Round[rz] + 1]],
   Round[iAuto[OptionValue[idKickMapFull, opts, "ny"], Round[L] + 1]], OptionValue[idKickMapFull, opts, "Extra"]}];
(* v1.0.11: the real cause of the full-length failures (v1.0.6-1.0.10): the driver computed L from the notebook
   variable per, which is only defined in Sec. 5. With Sec. 5 skipped, L = 2 Ceiling[42.75 + 2 per] stayed symbolic
   and Radia answered Error000 ("Incorrect input: Function arguments"). The arguments are now checked first. *)
iKickArgsOK[f_, vals_List] := If[VectorQ[vals, NumericQ], True,
   Print[Style[f <> ": non-numeric argument(s) " <> ToString[Select[vals, ! NumericQ[#] &], InputForm] <>
     " - is a notebook variable (e.g. per) undefined?", Red]]; False];
idKickMapFull[dev_Association, opts : OptionsPattern[]] := Module[{L, rx, rz, nx, nz, ny, ex},
  {L, rx, rz, nx, nz, ny, ex} = iKickFullPars[dev, {opts}];
  If[! iKickArgsOK["idKickMapFull", {L, rx, rz, nx, nz, ny}], Return[$Failed]];
  iKickEstimate["idKickMapFull", nx nz, ny, 1];
  If[(iKickXZCheck[dev, rx, rz, "idKickMapFull"] || iKickXWide[dev, rx, "idKickMapFull"]) && ! TrueQ[OptionValue[idKickMapFull, {opts}, "Force"]], Return[$Failed]];
  iKickRun[dev, "idKickMapFull", With[{LL = L, nyy = ny, rxx = rx, nxx = nx, rzz = rz, nzz = nz, exx = ex},
    Hold[radFldFocKick["OBJ", {0., -LL/2, 0.}, {0., 1., 0.}, {LL}, nyy, {1., 0., 0.}, rxx, nxx, rzz, nzz, Sequence @@ exx]]]]];

(* split nx points into nCh strips; each strip is computed on [compFrom, compTo] (overlap g points
   on each side so that the numerical x-derivative is central everywhere) and trimmed to [keepFrom, keepTo] *)
iChunks[n_, nCh_, g_] := Module[{b = Round[Range[0, nCh] n/nCh]},
  Table[{b[[k]] + 1, b[[k + 1]], Max[1, b[[k]] + 1 - g], Min[n, b[[k + 1]] + g]}, {k, nCh}]];
iChunkPars[chunks_, x0_, dx_] := N@Table[With[{xa = x0 + (c[[3]] - 1) dx, xb = x0 + (c[[4]] - 1) dx},
    {(xa + xb)/2, xb - xa, c[[4]] - c[[3]] + 1}], {c, chunks}];
iKeep[chunks_] := Table[Span[c[[1]] - c[[3]] + 1, c[[2]] - c[[3]] + 1], {c, chunks}];

idKickMapFullParallel[dev_Association, opts : OptionsPattern[idKickMapFull]] := Module[{L, rx, rz, nx, nz, ny, ex, dx,
    chunks, cp, res, keep, merge, xs},
  If[! iParDev[dev, "idKickMapFullParallel"], Return[idKickMapFull[dev, opts]]];
  {L, rx, rz, nx, nz, ny, ex} = iKickFullPars[dev, {opts}];
  If[! iKickArgsOK["idKickMapFullParallel", {L, rx, rz, nx, nz, ny}], Return[$Failed]];
  iKickEstimate["idKickMapFullParallel", nx nz, ny, $KernelCount];
  If[(iKickXZCheck[dev, rx, rz, "idKickMapFullParallel"] || iKickXWide[dev, rx, "idKickMapFullParallel"]) && ! TrueQ[OptionValue[idKickMapFull, {opts}, "Force"]], Return[$Failed]];
  dx = rx/(nx - 1);
  chunks = iChunks[nx, Min[$KernelCount, Floor[nx/3]], 2];
  cp = iChunkPars[chunks, -rx/2, dx];
  res = WaitAll[Table[With[{LL = L, rzz = rz, nzz = nz, nyy = ny, exx = ex, x0 = N[c[[1]]], w = N[c[[2]]], n = Round[c[[3]]]},
      With[{tl = $idJobTimeLimit}, ParallelSubmit[TimeConstrained[Check[radFldFocKick[IDModels`Private`$rUnd, {x0, -LL/2, 0.}, {0., 1., 0.},
          {LL}, nyy, {1., 0., 0.}, w, n, rzz, nzz, Sequence @@ exx], $Failed], tl, $Failed]]]], {c, cp}]];
  If[! FreeQ[res, $Failed], Print[Style["idKickMapFullParallel: Radia failed in " <> ToString[Count[res, $Failed]] <> " of " <>
      ToString[Length[res]] <> " strips - see the Radia messages above.", Red]];
    If[! And @@ iKernelRadiaOK[], idParallelRestart[dev]]; Return[$Failed]];
  keep = iKeep[chunks];
  merge[k_] := Join @@@ Transpose[Table[res[[j, 1, 1, k, All, keep[[j]]]], {j, Length[res]}]];
  (* v1.1.1: Radia returns each strip's x positions relative to the strip centre, so the merged list was local
     coordinates (-4.5 ... 4.5 repeated); the kick values were in the right order. Use the global grid. *)
  xs = N[Subdivide[-rx/2, rx/2, nx - 1]];
  If[Total[Length /@ Table[res[[j, 2, keep[[j]]]], {j, Length[res]}]] != nx, Print["idKickMapFullParallel: x-grid mismatch"]];
  {{{merge[1], merge[2], merge[3]}}, xs, res[[1, 3]]}];

idKickMapPeriodParallel[dev_Association, opts : OptionsPattern[idKickMapPeriod]] := Module[{p = dev["pars"], rx, nx,
    dx, chunks, cp, res, keep, merge, xs, y1, nper, rz, nz, ex},
  If[! iParDev[dev, "idKickMapPeriodParallel"], Return[idKickMapPeriod[dev, opts]]];
  rx = OptionValue["rx"]; nx = OptionValue["nx"]; rz = OptionValue["rz"]; nz = OptionValue["nz"]; ex = OptionValue["Extra"];
  If[(iKickXZCheck[dev, rx, rz, "idKickMapPeriodParallel"] || iKickXWide[dev, rx, "idKickMapPeriodParallel"]) && ! TrueQ[OptionValue["Force"]], Return[$Failed]];
  y1 = N[iAuto[OptionValue["y1"], -p["per"]/2 + $idKickY1Offset]]; nper = iAuto[OptionValue["nper"], p["NumPer"]];
  dx = rx/(nx - 1);
  chunks = iChunks[nx, Min[$KernelCount, Floor[nx/3]], 2];
  cp = iChunkPars[chunks, -rx/2, dx];
  res = With[{pp = p["per"], yy = y1, npp = nper, rzz = rz, nzz = nz, exx = ex},
    ParallelMap[radFldFocKickPer[IDModels`Private`$rUnd, {#[[1]], yy, 0}, {0, 1, 0}, pp, npp, {1, 0, 0}, #[[2]],
        Round[#[[3]]], rzz, nzz, Sequence @@ exx] &, cp, Method -> "FinestGrained"]];
  keep = iKeep[chunks];
  merge[k_] := Join @@@ Transpose[Table[res[[j, k, All, keep[[j]]]], {j, Length[res]}]];
  xs = N[Subdivide[-rx/2, rx/2, nx - 1]];   (* v1.1.1: global grid (strip positions are local, see idKickMapFullParallel) *)
  If[Total[Length /@ Table[res[[j, 4, keep[[j]]]], {j, Length[res]}]] != nx, Print["idKickMapPeriodParallel: x-grid mismatch"]];
  ReplacePart[res[[1]], {1 -> merge[1], 2 -> merge[2], 3 -> merge[3], 4 -> xs}]];

(* ---- kick map from first field integrals (port of the notebook's kickmapFI) ---- *)
(* one transverse point: {Phi [T2 m3], I1x total [T m], I1z total [T m]} *)
iPhiLine[obj_, {x_, z_}, y0_, len_, n_] := Module[{ys, ib, i1, f, ds},
  ys = N@Subdivide[y0, y0 + len, n];
  ib = Table[{radFldInt[obj, "fin", "ibx", {x, ys[[k]], z}, {x, ys[[k + 1]], z}],
      radFldInt[obj, "fin", "ibz", {x, ys[[k]], z}, {x, ys[[k + 1]], z}]}, {k, n}];
  i1 = Prepend[Accumulate[ib], {0., 0.}]/1000.;          (* T mm -> T m *)
  f = Total[i1^2, {2}]; ds = N[len/n]/1000.;
  {ds (Total[f] - (f[[1]] + f[[-1]])/2), i1[[-1, 1]], i1[[-1, 2]]}];
(* v1.1.2: field-sampling version of iPhiLine. ONE radFldLst call per (x, z) line (sub n + 1 points) and cumulative
   trapezoid integrals, instead of 2 n radFldInt calls (34 000 Radia calls for the 21 x 5 calibration grid, > 40 min
   serially; the v1.1.1 session crashed during them). Same output {Phi [T2 m3], I1x [T m], I1z [T m]}. *)
iPhiLineLst[obj_, {x_, z_}, y0_, len_, n_, sub_] := Module[{m = sub n + 1, b, h, cum, i1x, i1z, f},
  b = radFldLst[obj, "bxbz", N[{x, y0, z}], N[{x, y0 + len, z}], m, "noarg", 0];
  h = N[len/(m - 1)]/1000.;
  cum[v_] := Prepend[Accumulate[h (Most[v] + Rest[v])/2], 0.];
  i1x = cum[b[[All, 1]]]; i1z = cum[b[[All, 2]]]; f = i1x^2 + i1z^2;
  {h (Total[f] - (f[[1]] + f[[-1]])/2), i1x[[-1]], i1z[[-1]]}];
Options[idKickMapFI] = {"Parallel" -> True, "kFac" -> -1/2, "uFac" -> 1, "DifferenceOrder" -> 2, "Method" -> "Lst", "Sub" -> 4};
idKickMapFI[dev_Association, {rx_, nx_}, {rz_, nz_}, {y0_, len_, n_}, OptionsPattern[]] /; ! VectorQ[{rx, nx, rz, nz, y0, len, n}, NumericQ] :=
  (iKickArgsOK["idKickMapFI", {rx, nx, rz, nz, y0, len, n}]; $Failed);
idKickMapFI[dev_Association, {rx_, nx_Integer}, {rz_, nz_Integer}, {y0_, len_, n_Integer}, OptionsPattern[]] :=
 Module[{xs, zs, pts, r, phi, dx, dz, kf = OptionValue["kFac"], do = OptionValue["DifferenceOrder"]},
  xs = N@Subdivide[-rx/2, rx/2, nx - 1]; zs = N@Subdivide[-rz/2, rz/2, nz - 1];
  pts = Flatten[Outer[{#2, #1} &, zs, xs], 1];             (* rows = z, columns = x *)
  (* v1.1.1: 2 radFldInt calls per point and segment; ~0.25 s each for this device (v1.1.0 run: 105 points x 162 segments
     took > 40 min serially) *)
  If[OptionValue["Method"] === "Int",
    Print["idKickMapFI (radFldInt): ", Length[pts], " points x ", n, " segments, estimated ~",
      Round[0.25 Length[pts] n/If[TrueQ[OptionValue["Parallel"]] && iPar[], Max[1, $KernelCount], 1]/60.], " min."],
    Print["idKickMapFI (radFldLst): ", Length[pts], " lines x ", OptionValue["Sub"] n + 1, " field points"]];
  r = If[TrueQ[OptionValue["Parallel"]] && iParDev[dev, "idKickMapFI"],
    With[{yy = y0, ll = len, nn = n, sb = OptionValue["Sub"]},
      If[OptionValue["Method"] === "Int",
        ParallelMap[IDModels`Private`iPhiLine[IDModels`Private`$rUnd, #, yy, ll, nn] &, pts, Method -> "CoarsestGrained"],
        ParallelMap[IDModels`Private`iPhiLineLst[IDModels`Private`$rUnd, #, yy, ll, nn, sb] &, pts, Method -> "CoarsestGrained"]]],
    If[OptionValue["Method"] === "Int", iPhiLine[dev["und"], #, y0, len, n] & /@ pts,
      iPhiLineLst[dev["und"], #, y0, len, n, OptionValue["Sub"]] & /@ pts]];
  phi = Partition[r[[All, 1]], nx];
  dx = NDSolve`FiniteDifferenceDerivative[{0, 1}, {zs, xs}/1000., phi, "DifferenceOrder" -> do];
  dz = NDSolve`FiniteDifferenceDerivative[{1, 0}, {zs, xs}/1000., phi, "DifferenceOrder" -> do];
  {{{kf dx, kf dz, OptionValue["uFac"] phi}}, xs, zs, {Partition[r[[All, 2]], nx], Partition[r[[All, 3]], nx]}}];

(* table layout used by the exported kick-map files *)
idKickTable[mat_, xs_, zs_, title_String] := Prepend[MapThread[Prepend, {Prepend[mat, xs], Prepend[zs, ""]}], title];

(* ------------------------------- 3D field map ----------------------------------------- *)
(* ONE solved device, one radFldLst call per (x,z) line.  The old code rebuilt and re-solved the
   whole device 3 times per grid point. Output order (x outer, y, z inner) as before.        *)
Options[idFieldMap3D] = {"Parallel" -> False};
idFieldMap3D[dev_Association, {x0_, dx_, nx_Integer}, {y0_, dy_, ny_Integer}, {z0_, dz_, nz_Integer}, OptionsPattern[]] :=
 Module[{lines, f, res, ys = N[y0 + dy Range[0, ny - 1]]},
  lines = Flatten[Table[{N[x0 + dx i], N[z0 + dz k]}, {i, 0, nx - 1}, {k, 0, nz - 1}], 1];
  f[obj_, {x_, z_}] := If[ny == 1, {radFld[obj, "bxbybz", {x, y0, z}]},
     radFldLst[obj, "bxbybz", {x, y0, z}, {x, ys[[-1]], z}, ny, "noarg", 0]];
  res = If[TrueQ[OptionValue["Parallel"]] && iParDev[dev, "idFieldMap3D"],
    With[{yy0 = N[y0], yy1 = ys[[-1]], nyy = ny},
      ParallelMap[If[nyy == 1, {radFld[IDModels`Private`$rUnd, "bxbybz", {#[[1]], yy0, #[[2]]}]},
          radFldLst[IDModels`Private`$rUnd, "bxbybz", {#[[1]], yy0, #[[2]]}, {#[[1]], yy1, #[[2]]}, nyy, "noarg", 0]] &,
        lines, Method -> "CoarsestGrained"]],
    f[dev["und"], #] & /@ lines];
  If[! FreeQ[res, $Failed] || ! ArrayQ[res, _, NumericQ],
    Print[Style["idFieldMap3D: Radia returned no field (device not available) - nothing returned.", Red]]; Return[$Failed]];
  res = Partition[res, nz];   (* res[[ix, iz, iy]] *)
  Flatten[Table[{{lines[[(i - 1) nz + k, 1]], ys[[j]], lines[[(i - 1) nz + k, 2]]}, res[[i, k, j]]},
     {i, nx}, {j, ny}, {k, nz}], 2]];

(* ------------------------------- parameter scans --------------------------------------- *)
(* key: "gap" or {"lm", 2} (element of a list parameter). measure: function of the solved device,
   e.g. idCentralField, Function[d, idForce[d][[3]]], Function[d, radFldInt[d["und"],"inf","ibz",{0,-2000,0},{0,2000,0}]] *)
Options[idScan] = {"Parallel" -> True, "Precision" -> 0.0003, "MaxIter" -> 5000};
iScanPoint[p_, key_, v_, measure_, prec_, maxit_] := Module[{pp, base, dev},
  pp = If[ListQ[key],
    base = p[key[[1]]]; If[base === Automatic || MemberQ[base, Automatic] && base[[key[[2]]]] === Automatic,
      base = idDerive[p][key[[1]]]];
    idSet[p, key[[1]] -> ReplacePart[base, key[[2]] -> v]],
    idSet[p, key -> v]];
  dev = idBuild[pp, "Verbose" -> False];
  If[dev === $Failed, Return[{v, Missing["BuildFailed"]}]];
  idSolve[dev, prec, maxit, "Verbose" -> False];
  {v, measure[dev]}];
idScan[p_Association, key_, values_List, measure_, OptionsPattern[]] := Module[{prec = OptionValue["Precision"],
    maxit = OptionValue["MaxIter"]},
  If[TrueQ[OptionValue["Parallel"]] && $KernelCount > 0,
    (* every point is rebuilt + solved inside a sub-kernel; the master's device is untouched.
       NOTE: idBuild calls radUtiDelAll[] in the sub-kernels -> call idParallelShare[dev] again
       before using parallel field/kick-map functions after a scan. measure should be built from
       IDModels functions or Radia calls; own helpers: define them with ParallelEvaluate[helper[x_] := ...]. *)
    $idShared = None;   (* the scan replaces the shared device in the sub-kernels *)
    With[{pp = p, kk = key, mm = measure, pr = prec, mi = maxit},
      ParallelMap[IDModels`Private`iScanPoint[pp, kk, #, mm, pr, mi] &, values, Method -> "FinestGrained"]],
    iScanPoint[p, key, #, measure, prec, maxit] & /@ values]];

(* ===================================================================================
   7. PARALLEL KERNELS
   =================================================================================== *)
$idPackageFile = $InputFileName;
(* IMPORTANT: Radia's rad* functions live in Global` and are bound to the LinkObject of the kernel
   that installed Radia.exe. With the default $DistributedContexts (= "Global`") Mathematica copies the
   MASTER's definitions of every Global` symbol used in a parallel call to the sub-kernels, which
   overwrites their own Radia link -> "LinkObject[...Radia.exe, n, m] has an invalid LinkObject number".
   idParallelSetup therefore switches automatic distribution off ($DistributedContexts = None).
   Own helper functions used inside parallel calls: define them in the sub-kernels with
   ParallelEvaluate[f[x_] := ...] (do NOT use DistributeDefinitions on anything that calls Radia functions). *)
iKernelRadiaOK[] := ParallelEvaluate[Quiet[Check[NumberQ[radUtiVer[]], False]]];
idParallelSetup[n_Integer: 8] := Module[{k = Min[n, $ProcessorCount], f = $idPackageFile, ok},
  $DistributedContexts = None; $idShared = None;
  If[Length[Kernels[]] < k, LaunchKernels[k - Length[Kernels[]]]];
  With[{ff = f},
    ParallelEvaluate[
      Quiet[Unprotect[$FrontEnd]; $FrontEnd = Null;      (* lets Radia's init.m skip its NotebookOpen *)
        Block[{Print}, Needs["Radia`"]; Get[ff]]]]];
  ok = iKernelRadiaOK[];
  If[And @@ ok,
    Print["IDModels: ", $KernelCount, " sub-kernels with Radia + IDModels loaded (automatic distribution off)."],
    Print[Style["IDModels: Radia is not responding in ", Count[ok, Except[True]], " sub-kernel(s). Run CloseKernels[] and idParallelSetup again.", Red]]];
  $KernelCount];

(* Copy of a SOLVED device into the sub-kernels.
   v1.0.2: the v1.0.1 version passed the radUtiDmp result straight to radUtiDmpPrs in the sub-kernels,
   which Radia 4.32 rejects ("Radia::Error000 Incorrect input: Function arguments"): radUtiDmpPrs needs the
   dump as a byte String. The device is now transferred exactly like Radia's own RadUtiSave/RadUtiLoad
   (init.m): BinaryWrite to a temporary file, Import[..., "String"] + radUtiDmpPrs in every sub-kernel.
   und and top are dumped in ONE call, so the pieces of top stay shared with und (as in the master).
   Every kernel is then checked against the master field at three points (und) and one point (top).
   "Method" -> "Rebuild" (or the automatic fallback when the dump check fails) rebuilds and re-solves the
   device from dev["pars"] in every sub-kernel instead (slower, same result to the relaxation precision). *)
Options[idParallelShare] = {"Method" -> Automatic, "Precision" -> 0.0003, "MaxIter" -> 5000};
iLoadDump[file_String] := Module[{str, r},
  str = Import[file, "String"];
  r = radUtiDmpPrs[str];
  If[ListQ[r] && Length[r] == 2, $rUnd = r[[1]]; $rTop = r[[2]]; True, $rUnd = $rTop = $Failed; False]];
iRebuild[pars_, prec_, maxit_] := Module[{d},
  d = idBuild[pars, "Verbose" -> False];
  If[d === $Failed, $rUnd = $rTop = $Failed; Return[False]];
  idSolve[d, prec, maxit, "Verbose" -> False];
  $rUnd = d["und"]; $rTop = d["top"]; True];
iShareCheck[dev_, tol_] := Module[{pts = {{5., 0., 1.}, {0., 0., 0.}, {-3., dev["halfLength"]/3, -1.}}, ptT = {2., 0., 1.5}, m, mt, r},
  m = radFld[dev["und"], "bxbybz", #] & /@ pts; mt = radFld[dev["top"], "bxbybz", ptT];
  With[{pp = pts, pt = ptT},
    r = ParallelEvaluate[Quiet[Check[{radFld[IDModels`Private`$rUnd, "bxbybz", #] & /@ pp,
         radFld[IDModels`Private`$rTop, "bxbybz", pt]}, $Failed]]]];
  Map[If[! FreeQ[#, $Failed] || ! ArrayQ[#[[1]], 2, NumericQ] || ! VectorQ[#[[2]], NumericQ], Infinity,
      Max[Abs[Flatten[{#[[1]] - m, #[[2]] - mt}]]]/Max[1., Max[Abs[Flatten[{m, mt}]]]]] &, r]];
idParallelShare[dev_Association, OptionsPattern[]] := Module[{meth = OptionValue["Method"], file, err, ok, t0 = AbsoluteTime[]},
  $idShared = None;
  If[$KernelCount == 0, Print["idParallelShare: no sub-kernels - run idParallelSetup[8] first."]; Return[0]];
  If[$DistributedContexts =!= None, $DistributedContexts = None];
  If[! And @@ iKernelRadiaOK[], Print[Style["idParallelShare: Radia link broken in a sub-kernel - run CloseKernels[]; idParallelSetup[8].", Red]]; Return[0]];
  ok = False;
  If[meth =!= "Rebuild",
    file = FileNameJoin[{$TemporaryDirectory, "IDModels_share_" <> ToString[$ProcessID] <> ".rad"}];
    Module[{dmp = radUtiDmp[{dev["und"], dev["top"]}, "bin"], st},
      st = OpenWrite[file, BinaryFormat -> True]; BinaryWrite[st, dmp]; Close[st]];
    With[{f = file}, ParallelEvaluate[Quiet[Check[IDModels`Private`iLoadDump[f], False]]]];
    Quiet[DeleteFile[file]];
    err = iShareCheck[dev, 10^-9];
    ok = Max[err] <= 10^-9;
    If[ok, $idShared = iFingerprint[dev]; Print["idParallelShare: device copied to ", $KernelCount, " sub-kernels (dump, field check OK, ",
        Round[AbsoluteTime[] - t0, 0.1], " s)."]; Return[$KernelCount]];
    Print[Style["idParallelShare: dump transfer failed in " <> ToString[Count[err, e_ /; e > 10^-9]] <> " kernel(s)" <>
        If[meth === "Dump", ".", " - rebuilding and re-solving the device in every sub-kernel."], Orange]];
    If[meth === "Dump", Return[0]]];
  With[{pp = dev["pars"], pr = OptionValue["Precision"], mi = OptionValue["MaxIter"]},
    ParallelEvaluate[IDModels`Private`iRebuild[pp, pr, mi]]];
  err = iShareCheck[dev, 10^-5];
  If[Max[err] <= 10^-5, $idShared = iFingerprint[dev];
    Print["idParallelShare: device rebuilt and solved in ", $KernelCount, " sub-kernels (max rel. difference ",
      ScientificForm[Max[err], 2], ", ", Round[AbsoluteTime[] - t0, 0.1], " s)."]; $KernelCount,
    Print[Style["idParallelShare: sub-kernel field differs from the master (max rel. " <> ToString[Max[err]] <>
      ") - do not use the parallel field functions.", Red]]; 0]];

idParallelRestart[dev_Association, n_Integer: 8] := (Quiet[CloseKernels[]]; idParallelSetup[n]; idParallelShare[dev]);

(* v1.0.8: full-length radFldFocKick probes, run concurrently (one case per sub-kernel). In the v1.0.7 run the
   parallel strip map failed with Radia::Error000 in every strip (ny = 4 L + 1, strip centre x0 != 0) and the
   11.3 calibration map (rx 20, nx 11) crashed Radia.exe, while rx 20 / nx 21 ran in idKickTest. *)
idKickTestFull[dev_Association] := Module[{p = dev["pars"], L, cases, jobs, res, out, ok},
  If[! iShared[dev], Print[Style["idKickTestFull: run idParallelSetup[8] and idParallelShare[dev] first.", Red]]; Return[$Failed]];
  L = 2 Ceiling[dev["halfLength"] + 2 p["per"]];
  cases = With[{L = N[L], Li = L, n = L + 1, n2 = 2 L + 1, n4 = 4 L + 1}, {
    {"rx 20/21, INTEGER L (as idKickMapFull v1.0.8)", Hold[radFldFocKick[IDModels`Private`$rUnd, {0, -Li/2, 0}, {0, 1, 0}, {Li}, n, {1, 0, 0}, 20., 21, 4., 5, "com", {1, 1}]]},
    {"rx 4/5, rz 4/3, ny L+1 (basic)", Hold[radFldFocKick[IDModels`Private`$rUnd, {0, -L/2, 0}, {0, 1, 0}, {L}, n, {1, 0, 0}, 4., 5, 4., 3, "com", {1, 1}]]},
    {"rx 20/11, rz 4/5 (11.3 setting, crashed)", Hold[radFldFocKick[IDModels`Private`$rUnd, {0, -L/2, 0}, {0, 1, 0}, {L}, n, {1, 0, 0}, 20., 11, 4., 5, "com", {1, 1}]]},
    {"rx 20/21, rz 4/3", Hold[radFldFocKick[IDModels`Private`$rUnd, {0, -L/2, 0}, {0, 1, 0}, {L}, n, {1, 0, 0}, 20., 21, 4., 3, "com", {1, 1}]]},
    {"rx 4/5, ny 4L+1 (0.25 mm step)", Hold[radFldFocKick[IDModels`Private`$rUnd, {0, -L/2, 0}, {0, 1, 0}, {L}, n4, {1, 0, 0}, 4., 5, 4., 3, "com", {1, 1}]]},
    {"rx 4/5, ny 2L+1 (0.5 mm step)", Hold[radFldFocKick[IDModels`Private`$rUnd, {0, -L/2, 0}, {0, 1, 0}, {L}, n2, {1, 0, 0}, 4., 5, 4., 3, "com", {1, 1}]]},
    {"strip x0 = 10, rx 4/5 (parallel style)", Hold[radFldFocKick[IDModels`Private`$rUnd, {10., -L/2, 0}, {0, 1, 0}, {L}, n, {1, 0, 0}, 4., 5, 4., 3, "com", {1, 1}]]},
    {"rx 5/6 (even nx)", Hold[radFldFocKick[IDModels`Private`$rUnd, {0, -L/2, 0}, {0, 1, 0}, {L}, n, {1, 0, 0}, 5., 6, 4., 3, "com", {1, 1}]]}}];
  jobs = Table[With[{c = cases[[i, 2]]}, ParallelSubmit[AbsoluteTiming[Quiet[Check[ReleaseHold[c], $Failed]]]]], {i, Length[cases]}];
  res = WaitAll[jobs];
  out = Table[With[{r = res[[i, 2]]}, {cases[[i, 1]],
      If[ListQ[r] && FreeQ[r, $Failed], "ok", "FAILED / crashed"],
      If[ListQ[r] && FreeQ[r, $Failed], NumberForm[Max[Abs[Flatten[r[[1]]]]], 4], "-"], Round[res[[i, 1]], 0.1]}], {i, Length[cases]}];
  Print[TableForm[out, TableHeadings -> {None, {"full-length case", "result", "max |kick|", "t [s]"}}]];
  ok = iKernelRadiaOK[];
  If[! And @@ ok, Print[Style[ToString[Count[ok, Except[True]]] <> " sub-kernel(s) lost Radia - restarting.", Orange]]; idParallelRestart[dev]];
  out];

(* small kick maps, each case in its own sub-kernel; a crash only costs that sub-kernel *)
idKickTest[dev_Association] := Module[{p = dev["pars"], per, np, L, cases, ks, out},
  If[! iShared[dev], Print[Style["idKickTest: run idParallelSetup[8] and idParallelShare[dev] first.", Red]]; Return[$Failed]];
  per = p["per"]; np = p["NumPer"]; L = 2 Ceiling[dev["halfLength"] + 2 per];
  cases = With[{per = N[per], np = np, L = N[L]}, {
    {"Per, y1 = -per/2 (v1.0.2-1.0.3)", Hold[radFldFocKickPer[IDModels`Private`$rUnd, {0, -per/2, 0}, {0, 1, 0}, per, np, {1, 0, 0}, 20., 21, 4., 5, "com", {1, 8, 0, 0}, "T2m2", 3, "fix"]]},
    {"Per, y1 = -per/2 + 0.001 (v1.0.4)", Hold[radFldFocKickPer[IDModels`Private`$rUnd, {0, -per/2 + 0.001, 0}, {0, 1, 0}, per, np, {1, 0, 0}, 20., 21, 4., 5, "com", {1, 8, 0, 0}, "T2m2", 3, "fix"]]},
    {"Per, y1 = -per NumPer (old notebook)", Hold[radFldFocKickPer[IDModels`Private`$rUnd, {0, -per np, 0}, {0, 1, 0}, per, np, {1, 0, 0}, 20., 21, 4., 5, "com", {1, 8, 0, 0}, "T2m2", 3, "fix"]]},
    {"Per, y1 = -per/2 + 0.001, nh 5, nps 40", Hold[radFldFocKickPer[IDModels`Private`$rUnd, {0, -per/2 + 0.001, 0}, {0, 1, 0}, per, np, {1, 0, 0}, 20., 21, 4., 5, "com", {5, 40, 0, 0}, "T2m2", 3, "fix"]]},
    {"Per, rx 60/61, rz 4/9 (v1.0.6 default)", Hold[radFldFocKickPer[IDModels`Private`$rUnd, {0, -per/2 + 0.001, 0}, {0, 1, 0}, per, np, {1, 0, 0}, 60., 61, 4., 9, "com", {1, 8, 0, 0}, "T2m2", 3, "fix"]]},
    {"Per, rx 70/71 (x +-35)", Hold[radFldFocKickPer[IDModels`Private`$rUnd, {0, -per/2 + 0.001, 0}, {0, 1, 0}, per, np, {1, 0, 0}, 70., 71, 4., 9, "com", {1, 8, 0, 0}, "T2m2", 3, "fix"]]},
    {"Per, rx 100/101 (x +-50)", Hold[radFldFocKickPer[IDModels`Private`$rUnd, {0, -per/2 + 0.001, 0}, {0, 1, 0}, per, np, {1, 0, 0}, 100., 101, 4., 9, "com", {1, 8, 0, 0}, "T2m2", 3, "fix"]]},
    {"Per, rx 200/41 (x +-100, 5 mm step)", Hold[radFldFocKickPer[IDModels`Private`$rUnd, {0, -per/2 + 0.001, 0}, {0, 1, 0}, per, np, {1, 0, 0}, 200., 41, 4., 9, "com", {1, 8, 0, 0}, "T2m2", 3, "fix"]]},
    {"Per, full x range 200/201 (crashed in v1.0.5 and v1.0.6)", Hold[radFldFocKickPer[IDModels`Private`$rUnd, {0, -per/2 + 0.001, 0}, {0, 1, 0}, per, np, {1, 0, 0}, 200., 201, 4., 9, "com", {1, 8, 0, 0}, "T2m2", 3, "fix"]]},
    {"Full length (radFldFocKick)", Hold[radFldFocKick[IDModels`Private`$rUnd, {0, -L/2, 0}, {0, 1, 0}, {L}, L + 1, {1, 0, 0}, 20., 21, 4., 5, "com", {1, 1}]]}}];
  ks = Kernels[];
  out = Table[With[{c = cases[[i, 2]], k = ks[[Mod[i - 1, Length[ks]] + 1]]},
      Module[{t, r, alive},
        {t, r} = AbsoluteTiming[ParallelEvaluate[Quiet[Check[ReleaseHold[c], $Failed]], k]];
        alive = TrueQ[ParallelEvaluate[NumberQ[Quiet[radUtiVer[]]], k]];
        {cases[[i, 1]], Which[! alive, "Radia.exe CRASHED", ListQ[r] && FreeQ[r, $Failed], "ok", True, "error (Radia alive)"],
         If[ListQ[r] && FreeQ[r, $Failed], NumberForm[Max[Abs[Flatten[r[[1]]]]], 4], "-"], Round[t, 0.1]}]], {i, Length[cases]}];
  Print[TableForm[out, TableHeadings -> {None, {"case (kernel i)", "result", "max |kick x|", "t [s]"}}]];
  If[MemberQ[out[[All, 2]], "Radia.exe CRASHED"],
    Print[Style["Some sub-kernels lost Radia: run CloseKernels[]; idParallelSetup[8]; idParallelShare[dev] before other parallel work.", Orange]]; $idShared = None];
  out];

(* v1.1.0: checkpoint of a solved device. The binary dump keeps the relaxed magnetisation (the same dump that
   idParallelShare sends to the sub-kernels and checks against the master field). Radia keys of materials, single
   poles and fingers are not restored ("materials" etc. are set to Missing); und and top are. *)
idSaveDevice[dev_Association, file_String] := Module[{f = If[FileExtension[file] === "", file, FileBaseName[file]], dir, st, dmp},
  dir = If[DirectoryName[file] === "", idOutDir[], DirectoryName[file]];
  f = FileNameJoin[{dir, FileBaseName[f]}];
  dmp = radUtiDmp[{dev["und"], dev["top"]}, "bin"];
  st = OpenWrite[f <> ".rad", BinaryFormat -> True]; BinaryWrite[st, dmp]; Close[st];
  Put[KeyDrop[dev, {"materials"}], f <> ".m"];
  Print["idSaveDevice: solved device saved to ", f, ".rad / .m"]; f];
idLoadDevice[file_String] := Module[{f, dir, d, r, m0, m1},
  dir = If[DirectoryName[file] === "", idOutDir[], DirectoryName[file]];
  f = FileNameJoin[{dir, FileBaseName[file]}];
  If[! FileExistsQ[f <> ".rad"] || ! FileExistsQ[f <> ".m"], Print[Style["idLoadDevice: " <> f <> ".rad/.m not found.", Red]]; Return[$Failed]];
  d = Get[f <> ".m"];
  r = radUtiDmpPrs[Import[f <> ".rad", "String"]];
  If[! (ListQ[r] && Length[r] == 2), Print[Style["idLoadDevice: Radia could not parse the dump.", Red]]; Return[$Failed]];
  d = Join[d, <|"und" -> r[[1]], "top" -> r[[2]], "materials" -> Missing["NotRestored"], "firstPole" -> Missing["NotRestored"],
      "firstMagnet" -> Missing["NotRestored"], "restoredFrom" -> f|>];
  Print["idLoadDevice: device restored from ", f, " (Bz0 = ", NumberForm[radFld[d["und"], "bz", iCentre[d]], 6], " T)"];
  d];

(* ===================================================================================
   8. OUTPUT FILES
   =================================================================================== *)
$idOutDir = Automatic;
idOutDir[] := If[StringQ[$idOutDir], $idOutDir, Quiet[Check[NotebookDirectory[], Directory[]]]];
iNum[x_?NumericQ] := If[x == Round[x], IntegerString[Round[x]], TextString[N[x]]];
iNum[x_] := ToString[x];
(* legacy file-name fragments *)
iTag[dev_, f_] := Module[{p = dev["pars"]}, Switch[f,
   "p", "_p" <> IntegerString[dev["nPoles"], 10, 3], "n", "_n" <> iNum[p["subDiv"]], "g", "_g" <> iNum[p["gap"]],
   "gap", "_gap" <> iNum[p["gap"]], "pl", "_pl" <> iNum[p["lp"][[2]]], "ml", "_ml" <> iNum[p["lm"][[2]]/2],
   "pw", "_pw" <> iNum[p["lp"][[1]]], "mw", "_mw" <> iNum[p["lm"][[1]]], "ph", "_ph" <> iNum[p["lp"][[3]]],
   "mh", "_mh" <> iNum[p["lm"][[3]]], "per", "_per" <> iNum[p["per"]], "epy", "_epy" <> iNum[p["lep"][[2]]],
   "ms", "_ms" <> iNum[p["mmms"]], _, "_" <> ToString[f]]];
idFileStem[tag_String, dev_Association, fields_List] := StringJoin[tag, dev["model"], iTag[dev, #] & /@ fields];
idExport[name_String, data_, header_: None] := Module[{f = FileNameJoin[{idOutDir[], name}]},
  If[! FreeQ[data, $Failed | _Missing],
    Print[Style["idExport: data contain $Failed/Missing - " <> name <> " not written.", Orange]]; Return[$Failed]];
  Export[f, If[header === None, data, Prepend[data, header]]]; f];

(* ===================================================================================
   9. MAGIC-FINGER FIELD-INTEGRAL COMPENSATION
   =================================================================================== *)
(* staggered candidate grid, upper and lower (+z/-z), both polarities (as crossCheckerGrid3D) *)
idCheckerGrid[{xmin_, xmax_, dx_}, {ymin_, ymax_, dy_}, {zmin_, zmax_, dz_}, br_] := Module[{zl},
  zl = Flatten[{#, -#} & /@ Range[zmin, zmax, dz]];
  N@Flatten[Table[With[{sh = If[EvenQ[Round[(y - ymin)/dy]], 0, dx/2]},
      Table[{{x + sh, y, z, br}, {x + sh, y, z, -br}}, {x, xmin, xmax, dx}]], {z, zl}, {y, ymin, ymax, dy}], 3]];

(* field integral I1z(x) of ONE finger (+|Br|) placed alone at pos.  Independent of the device. *)
iFingerKernel[pos_, xs_, {y1_, y2_}, mode_, d_, br_] := Module[{o, k},
  o = idCylinderMagnet[d[[1]], d[[2]], d[[3]], d[[4]], pos, {0, 0, br}];
  k = Table[radFldInt[o, mode, "ibz", {x, y1, 0.}, {x, y2, 0.}], {x, xs}];
  radUtiDel[o]; k];

Options[idGreedyCompensate] = {"Target" -> Automatic, "YRange" -> {-1500., 1500.}, "Mode" -> "fin", "MagnetDims" -> Automatic,
   "MaxMagnets" -> 20, "Tolerance" -> 5.*^-3, "Window" -> 11., "Parallel" -> False, "Verbose" -> True};
idGreedyCompensate[dev_Association, xs0_List, cands0_List, OptionsPattern[]] := Module[{xs = N[xs0], cands = N[cands0],
    yr = OptionValue["YRange"], mode = OptionValue["Mode"], d, target, pos, ci, br, kern, kc, residual, placed = {},
    used = {}, it = 0, peakX, test, scores, jb, rms0, rmsB, t0 = AbsoluteTime[]},
  d = iAuto[OptionValue["MagnetDims"], dev["pars"]["magicDims"]];
  br = Max[Abs[cands[[All, 4]]]];
  (* 1. target: computed field integral of the (solved) device, or measured data on the same xs *)
  target = If[OptionValue["Target"] === Automatic,
    Table[radFldInt[dev["und"], mode, "ibz", {x, yr[[1]], 0.}, {x, yr[[2]], 0.}], {x, xs}],
    N[Flatten[OptionValue["Target"]]]];
  (* 2. kernels: one Radia evaluation per candidate POSITION (finger alone, +|Br|),
        reused for both polarities and all iterations *)
  pos = DeleteDuplicates[cands[[All, 1 ;; 3]]];
  ci = Table[Position[pos, c[[1 ;; 3]], {1}, 1][[1, 1]], {c, cands}];
  kern = If[TrueQ[OptionValue["Parallel"]] && $KernelCount > 0,
    With[{xx = xs, yy = yr, mm = mode, dd = d, bb = br},
      ParallelMap[IDModels`Private`iFingerKernel[#, xx, yy, mm, dd, bb] &, pos, Method -> "CoarsestGrained"]],
    iFingerKernel[#, xs, yr, mode, d, br] & /@ pos];
  kc[j_] := Sign[cands[[j, 4]]] Abs[cands[[j, 4]]]/br kern[[ci[[j]]]];
  If[OptionValue["Verbose"], Print["Kernels for ", Length[pos], " positions computed in ", Round[AbsoluteTime[] - t0, 0.1], " s"]];
  (* 3. greedy loop: adding a finger ADDS its field integral to the residual *)
  residual = target;
  While[it < OptionValue["MaxMagnets"] && Max[Abs[residual]] > OptionValue["Tolerance"],
    it++;
    peakX = xs[[Ordering[Abs[residual], -1][[1]]]];
    test = Select[Range[Length[cands]], Abs[cands[[#, 1]] - peakX] < OptionValue["Window"] && ! MemberQ[used, ci[[#]]] &];
    If[test === {}, Break[]];
    rms0 = Sqrt[Mean[residual^2]];
    scores = Table[Sqrt[Mean[(residual + kc[j])^2]], {j, test}];
    jb = test[[Ordering[scores, 1][[1]]]]; rmsB = Min[scores];
    If[rmsB >= rms0, If[OptionValue["Verbose"], Print["No candidate reduces the rms residual - stop."]]; Break[]];
    AppendTo[placed, <|"x0" -> cands[[jb, 1]], "y0" -> cands[[jb, 2]], "z0" -> cands[[jb, 3]], "Br" -> cands[[jb, 4]],
       "maxResBefore" -> Max[Abs[residual]], "rmsAfter" -> rmsB|>];
    residual = residual + kc[jb];
    AppendTo[used, ci[[jb]]];
    If[OptionValue["Verbose"], PrintTemporary["finger ", it, " at ", cands[[jb]], "  rms ", rmsB]]];
  If[OptionValue["Verbose"], Print["Placed ", Length[placed], " fingers; max|I1z| ", Max[Abs[target]], " -> ",
      Max[Abs[residual]], " T mm (", Round[AbsoluteTime[] - t0, 0.1], " s)"]];
  <|"placed" -> placed, "residual" -> residual, "target" -> target, "x" -> xs, "iterations" -> it|>];

(* add the placed fingers to the device (then re-solve and re-measure to verify) *)
idApplyFingers[dev_Association, placed_List] := Module[{p = dev["pars"], d, mat, objs},
  d = p["magicDims"]; mat = RadMatNdFeB[p["mmmf"]];
  objs = Table[iFinish[idCylinderMagnet[d[[1]], d[[2]], d[[3]], d[[4]], {pl["x0"], pl["y0"], pl["z0"]},
       {0, 0, Sign[pl["Br"]] p["mmmf"]}], p["nmf"], If[pl["Br"] >= 0, {0, 0.5, 0.8}, {0.9, 0.2, 0}], mat], {pl, placed}];
  If[objs =!= {}, radObjAddToCnt[dev["und"], objs]];
  Join[dev, <|"fingers" -> Join[dev["fingers"], objs]|>]];

(* ===================================================================================
   10. DIAGNOSTICS AND DRAWING
   =================================================================================== *)
iLeaves[obj_Integer, depth_Integer] := Module[{st = radObjCntStuf[obj]},
  If[depth == 0 || st === {obj} || ! ListQ[st], {obj}, Flatten[iLeaves[#, depth - 1] & /@ st]]];
idDeviceInfo[dev_Association, depth_Integer: 2] := Module[{lv = iLeaves[dev["und"], depth], dup},
  dup = Select[Tally[lv], #[[2]] > 1 &];
  <|"objectsAtDepth" -> Length[lv], "duplicates" -> dup, "degreesOfFreedom" -> radObjDegFre[dev["und"]]|>];

idDrawDevice[dev_Association, opts___] := Graphics3D[radObjDrw[dev["und"]], opts, Axes -> True,
   AxesLabel -> {"x", "y", "z"}, Boxed -> True, PlotRange -> All, ViewPoint -> {5, -1.5, 2}];

End[];
EndPackage[];
