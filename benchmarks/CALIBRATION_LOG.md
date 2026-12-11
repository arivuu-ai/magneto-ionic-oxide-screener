# Calibration log

## 2026-12-04 — Li site pre-filter loosened
- **Change:** `lithiate.min_li_o` 1.7 → 1.5 Å, `lithiate.min_li_m` 2.0 → 1.7 Å. Candidate sites now also include Voronoi vertices of the oxygen sublattice alone.
- **Why:** with the original cut-offs both calibration hosts lost their known Li sites before relaxation.
  - Spinel Fe3O4: the empty octahedral 16c site is 1.82 Å from the tetrahedral 8a Fe, so every spinel interstitial failed Li–M ≥ 2.0 Å. That short contact is the reason Li insertion displaces 8a Fe, so the site must be kept.
  - Rutile CrO2: the unrelaxed channel site has two O at 1.60 Å, failing Li–O ≥ 1.7 Å.
- **Scope:** pre-relaxation geometry filter only; relaxed structures are judged by energy and framework displacement.

## 2026-12-04 — Lattice gate split into two tiers
- **Change:** single 2% gate against experiment replaced by a 3% warning against experiment plus a 2% hard gate against Materials Project DFT lattice parameters.
- **Why:** first run gave MatterSim Fe3O4 a +2.15%, CrO2 c +2.35%; CHGNet CrO2 c +4.90%. Both models overestimate volume by about 6%, consistent with the PBE+U data they are trained on. The DFT gate tests whether a model reproduces its training theory; volume change is a ratio, so much of the systematic offset cancels.
- **Decided by:** user, 2026-12-04.
- **Open:** CHGNet CrO2 c still exceeds the 3% warning.

## 2026-12-04 — Calibration reframed around thesis boundaries
- **Change:** "two positives must pass" replaced by "reproduce the composition boundaries measured in the thesis" (see `CLAUDE.md`, Calibration step 2, and `benchmarks/thesis_targets.yaml`).
- **Why:** the thesis shows neither system is cleanly reversible. CrO2 is electrochemically reversible only to about x = 0.1 and magnetically only in part; Fe3O4 loses its moment through a spinel to rock-salt change beyond x ≈ 1 and delithiation was not tested.
- **Also:** the ΔM proxy gains a coupling rule and a framework rule; benchmark extended to CrO2 x = 0.1–0.5 and Fe3O4 x = 0–2 with explicit 8a→16c arrangements.
- **Decided by:** user, 2026-12-04.

## 2026-12-04 — MP lattice gate now uses the GGA(+U) reference
- **Change:** the 2% gate compares against the lowest-energy GGA(+U) relaxation in the target space group instead of the MP summary structure.
- **Why:** the summary structures for mp-19177 and mp-19306 are r2SCAN relaxations, which sit close to experiment. MP's GGA+U relaxations of CrO2 (U_Cr = 3.7 eV) give a ≈ 4.487–4.491 Å, c ≈ 2.985–2.987 Å; MatterSim gives 4.4923 / 2.9844 Å. The earlier 2.4% "failure" of MatterSim on CrO2 c was the known PBE+U overestimate, not a model error.

## 2026-12-04 — Hard lattice gate applies to MatterSim only
- **Change:** a CHGNet lattice miss against the GGA(+U) reference is now a warning, not a failure.
- **Why:** CHGNet is 2.4% long on the CrO2 c-axis against its own training theory, while MatterSim is within 0.2% on every parameter. CHGNet's Fe site moments counted Fe2+/Fe3+ exactly in LixFe3O4, so it stays for valence counting; in CrO2 its moments are smeared across all Cr and do not locate the reduced ion.
- **Decided by:** user, 2026-12-04.

## 2026-12-05 — CrO2 at x = 0.3: strain band left unchanged
- **Observation:** the thesis found poor electrochemical reversibility at x = 0.3, but MatterSim gives ΔV = 5.5% there, inside the 8% pass band.
- **Decision:** keep `strain.dv_pass` at 8%. The x = 0.3 boundary is to be tested against the Li migration barrier (Stage 2 NEB) once `kinetics.py` exists, since the thesis attributes the loss of reversibility to kinetics and disorder rather than swelling alone. Tightening the band to ~5% to fit one point was rejected.
- **Open:** this boundary remains unreproduced until the NEB step is built; calibration step 2 cannot be marked passed before then.
- **Decided by:** user, 2026-12-05.

## 2026-12-05 — MP2020 energy corrections added to the hull
- **Problem:** in the first run with hull distances, the NiO host itself came out 0.42 eV/atom above the hull (decomposing to Ni + O2), CoO 0.22 and Fe3O4 0.07. Every lithiated state was therefore flagged `conversion_likely`, including CrO2 at x = 0.1, so the flag carried no information and the negative-control "pass" was an artefact.
- **Cause:** MatterSim and CHGNet reproduce raw PBE energies for metals and raw PBE+U energies for transition-metal oxides. These are on different scales (the reason Materials Project applies its GGA/GGA+U mixing and oxide corrections). Raw MatterSim gives NiO a formation energy of +0.84 eV per formula unit; experiment is about −2.5.
- **Change:** `stability.mp2020_corrected_energy` applies the MP2020 corrections (fixed per-atom constants by composition and oxide type) to every hull entry and to every structure tested against the hull. After it: NiO, α-Fe2O3 and CrO2 are on the hull, Fe3O4 is 13 meV/atom below it (MP's stable set has no Fe3O4 entry), rock-salt CoO is 90 meV/atom above MP's CoO entry (mp-22408, R3m, a known GGA+U low-density polymorph).
- **Not affected:** insertion voltages between two oxides with the same metal content; the corrections cancel.
- **Rule update:** "never mix energy sources" still holds: all energies come from one calculator, with the published correction scheme of that calculator's training data applied on top.

## 2026-12-05 — Reference hosts (step 4) and rock-salt comparison for α-Fe2O3
- **Step 4 added:** Li extraction from LiCoO2 and LiMn2O4 against experiment (`benchmarks/reference_hosts.yaml`), tolerances ±0.5 V and ±3 percentage points, set before the first run. All four checks pass. Strain is accurate (LiCoO2 c-axis +2.45% vs +2.5%; LiMn2O4 ΔV −6.0% vs −7.6%). Voltages are 0.35–0.5 V low (3.60 vs 4.1 V; 3.81 vs 4.15 V); the LiCoO2 voltage passes by 0.001 V. MatterSim voltages should be read as about 0.3–0.5 V too low.
- **Rock-salt comparison added for α-Fe2O3:** with the corrected hull, α-Fe2O3 was caught only at x = 1 and only by 19 meV/atom of hull distance. Bulk α-Fe2O3 is reported to change from hexagonal to cubic close-packed oxygen on lithiation (Larcher et al., J. Electrochem. Soc. 150, A133 (2003)), which a local relaxation cannot reach. The rock-salt arrangement is now built explicitly (12 random cation orderings sampled, best 3 relaxed) and compared with lithiated corundum, the same rule as the spinel 8a→16c move.
- **Result:** rock-salt is lower by 0.022 eV per formula unit at x = 0.5 (marginal) and by 0.40 eV per formula unit at x = 1 (decisive). `framework_changed` is raised at both.
- **Open:** the same comparison has not been run on CrO2, where the thesis saw no rock-salt phase to x = 0.5; that would test that the rule does not fire where it should not.
- **Decided by:** user, 2026-12-05 (step 4 first, then the transformed corundum arrangement).

## 2026-12-06 — Rock-salt and layered comparison on CrO2 (specificity check)
- **Why:** the transformed-arrangement rule had fired on every system tried (Fe3O4, α-Fe2O3). The thesis saw no rock-salt or layered LiCrO2 phase in LixCrO2 up to x = 0.5.
- **Random rock-salt (same check as α-Fe2O3):** lithiated rutile is lower at every x, by 0.40 / 0.31 / 0.20 / 0.10 eV per formula unit at x = 0.1 / 0.2 / 0.3 / 0.5. The rule does not fire. With half the octahedral sites empty, random orderings are a weak upper bound, so this alone is not strong evidence.
- **Layered O3 LixCrO2 (ordered alternative):** rutile is lower by 0.35 / 0.21 / 0.09 eV per formula unit at x = 0.1 / 0.2 / 0.3; at x = 0.5 the layered arrangement is lower by 0.05 eV per formula unit, so `framework_changed` is raised at x = 0.5. Linear interpolation puts the crossover near x ≈ 0.43.
- **Reading:** the rule stays quiet where the thesis found reversibility (x ≤ 0.2) and fires where the thesis found irreversibility and loss of rutile order (shoulders from x = 0.3–0.4, destruction of long-range order beyond 0.5 at 60 °C). It is a thermodynamic test: it says a transformation is favoured, not that it happens at room temperature. The thesis still observed rutile at x = 0.5.
- **Open:** whether a flag raised by an energy comparison should be distinguished from one raised by atoms actually moving in the relaxation.

## 2026-12-06 — Framework flag split in two
- **Change:** `framework_changed` is now raised only when host atoms actually move during relaxation (NiO, CoO; Fe3O4 where no spinel start survives). A new flag, `framework_change_favoured`, is raised when an explicitly built alternative arrangement is lower in energy while the host framework is still a local minimum (Fe3O4 at low x, α-Fe2O3, CrO2 at x = 0.5). Both count against a candidate.
- **Why:** the energy comparison is a thermodynamic statement. The thesis observed rutile CrO2 at x = 0.5 at room temperature although the layered arrangement is lower in energy there; one flag for both cases read as a contradiction of the measurement.
- **Decided by:** user, 2026-12-06.

## 2026-12-06 — Magnetism proxy built; Fe3O4 magnitude check relaxed to sign only
- **Built:** `magnetism.py` (curated ordering temperatures, `dM_proxy` with the coupling rule and the framework rule) and calibration step 2 as explicit checks.
- **CrO2:** −25% per 0.1 Li against −20 ± 2% measured; −75% at x = 0.5 against −70% (the counting model's net moment reverses near x = 0.4; the thesis states the model for x < 0.2 only).
- **Fe3O4 mismatch:** the proxy gives −12.5% to −100% at x = 0.5 and −100% at x = 1 and 2, because the rock-salt arrangement is favoured from x = 0.5 and the framework rule removes the room-temperature moment. The thesis measured about 0 up to x ≈ 1 and −53% to −75% near x = 2.
- **Decision:** the Fe3O4 criterion is now "framework flag raised and ΔM zero or negative at every x". The magnitudes stay in the report with status `documented_limit`. A fitted transformed-fraction parameter was rejected: nothing would predict it for a new material.
- **Why acceptable:** the proxy describes full equilibrium; the thesis attributes the measured values to kinetics, unreacted cores and a hematite impurity, and calls the mechanism unclear.
- **Decided by:** user, 2026-12-06.

## 2026-12-06 — Working ion made a parameter
- **Change:** the inserted/extracted ion is read from `working_ion` in `config/thresholds.yaml` (site-rejection distances and bcc reference per ion) and used by the sweeps, the voltage reference, the hull chemical system and the NEB. Li values are unchanged. Na values are uncalibrated starting points.
- **Not changed:** the thesis-specific Fe3O4 arrangement builder stays Li-only; result keys such as `n_li` keep their names.
- **Decided by:** user, 2026-12-06.

## 2026-12-06 — Li migration barriers (kinetics.py), method and first results

**Method.** Dilute limit, fixed cell, one Li in a supercell with at least 8 Å between images. The lowest-energy
interstitial site is relaxed, its symmetry copies (operations taken from the ideal structure) give the site
network, one NEB is run per symmetry class of hop, and the lowest barrier that percolates is found per lattice axis.

**Changes made while getting the two thesis hosts to run** (five runs; the first four are not to be used):
- Symmetry operations come from the ideal host: the relaxed, charge-ordered Fe3O4 cell is analysed as P1.
- An off-centre ion is assigned to the nearest high-symmetry site (`site_snap_A` = 0.8 Å); the wider average is
  kept only when it gives a smaller orbit, otherwise it merges the rutile channel sites 1.5 Å apart.
- Hops grouped by symmetry class, not length; hops passing within 0.5 Å of another site are dropped.
- Two-stage NEB (plain band, then climbing image). Bands longer than 3.6 Å get more than five images.
- Barrier = largest climb anywhere along the path, not highest image minus start (Fe3O4 paths dip below the start).
- Bug fixed: in a supercell the relaxed ion can sit in any unit cell; hop targets were built in the first cell, so
  bands ran between the wrong sites. Each hop now records `ion_displacement_A` next to its nominal length.
- If a hop class does not converge and the remaining paths exceed the limit, the flag is `kinetics_incomplete`,
  not `slow_kinetics`.

**Results (MatterSim 5M, CPU).**
- CrO2: 0.011 eV along c (1.49 Å hop); 2.13 eV between channels (same saddle in three hop classes); 6.39 eV
  straight along a. One-dimensional conductor; no `slow_kinetics`.
- Fe3O4: every hop between 0.08 and 0.29 eV; percolation 0.16 eV. Not a pinned number: the Li sits about 0.6 Å off
  16c in a charge-ordered host, symmetry copies of the site differ by up to ±0.18 eV, the starting site and orbit
  changed between runs (16 sites in two runs, 44 in the last), and earlier runs gave 0.13 and about 0.35 eV.
  Read as "0.1–0.35 eV, below the 0.6 eV limit".

**Consequence.** Neither host is flagged slow, so the dilute barrier does not account for the kinetic limits the
thesis saw (CrO2 poor reversibility from x = 0.3; Fe3O4 dense film lithiating at the surface only). Those depend on
things this calculation leaves out: blocking in a one-dimensional channel, concentration dependence, and the Fe
8a to 16c move. Thresholds unchanged.

## 2026-12-06 — Fe3O4 barrier tightened; full run after the working-ion change
- **Method change (distorted hosts):** the site network and hop classes are built on the ideal cell; the snap to the
  high-symmetry site is a wide average followed by a narrow one (always lands on 16c for Fe3O4); when the relaxed
  host has lost symmetry, `hops_sampled_distorted_host` (6) symmetry-related hops are run per class and the class
  barrier is their median, with minimum and maximum reported. Image spacing 0.6 → 0.4 Å.
- **Fe3O4 result:** median 0.28 eV (0.22–0.33, 6 of 6 hops) in a standalone run; median 0.21 eV (0.07–0.41, 5 of 6)
  in the benchmark run. The two runs started from different off-centre Li positions in the charge-ordered host.
  Quote as 0.2–0.3 eV; below the 0.6 eV limit in every hop of both runs.
- **CrO2 result:** unchanged, 0.011 eV along c and 2.13 eV between channels. With 11 images the straight a-axis hop
  relaxes onto the same 2.13 eV crossing (it was 6.39 eV with 7).
- **Full run (Li):** all four steps pass. Thesis and reference hosts unchanged within rounding. The highest-x states
  of NiO and CoO (collapsed structures) are not reproducible run to run (NiO step voltage 0.48 vs 1.15 V); flags
  unchanged.
- **CHGNet reduced-site assignment:** unresolved for both thesis hosts at x = 0.5 (largest moment change not
  separated from the next); `dM_proxy` keeps using the curated magnetic model.

## 2026-12-11 — Screening loop built (fetch.py Stage 0, pipeline.py, rank.py, run.py)
- **Go-ahead:** user, 2026-12-10, after calibration steps 1–4 passed.
- **Config hash:** covers every threshold the calibration reads; `stage0` and `screen` are excluded, so tuning the
  host filter does not invalidate the calibration. The hash was stamped into `thesis_validation.json` by a
  post-processing pass (`--only-magnetism`), not a new full run.
- **Generic framework test:** the Fe3O4-specific 8a → 16c comparison is not general. Every host gets the
  random-ordering rock-salt comparison (same atoms, ccp oxygen); single-metal MO2 hosts also get the layered one.
  Smoke run: Fe3O4 is flagged `framework_change_favoured` at the lowest x and `framework_changed` above it;
  CrO2 keeps rutile in relaxation, with layered favoured from x = 0.5. Both agree with the calibration.
- **Lowest composition lowered to x = 0.125 per redox-active ion.** In the smoke run with 0.25 as the lowest, both
  thesis hosts failed the gate on `conversion_likely` (68 meV/atom each). The thesis found CrO2 workable near
  x = 0.1, so judging at 0.25 would reject the one host known to work at low x.
- **Selection order after named hosts:** curated ordering temperature known, experimentally observed, lower MP hull
  energy, fewer sites, mp-id. About 700 entries tie on the first four keys, so the tail of a 25-host list is arbitrary.
- **Curated data added, unverified:** ten ordering temperatures entered from memory (Coey), and magnetic models for
  CoFe2O4, MgFe2O4, CuFe2O4 whose reduction rule is assumed by analogy with Fe3O4 (`coupling_assumed` flag).
- **Not built:** Li-containing hosts (extraction track); the MP insertion-electrode cross-reference returns no entry
  for the hosts tried so far.

## 2026-12-11 — First 25-host screen (reports/screen_20261211T030218Z.*)
- **Run:** MatterSim 5M on CPU, about 6 h; 13 pass the gates at x = 0.125 per redox ion, 12 fail. Barriers for the
  top five passers.
- **Added after reading the results:** a host with no hull (YbFe2O4: no Yb reference) fails with
  `conversion_not_tested`; a relaxed host more than 10% from the MP volume gets `host_volume_far_from_mp`
  (MnFe2O4, +17.6%).
- **Weaknesses the screen exposed (thresholds unchanged, nothing retuned):**
  - α-Fe2O3, a negative control, passes the gates at x = 0.125 (hull 29 meV/atom, rock-salt not yet favoured). It is
    caught only from x = 0.25 and by `slow_kinetics` (1.68 eV).
  - Fe3O4 fails on `framework_changed` with a 1.14 Å cation displacement against a 1.0 Å limit, while CoFe2O4 and
    MnFe2O4 pass at the same x with 0.35–0.40 Å and change framework at x = 0.5 just as Fe3O4 does. The generic
    rock-salt comparison does not find rock-salt favoured for Fe3O4 below x = 0.5, unlike the 8a → 16c comparison
    used in calibration.
  - `model_disagreement` is raised on 20 of 25 hosts and does not discriminate.
  - The MP insertion-electrode cross-reference returned no entry for any host.
