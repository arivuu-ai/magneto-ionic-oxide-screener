# CLAUDE.md — Magneto-Ionic Oxide Screening Pipeline (Materials Project + MatterSim)

## Mission
Build an open-source screening pipeline that **prioritises** transition-metal oxide hosts for reversible, room-temperature magneto-ionic modulation by Li+ insertion/extraction. The output is a ranked, auditable shortlist for experiment, not a prediction of device performance.

The pipeline is calibrated against the two systems measured in my MIT PhD thesis (spinel Fe3O4, rutile CrO2; http://hdl.handle.net/1721.1/44280) and against negative controls. Neither system is a clean reversible positive: the test is whether the pipeline reproduces the composition boundaries the thesis observed. No candidate screening runs until calibration passes.

## What each tool is allowed to claim
| Quantity | Source | Status |
|---|---|---|
| Relaxed geometry, per-axis strain, ΔV | MatterSim (primary), CHGNet (cross-check) | Computed |
| Insertion voltage, lithiated-phase hull distance | MatterSim energies on a MatterSim-relaxed Li–M–O phase set | Computed, ranking-grade |
| Li migration barrier | MatterSim NEB, top-N only | Computed, ranking-grade (uMLIPs soften the PES; barriers skew low) |
| Which cation is reduced | CHGNet site magmom magnitudes + electron counting | Proxy |
| Net ΔM | Electron counting on the host's known collinear ordering, plus a coupling rule for the reduced ion and a framework-change rule (see Stage 2) | Proxy; always labelled `dM_proxy` |
| Magnetic ordering, ordering temperature | Curated literature table; MP only as fallback | Looked up, never computed |

## Physics guardrails (non-negotiable)
- **No magnetism from MatterSim.** It returns energies, forces, stresses only.
- **CHGNet magmoms are unsigned magnitudes.** They indicate valence/spin state per site, not ordering. Never sum them to get a net moment. Net moment needs the sublattice signs from the host's known ordering.
- **MP `ordering` is not ground truth.** Most MP entries are ferromagnetically initialised. Use it only as a fallback and tag the row `ordering_source=mp_default`.
- **Room temperature must be justified.** A candidate needs a cited Tc/TN > 300 K in `data/curated/ordering_temperatures.csv`. Missing value → `Tc_unknown` flag and ranked below known ones; never guessed.
- **Never mix energy sources.** Hull distances and voltages use only energies from one calculator. Do not combine MatterSim energies with MP corrected DFT energies in one phase diagram. The MP2020 corrections (oxide anion and GGA/GGA+U mixing constants) are applied to the calculator's own energies before any hull is built: both models reproduce raw PBE for metals and raw PBE+U for oxides, which are not on one scale (see `benchmarks/CALIBRATION_LOG.md`).
- **Never fabricate a benchmark target.** Experimental targets come from the thesis values in `benchmarks/thesis_targets.yaml`. If a field is empty, the comparison is reported as `no_target`, not filled in.
- **Non-converged relaxations are failures**, recorded with a reason, never silently kept.

## Screening criteria
All thresholds live in `config/thresholds.yaml`. Values below are starting defaults, to be re-tuned in the calibration stage so both positives pass and the negatives fail.

**Stage 0 — host filter (MP data only)**
- Contains O and at least one of Fe, Cr, Co, Mn, Ni, V. Ternaries allowed (spinel ferrites are prime candidates).
- Host `energy_above_hull` ≤ 50 meV/atom. This is a *synthesizability* filter only. Benchmark hosts are exempt and their value is reported (rutile CrO2 is metastable).
- ≤ 40 sites in the primitive cell; no radioactive elements; no H.
- At least one redox-active cation with an accessible lower oxidation state.
- Li-free hosts are screened for insertion. Li-containing hosts are screened for extraction as a separate track.
- Cross-reference MP `insertion_electrodes` (working ion Li): where an entry exists, record its voltage and volume change as an independent check.

**Stage 1 — insertion, relaxation, topotactic check**
- Li sites: Voronoi interstitial candidates, symmetry-deduplicated, from all-atom and anion-sublattice Voronoi vertices, rejected if Li–O < 1.5 Å or Li–M < 1.7 Å (see `benchmarks/CALIBRATION_LOG.md`), then ranked by MatterSim energy.
- Compositions: x = 0.125, 0.25, 0.5, 1.0 Li per redox-active TM (`screen.x_per_redox_tm`), by greedy insertion (one Li at a time at the lowest-energy site, best of 2 relaxed), in the smallest supercell with edges ≥ 5 Å that holds the lowest x exactly. A host is judged at the lowest x: both thesis systems only work at low Li content. The dilute limit is covered by the Stage 2 barrier calculation.
- Relaxation: positions + cell (`FrechetCellFilter`), fmax 0.02 eV/Å, max 1000 steps, symmetry not constrained. Every host is relaxed twice, from its symmetric positions and from a 0.05 Å rattled copy, and the lower energy is the reference: a symmetric start cannot find a lower-energy distorted state (Fe3O4 charge ordering is the calibration example).
- **Topotactic test:** strip Li, compare host framework to the relaxed delithiated host with `StructureMatcher`; record max host-cation displacement. Displacement > 1.0 Å or no match → `framework_changed`. A local relaxation cannot cross a cation-migration barrier, so known alternative arrangements are built explicitly and compared in energy with the undisturbed framework at each x: for spinels the tetrahedral cation moved to an empty octahedral 16c site; for corundum and rutile a rock-salt (cubic close-packed) arrangement, and for MO2 hosts the layered LixMO2 structure. Two flags keep the cases apart: `framework_changed` means host atoms actually moved in the relaxation; `framework_change_favoured` means an alternative arrangement is lower in energy while the host framework is still a local minimum (thermodynamically favoured, possibly slow at room temperature). Both count against a candidate. The comparison is only as good as the alternatives built, and the ordering searches are not exhaustive.
- **Conversion test:** hull distance of LixHost in the Li–M–O system, built from MP's competing phases re-relaxed with the same calculator. > 50 meV/atom → `conversion_likely`.
- **Voltage:** average insertion voltage vs Li/Li+ per x step, using bcc Li from the same calculator. ≤ 0 V → fail. Report it; the usable window depends on the electrolyte.
- **Strain:** ΔV and per-axis lattice strain per x. ΔV ≤ 8% pass, 8–15% caution, > 15% fail. Largest single-axis strain is reported separately, since films are clamped in-plane.
- **Model agreement:** repeat the lowest-energy structures with CHGNet. Disagreement in ΔV > 3 percentage points or in voltage > 0.3 V → `model_disagreement`.

**Stage 2 — top-N only**
- Li migration barrier by climbing-image NEB along the shortest percolating path, per crystallographic direction where the framework is anisotropic (rutile: fast along c, slow in the ab plane). ≤ 0.6 eV pass, > 0.6 eV `slow_kinetics`. Required for every shortlisted candidate: kinetics decided the outcome in both thesis systems. Dilute limit, fixed cell; the site network is built on the ideal cell, and where the relaxed host has lost symmetry (charge-ordered Fe3O4) several symmetry-related hops are run and the median reported with its range. The dilute barrier did not reproduce the thesis kinetic limits (both hosts pass), so a pass here is necessary, not sufficient.
- `dM_proxy`: assign the reduced site from CHGNet magmom change, then apply spin-only electron counting on the host ordering with two rules taken from the thesis:
  - *Coupling rule:* the reduced ion's spin direction is set by its superexchange with its neighbours, not inherited from the host. Example: in CrO2 a Cr3+ (d3) couples antiparallel to the Cr4+ (d2) lattice, giving −5 μB per Li, not +1.
  - *Framework rule:* where `framework_changed` or `framework_change_favoured` is raised, the room-temperature moment of the transformed fraction is taken as lost (lithiated rock-salt Fe oxide orders near 150 K).
  Report signed ΔM in μB per Li and as % of host moment. AFM or compensated hosts that gain a net moment are a separate "switch-on" class.

**Ranking:** hard gates first, then lexicographic on (no flags, Tc known, |dM_proxy| per % strain). No opaque weighted score. Every row carries each raw metric and each pass/fail reason.

## Calibration (mandatory before any screening)
`python -m screener.benchmark` writes `benchmarks/thesis_validation.json` and exits non-zero on failure.
1. **Host structures:** MatterSim and CHGNet lattice parameters in two tiers: a warning beyond 3% of experiment (Fe3O4 a = 8.396 Å; CrO2 a = 4.421 Å, c = 2.916 Å), and a hard gate at 2% of the Materials Project GGA(+U) value (needs `MP_API_KEY`; status is `incomplete` without it). The reference is the lowest-energy GGA(+U) relaxation in the target space group, not the MP summary structure, which is usually r2SCAN while both models are trained on PBE(+U). MatterSim is the primary model and the only one the hard gate applies to; a CHGNet miss is a warning. CHGNet is used for site-moment valence counting (reliable for localized Fe, not for itinerant Cr in CrO2) and as a loose cross-check. MP ids are pinned in `benchmarks/targets.yaml` and verified against formula and space group (Fd-3m, P4_2/mnm) at load.
2. **Thesis boundaries:** Fe3O4 and CrO2 through the full Stage 1–2 path, compared against `benchmarks/thesis_targets.yaml`. The pipeline must reproduce:
   - CrO2: rutile framework retained in relaxation to x = 0.5 (no `framework_changed`; `framework_change_favoured` is allowed from x ≈ 0.3); acceptable at x ≈ 0.1 and flagged (strain, kinetics or disorder) by x = 0.3–0.5; ΔM negative, about −20% per 0.1 Li at low x; voltages inside 0.9–4.5 V.
   - Fe3O4: ΔM zero or negative at every x, with the loss of room-temperature moment tied to 8a Fe moving to 16c (rock-salt-like). The magnitudes (thesis: little change up to x ≈ 1, then −53% to −75% near x = 2) are reported but not gated: `dM_proxy` is an equilibrium statement with no transformed fraction, and it gives full loss from x ≈ 1; `framework_changed` or `framework_change_favoured` must be raised by x ≈ 1–2; voltages inside roughly 1.0–3.0 V.
   - Thin-film vs nanoparticle and 20 °C vs 60 °C differences are kinetic; they are checked against the Li migration barrier, not the equilibrium numbers.
3. **Negative controls:** known conversion-type oxides (NiO, CoO, α-Fe2O3) must be flagged `conversion_likely`, `framework_changed` or `framework_change_favoured`.
4. **Reference intercalation hosts:** LiCoO2 and LiMn2O4 extraction volume changes and voltages against literature, to check the energy and strain machinery independently of magnetism.
5. If a positive fails a gate or a negative passes, fix the method or retune thresholds, and record the change in `benchmarks/CALIBRATION_LOG.md`.

## Environment
- Python 3.12 exactly, in `.venv`; versions pinned in `requirements.lock`. torch (2.5.1+cu121) is reused from the base conda install to save disk, so it is not in the lock file.
- `mp-api`, `pymatgen`, `pymatgen-analysis-defects`, `ase`, `mattersim`, `chgnet` (required, not optional).
- `MatterSimCalculator(load_path="MatterSim-v1.0.0-5M.pth", device="cuda")` on the local RTX 4090 (24 GB). Fall back to the 1M model on CPU for tests.
- The working ion (Li by default) is set in `config/thresholds.yaml` under `working_ion`; calibration has only been run for Li.
- `MP_API_KEY` from the environment only. Never written to disk, logs, or the repo.

## Repo structure
- `src/screener/`
  - `config.py` — loads `config/thresholds.yaml`
  - `fetch.py` — MP queries, Stage 0 filter, on-disk cache
  - `lithiate.py` — interstitial site generation, composition enumeration
  - `relax.py` — calculator factory (MatterSim / CHGNet), relaxation, convergence records
  - `stability.py` — topotactic match, single-calculator phase diagram, voltage, strain
  - `kinetics.py` — NEB barriers
  - `magnetism.py` — curated Tc lookup, reduced-site assignment, `dM_proxy`
  - `pipeline.py` — Stage 1 for one MP host (sweep, alternatives, cross-check, magnetic block)
  - `rank.py` — gates, ordering, Markdown + CSV report
  - `benchmark.py`, `run.py` — entry points
- `config/thresholds.yaml`
- `data/cache/` (git-ignored), `data/curated/ordering_temperatures.csv` (with a citation per row)
- `benchmarks/` — `targets.yaml`, `thesis_targets.yaml`, `thesis_validation.json`, `CALIBRATION_LOG.md`
- `tests/` — unit tests on mocked MP responses; GPU smoke test marked `@pytest.mark.gpu`

## Commands
- `pytest -q` — unit tests, CPU only, no network
- `pytest -q -m gpu` — MatterSim smoke test (Si and Fe3O4 single relaxations)
- `python -m screener.benchmark` — calibration
- `python -m screener.run --elements Fe,Cr,Mn --max-candidates 25 --top-n 5` — screen and report; refuses to run if calibration has not passed for the current config hash. Results per host are cached under `data/cache/screen/` (an interrupted run resumes); reports go to `reports/`. `--include F1,F2` puts named formulas first; `--list-only` prints the selection and stops. The config hash covers every threshold the calibration reads; the `stage0` and `screen` sections are excluded.

## Reproducibility and reporting
- Cache every MP response under `data/cache/` keyed by query and MP database version.
- Every report row cites: `mp-id`, formula, space group, host `E_hull`, x, ΔV and per-axis strain, voltage, lithiated hull distance, max host-cation displacement, barrier (if run), `dM_proxy`, Tc and its citation, all flags.
- Every report header records: MP database version, model checkpoint names, package versions, config hash, git commit.
- Licence MIT. Cite Materials Project (CC BY 4.0), MatterSim, and CHGNet in the README.

## Build order
1. Environment, `relax.py`, GPU smoke test.
2. Host-structure calibration (step 1 above).
3. `lithiate.py` + `stability.py`, then positives, negatives, reference hosts.
4. `magnetism.py` + `kinetics.py`.
5. `fetch.py` + `rank.py`, then the first 25-candidate screen. Include the candidates named in the thesis's future-work section: CuFe2O4, MgFe2O4, CoFe2O4 and Ti-substituted CrO2.
