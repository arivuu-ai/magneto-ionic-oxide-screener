# Magneto-Ionic Oxide Screener

A screening pipeline that looks for transition-metal oxides whose magnetism can be switched, reversibly and at room temperature, by moving lithium ions in and out of the crystal.

It produces a ranked, auditable shortlist of materials worth trying in the lab. It does not predict device performance.

> **Status:** calibration against known materials passes (lithium). The screening loop is built; the first 25-host screen is the current work.

## The idea

A battery electrode stores charge by letting Li+ ions slide into gaps in a crystal. Each Li+ that enters brings one electron with it, and that electron lands on a metal ion in the host.

In a magnetic oxide, the metal ions are also what carry the magnetism. Adding an electron changes how many unpaired spins that ion has, so the magnetization of the whole material changes. Pull the lithium back out and, ideally, the magnetization returns.

This is **magneto-ionic control**: tuning a magnet with a small voltage instead of a magnetic field or a large current. It is interesting for low-power memory and tunable magnetic devices.

## What makes a good host

Most oxides fail at this. A useful one has to satisfy several conditions at once:

| Requirement | Why it matters |
|---|---|
| **The crystal framework survives** | Lithium must slot into existing gaps (a *topotactic* reaction). If the metal ions rearrange, the change is usually not reversible. |
| **It does not fall apart chemically** | Many oxides react with lithium to form metal particles plus Li2O (a *conversion* reaction). That destroys the magnet rather than tuning it. |
| **It does not swell too much** | Large volume change cracks particles and delaminates films. |
| **Lithium can actually move** | A site that is stable but unreachable is useless. In practice, slow lithium motion often decides the outcome. |
| **The magnetism changes by a useful amount** | The added electrons must change the net moment, not cancel out. |
| **It is magnetic at room temperature** | The ordering temperature must be well above 300 K. |

The pipeline checks each of these in turn and records which ones a material passes or fails, with the raw numbers.

## How it works

1. **Find hosts.** Pull candidate oxide structures from the [Materials Project](https://materialsproject.org) database.
2. **Insert lithium.** Locate the empty sites lithium could occupy and build structures at several lithium contents.
3. **Relax and measure.** Let each structure settle to its lowest-energy shape, then measure swelling, the voltage at which lithium goes in, whether the framework moved, and whether the material would rather decompose.
4. **Estimate the magnetic change.** Work out which metal ion took the electron and count the effect on the net moment.
5. **Check lithium mobility** for the best candidates.
6. **Rank.** Hard pass/fail gates first, then a simple, transparent ordering. No opaque combined score.

### Machine-learned interatomic potentials

Step 3 would normally need quantum-mechanical calculations (DFT) that take hours per structure. Instead the pipeline uses **machine-learned interatomic potentials**: neural networks trained on millions of DFT calculations that predict energies and forces in seconds.

- **MatterSim** is the primary model for structures and energies.
- **CHGNet** is an independent cross-check, and also indicates the charge state of each metal ion.

These models are fast but approximate, so their results are treated as *ranking-grade*: good for sorting candidates, not for quoting precise values.

## What the pipeline will not claim

- **Magnetism is not computed from first principles.** The magnetic change is an electron-counting estimate, always labelled as a proxy.
- **Ordering temperatures are looked up** from cited literature, never calculated or guessed.
- **A missing value is reported as missing.** Experimental targets are never filled in by assumption.

## Calibration against real experiments

Before any new material is screened, the pipeline must reproduce what is already known.

**Thesis systems.** Two materials were measured experimentally in the author's MIT PhD thesis ([hdl.handle.net/1721.1/44280](http://hdl.handle.net/1721.1/44280)):

- **CrO2 (rutile):** magnetization drops by about 20% per 0.1 Li; reversible only at low lithium content.
- **Fe3O4 (spinel, magnetite):** little magnetic change at first, then loss of magnetization as iron ions shift and the structure becomes rock-salt-like.

Neither is a clean success story. The test is whether the pipeline finds the same composition limits the experiments did.

**Negative controls.** NiO, CoO and α-Fe2O3 are known to break down on lithiation. The pipeline must flag them.

**Reference battery materials.** LiCoO2 and LiMn2O4 check the voltage and swelling calculations against well-established literature values.

Every change to a method or threshold made during calibration is recorded, with its reason, in [`benchmarks/CALIBRATION_LOG.md`](benchmarks/CALIBRATION_LOG.md).

## Getting started

Requires Python 3.12 and a free [Materials Project API key](https://materialsproject.org/api) in the `MP_API_KEY` environment variable.

```bash
pytest -q                      # unit tests (CPU, no network)
python -m screener.benchmark   # run the calibration
python -m screener.run --elements Fe,Cr,Mn --max-candidates 25 --top-n 5   # screen; reports in reports/
```

Results are written to `benchmarks/thesis_validation.json`. Thresholds live in `config/thresholds.yaml`. The detailed design, criteria and build plan are in [`CLAUDE.md`](CLAUDE.md).

## Acknowledgements

- **Materials Project** — A. Jain et al., *APL Materials* 1, 011002 (2013). Data used under CC BY 4.0.
- **MatterSim** — H. Yang et al., arXiv:2405.04967 (2024).
- **CHGNet** — B. Deng et al., *Nature Machine Intelligence* 5, 1031 (2023).

## Licence

MIT
