"""Screen Materials Project oxide hosts and write a ranked report.

    python -m screener.run --elements Fe,Cr,Mn --max-candidates 25 --top-n 5

Refuses to run unless `python -m screener.benchmark` has passed for the
current calibration settings. Results are cached per host under
data/cache/screen/, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from importlib.metadata import version

from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from . import relax as rx
from .config import ROOT, calibration_config_hash, thresholds, working_ion
from .fetch import candidate_docs, insertion_electrode_reference, select_candidates
from .kinetics import migration_barriers
from .magnetism import ordering_temperature
from .pipeline import add_spinel_test, host_structure, screen_host
from .rank import rank, write_csv, write_markdown
from .stability import build_phase_diagram
from .structures import metal_bcc

to_atoms = AseAtomsAdaptor.get_atoms
BENCH = ROOT / "benchmarks" / "thesis_validation.json"
CACHE = ROOT / "data" / "cache" / "screen"
REPORTS = ROOT / "reports"


def calibration_status(th: dict) -> tuple[bool, str]:
    """(ok, reason). Calibration must have passed with the current calibration settings."""
    if not BENCH.exists():
        return False, "benchmarks/thesis_validation.json not found: run python -m screener.benchmark"
    rep = json.loads(BENCH.read_text())
    if not rep.get("calibration_passed"):
        return False, "calibration has not passed"
    if rep.get("config_hash") != calibration_config_hash(th):
        return False, "calibration settings changed since the benchmark passed: rerun the benchmark"
    if rep.get("working_ion") != working_ion(th)["symbol"]:
        return False, "calibration was run for a different working ion"
    return True, "passed"


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "not a git repository"


def _li_reference(calc, th: dict) -> float:
    ion = working_ion(th)
    _, rec = rx.relax(to_atoms(metal_bcc(ion["symbol"], ion["bcc_a"])), calc,
                      th["relax"]["fmax"], th["relax"]["max_steps"])
    return rec["energy_eV"] / rec["n_atoms"]


def cached_phase_diagram(chemsys: tuple, calc, th: dict, tag: str):
    """`build_phase_diagram`, with the relaxed-phase energies kept on disk for an interrupted run."""
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition

    path = CACHE / f"hull_{'-'.join(chemsys)}_{tag}.json"
    if path.exists() and path.stat().st_size:
        saved = json.loads(path.read_text())
        entries = [PDEntry(Composition(e["composition"]), e["energy"], name=e["name"])
                   for e in saved["entries"]]
        return PhaseDiagram(entries), saved["info"]
    pd, info = build_phase_diagram(list(chemsys), calc, th)
    if pd is not None:
        path.write_text(json.dumps({"info": info, "entries": [
            {"composition": e.composition.formula, "energy": e.energy, "name": e.name}
            for e in pd.all_entries]}))
    return pd, info


def main(argv=None) -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--elements", default="Fe,Cr,Mn")
    ap.add_argument("--max-candidates", type=int, default=25)
    ap.add_argument("--top-n", type=int, default=5, help="hosts that get a migration barrier")
    ap.add_argument("--no-cross-check", action="store_true", help="skip the CHGNet repeat")
    ap.add_argument("--include", default="", help="extra formulas to screen first, comma separated")
    ap.add_argument("--list-only", action="store_true", help="print the selected hosts and stop")
    args = ap.parse_args(argv)

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    th = thresholds()
    ok, reason = calibration_status(th)
    if not ok:
        log(f"refusing to screen: {reason}")
        return 2
    ion = working_ion(th)["symbol"]
    elements = [e.strip() for e in args.elements.split(",") if e.strip()]
    extra = [f.strip() for f in args.include.split(",") if f.strip()]
    th["screen"]["always_include"] = th["screen"]["always_include"] + extra
    data = candidate_docs(elements, th, ion)
    if data is None:
        log("no MP_API_KEY and no cached Stage 0 query")
        return 2
    rt = th["magnetism"]["room_temperature_K"]
    selected, rejected = select_candidates(
        data["docs"], th, args.max_candidates,
        has_tc=lambda d: ordering_temperature(d["formula"], rt, d["spacegroup"])["temperature_K"] is not None,
        working=ion)
    log(f"Stage 0: {len(data['docs'])} MP entries, {len(rejected)} rejected, {len(selected)} selected")
    for d in selected:
        log(f"  {d['mp_id']:>12}  {d['formula']:<12} {d['spacegroup']:<10} "
            f"hull {1000 * d['e_above_hull_eV_per_atom']:.0f} meV  {d['selected_as']}")
    if args.list_only:
        return 0

    device = rx.default_device()
    ckpt = rx.checkpoint_name("mattersim", device)
    cfg = calibration_config_hash(th)
    calc = rx.get_calculator("mattersim", device)
    e_li = _li_reference(calc, th)
    calc2 = e_li2 = None
    if not args.no_cross_check:
        calc2 = rx.get_calculator("chgnet", device)
        e_li2 = _li_reference(calc2, th)
    CACHE.mkdir(parents=True, exist_ok=True)
    # The spinel comparison was added after the first screen and is applied to cached
    # results by `add_spinel_test`, so its settings are kept out of the cache key.
    sweep_settings = {k: v for k, v in th["screen"].items() if k != "spinel"}
    screen_hash = hashlib.sha256(json.dumps(sweep_settings, sort_keys=True).encode()).hexdigest()[:8]

    def host_tag(mp_id):
        return f"{mp_id}_{cfg}_{screen_hash}_{ckpt.replace('.pth', '')}{'' if calc2 else '_nocross'}"

    pds: dict = {}
    results = []
    for i, d in enumerate(selected, 1):
        tag = host_tag(d["mp_id"])
        path = CACHE / f"{tag}.json"
        if path.exists() and path.stat().st_size:
            res = json.loads(path.read_text())
            log(f"[{i}/{len(selected)}] {d['formula']} ({d['mp_id']}): cached")
            if add_spinel_test(res, calc, th, log=lambda m: log(f"  {m}")):
                path.write_text(json.dumps(res))
            results.append(res)
            continue
        log(f"[{i}/{len(selected)}] {d['formula']} ({d['mp_id']}) ...")
        chemsys = tuple(sorted(set(d["elements"]) | {ion}))
        if chemsys not in pds:
            log(f"  hull {'-'.join(chemsys)} ...")
            pds[chemsys] = cached_phase_diagram(chemsys, calc, th, f"{cfg}_{ckpt.replace('.pth', '')}")
        pd, pd_info = pds[chemsys]
        try:
            res = screen_host(d, calc, e_li, th, pd, calc2, e_li2, log=lambda m: log(f"  {m}"))
        except Exception as exc:      # one host must not stop the screen; the failure is reported
            res = {k: d[k] for k in ("mp_id", "formula", "spacegroup", "selected_as", "hull_filter_waived")}
            res.update({"host_mp_e_above_hull_eV_per_atom": d["e_above_hull_eV_per_atom"],
                        "error": f"{type(exc).__name__}: {str(exc)[:200]}", "states": []})
        res["phase_diagram"] = {k: pd_info.get(k) for k in ("status", "reason", "phases_not_converged",
                                                           "phases_skipped_too_large")}
        res["phase_diagram"]["n_phases_used"] = len(pd_info.get("phases_used", []))
        res["mp_insertion_electrode"] = insertion_electrode_reference(d["mp_id"], d["elements"], ion)
        path.write_text(json.dumps(res))
        results.append(res)

    # Stage 2: migration barrier for the top-N hosts that pass the gates
    ranking = rank(results)
    by_id = {r["mp_id"]: r for r in results}
    docs_by_id = {d["mp_id"]: d for d in selected}
    top = [s for s in ranking if s["gate"] == "pass"][: args.top_n]
    for s in top:
        r = by_id[s["mp_id"]]
        if "kinetics" in r:
            continue
        log(f"barrier {r['formula']} ({r['mp_id']}) ...")
        try:
            unit = to_atoms(Structure.from_dict(r["relaxed_host_unit_cell"]))
            r["kinetics"] = migration_barriers(unit, calc, th, host_structure(docs_by_id[r["mp_id"]]))
        except Exception as exc:
            r["kinetics"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}",
                             "flags": ["kinetics_incomplete"]}
        if "error" in r["kinetics"]:
            r["kinetics"].setdefault("flags", ["kinetics_incomplete"])
        tag = host_tag(r["mp_id"])
        (CACHE / f"{tag}.json").write_text(json.dumps(r))
    ranking = rank(results)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    header = {
        "generated (UTC)": stamp,
        "working ion": ion,
        "elements queried": ", ".join(elements),
        "Materials Project database": data.get("db_version"),
        "primary model": ckpt,
        "cross-check model": rx.checkpoint_name("chgnet", device) if calc2 else "not run",
        "device": device,
        "packages": ", ".join(f"{p} {version(p)}" for p in ("mattersim", "chgnet", "pymatgen", "ase", "torch")),
        "calibration config hash": cfg,
        "git commit": _git_commit(),
        "barriers computed for": ", ".join(by_id[s["mp_id"]]["formula"] for s in top) or "none (no host passed the gates)",
    }
    REPORTS.mkdir(exist_ok=True)
    write_markdown(REPORTS / f"screen_{stamp}.md", header, results, ranking, len(rejected))
    write_csv(REPORTS / f"screen_{stamp}.csv", results, ranking)
    slim = [{k: v for k, v in r.items() if k != "relaxed_host_unit_cell"} for r in results]
    (REPORTS / f"screen_{stamp}.json").write_text(json.dumps(
        {"header": header, "thresholds": th, "ranking": ranking, "results": slim,
         "stage0_rejected": rejected}, indent=1))
    log(f"wrote reports/screen_{stamp}.md, .csv, .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
