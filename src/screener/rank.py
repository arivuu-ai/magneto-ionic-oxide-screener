"""Gates, ordering and the Markdown + CSV report.

No weighted score. A candidate is judged at the lowest Li content recorded
(the thesis systems only work at low x): hard gates first, then lexicographic
on (no soft flags, ordering temperature known, |dM_proxy| per % volume change).
Every row keeps each raw metric and each reason.
"""
from __future__ import annotations

import csv

from .pipeline import HARD_FLAGS

NOT_SOFT = set(HARD_FLAGS) | {"Tc_unknown"}
# MP summary cells are mostly r2SCAN and run about 4-6% smaller than these PBE-trained models;
# a larger gap means the model's host is probably not the structure MP describes.
HOST_VOLUME_LIMIT = 10.0

CSV_COLUMNS = [
    "rank", "gate", "mp_id", "formula", "spacegroup", "host_mp_e_above_hull_eV_per_atom",
    "hull_filter_waived", "x_per_redox_ion", "delta_V_percent", "axis_strain_percent",
    "max_abs_axis_strain_percent", "step_voltage_V", "average_voltage_V",
    "e_above_hull_eV_per_atom", "max_host_cation_displacement_A", "barrier_eV",
    "dM_proxy_percent", "dM_proxy_muB_per_Li", "Tc_K", "Tc_citation", "Tc_verified",
    "ordering_source", "flags",
]


def _dm_magnitude(st: dict):
    """Conservative |dM_proxy| in % for a state: the smaller end when a range is reported."""
    dm = st.get("dM_proxy")
    if not dm:
        return None
    v = dm["dM_proxy_percent"]
    if isinstance(v, list):
        vals = [abs(u) for u in v if u is not None]
        return min(vals) if len(vals) == len(v) and vals else None
    return None if v is None else abs(v)


def summarise(result: dict) -> dict:
    """Gate decision and ranking metrics for one screened host."""
    states = [s for s in result.get("states", []) if "x_per_redox_ion" in s or "n_li" in s]
    out = {"mp_id": result["mp_id"], "formula": result["formula"]}
    if result.get("error") or not states:
        return {**out, "gate": "fail", "gate_reasons": [result.get("error", "no state computed")],
                "soft_flags": [], "tc_known": False, "metric": None, "x_max_clean": 0.0,
                "judged_at_x": None}
    first = states[0]
    hard = [f for f in first.get("flags", []) if f in HARD_FLAGS]
    if first.get("e_above_hull_eV_per_atom") is None:
        hard.append("conversion_not_tested")       # no hull could be built: the gate cannot be passed
    x_clean = 0.0
    for st in states:
        if any(f in HARD_FLAGS for f in st.get("flags", [])):
            break
        x_clean = st.get("x_per_redox_ion", 0.0)
    kin = result.get("kinetics") or {}
    kin_flags = kin.get("flags", [])
    soft = sorted({f for f in first.get("flags", []) if f not in NOT_SOFT} | set(kin_flags))
    if abs(result.get("host_volume_change_vs_mp_percent") or 0.0) > HOST_VOLUME_LIMIT:
        soft.append("host_volume_far_from_mp")
    dm, dv = _dm_magnitude(first), abs(first.get("delta_V_percent", 0.0))
    return {**out, "gate": "fail" if hard else "pass", "gate_reasons": hard, "soft_flags": soft,
            "tc_known": "Tc_unknown" not in first.get("flags", []),
            "metric": None if dm is None else round(dm / max(dv, 0.1), 3),
            "x_max_clean": x_clean, "judged_at_x": first.get("x_per_redox_ion")}


def rank(results: list[dict]) -> list[dict]:
    """Summaries in ranked order, each with its 1-based `rank`."""
    rows = [summarise(r) for r in results]
    rows.sort(key=lambda s: (s["gate"] != "pass", bool(s["soft_flags"]), not s["tc_known"],
                             -(s["metric"] if s["metric"] is not None else -1.0),
                             -s["x_max_clean"], s["formula"], s["mp_id"]))
    for i, s in enumerate(rows, 1):
        s["rank"] = i
    return rows


def csv_rows(results: list[dict], ranking: list[dict]) -> list[dict]:
    by_id = {r["mp_id"]: r for r in results}
    rows = []
    for s in ranking:
        r = by_id[s["mp_id"]]
        tc = (r.get("magnetism") or {}).get("ordering_temperature", {})
        kin = r.get("kinetics") or {}
        base = {"rank": s["rank"], "gate": s["gate"], "mp_id": r["mp_id"], "formula": r["formula"],
                "spacegroup": r["spacegroup"],
                "host_mp_e_above_hull_eV_per_atom": round(r["host_mp_e_above_hull_eV_per_atom"], 4),
                "hull_filter_waived": r.get("hull_filter_waived"),
                "barrier_eV": kin.get("percolation_barrier_eV"),
                "Tc_K": tc.get("temperature_K"), "Tc_citation": tc.get("citation"),
                "Tc_verified": tc.get("citation_verified"),
                "ordering_source": (r.get("magnetism") or {}).get("ordering_source")}
        states = r.get("states") or [{}]
        for st in states:
            dm = st.get("dM_proxy") or {}
            rows.append({**base,
                         "x_per_redox_ion": st.get("x_per_redox_ion"),
                         "delta_V_percent": st.get("delta_V_percent"),
                         "axis_strain_percent": st.get("axis_strain_percent"),
                         "max_abs_axis_strain_percent": st.get("max_abs_axis_strain_percent"),
                         "step_voltage_V": st.get("step_voltage_V"),
                         "average_voltage_V": st.get("average_voltage_V"),
                         "e_above_hull_eV_per_atom": st.get("e_above_hull_eV_per_atom"),
                         "max_host_cation_displacement_A": st.get("max_host_cation_displacement_A"),
                         "dM_proxy_percent": dm.get("dM_proxy_percent"),
                         "dM_proxy_muB_per_Li": (dm.get("counting") or {}).get("dM_muB_per_Li"),
                         "flags": ";".join(st.get("flags", []) + kin.get("flags", [])
                                           + ([r["error"]] if r.get("error") else []))})
    return rows


def write_csv(path, results: list[dict], ranking: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(csv_rows(results, ranking))


def _fmt(v, nd=2):
    if v is None:
        return "–"
    if isinstance(v, list):
        return " to ".join(_fmt(u, nd) for u in v)
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def write_markdown(path, header: dict, results: list[dict], ranking: list[dict],
                   rejected_count: int) -> None:
    by_id = {r["mp_id"]: r for r in results}
    L = ["# Magneto-ionic host screen", "",
         "Ranking-grade output for choosing experiments. `dM_proxy` is an electron-counting "
         "estimate, not a computed magnetization. Ordering temperatures are looked up, never computed.", "",
         "## Run", ""]
    for k, v in header.items():
        L.append(f"- **{k}:** {v}")
    L += ["", f"Stage 0 rejected {rejected_count} Materials Project entries; "
              f"{len(results)} hosts were screened.", "",
          "## Ranking", "",
          "Judged at the lowest Li content recorded. `x clean` is the highest Li content per "
          "redox-active ion reached before any hard flag.", "",
          "| Rank | Host | MP id | Space group | Gate | x clean | ΔV % | Voltage V | Hull meV/atom | "
          "dM_proxy % | Tc K | Barrier eV | Reasons and flags |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in ranking:
        r = by_id[s["mp_id"]]
        st = (r.get("states") or [{}])[0]
        tc = (r.get("magnetism") or {}).get("ordering_temperature", {})
        hull = st.get("e_above_hull_eV_per_atom")
        notes = s["gate_reasons"] + s["soft_flags"] + ([] if s["tc_known"] else ["Tc_unknown"])
        L.append("| " + " | ".join([
            str(s["rank"]), r["formula"], r["mp_id"], r["spacegroup"], s["gate"], _fmt(s["x_max_clean"]),
            _fmt(st.get("delta_V_percent"), 1), _fmt(st.get("step_voltage_V")),
            _fmt(None if hull is None else 1000.0 * hull, 0),
            _fmt((st.get("dM_proxy") or {}).get("dM_proxy_percent"), 1),
            _fmt(tc.get("temperature_K"), 0),
            _fmt((r.get("kinetics") or {}).get("percolation_barrier_eV")),
            ", ".join(notes) or "none"]) + " |")
    L += ["", "## States per host", ""]
    for s in ranking:
        r = by_id[s["mp_id"]]
        L += [f"### {s['rank']}. {r['formula']} ({r['mp_id']}, {r['spacegroup']})", "",
              f"- Selected as: {r.get('selected_as')}; MP hull energy "
              f"{1000 * r['host_mp_e_above_hull_eV_per_atom']:.0f} meV/atom"
              + (" (hull filter waived)" if r.get("hull_filter_waived") else ""),
              f"- Alternative arrangements built: {', '.join(r.get('alternative_arrangements_built', [])) or 'none'}"]
        if r.get("error"):
            L += [f"- Error: {r['error']}", ""]
            continue
        ref = r.get("mp_insertion_electrode") or {}
        if ref.get("status") == "found":
            e = ref["entries"][0]
            L.append(f"- MP insertion electrode {e['battery_id']}: {_fmt(e['average_voltage_V'])} V, "
                     f"max volume change {_fmt(100 * e['max_delta_volume_fraction'], 1)} %")
        else:
            L.append(f"- MP insertion electrode: {ref.get('status', 'not_run')}")
        L += ["", "| x per redox ion | ΔV % | Largest axis strain % | Step voltage V | Hull meV/atom | "
                  "Max cation shift Å | dM_proxy % | Flags |", "|---|---|---|---|---|---|---|---|"]
        for st in r["states"]:
            hull = st.get("e_above_hull_eV_per_atom")
            L.append("| " + " | ".join([
                _fmt(st.get("x_per_redox_ion")), _fmt(st.get("delta_V_percent"), 1),
                _fmt(st.get("max_abs_axis_strain_percent"), 1), _fmt(st.get("step_voltage_V")),
                _fmt(None if hull is None else 1000.0 * hull, 0),
                _fmt(st.get("max_host_cation_displacement_A")),
                _fmt((st.get("dM_proxy") or {}).get("dM_proxy_percent"), 1),
                ", ".join(st.get("flags", [])) or "none"]) + " |")
        L.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")
