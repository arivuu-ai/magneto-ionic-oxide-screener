"""Materials Project queries, cached on disk under data/cache/."""
from __future__ import annotations

import json
import os
from itertools import combinations

from .config import ROOT

CACHE = ROOT / "data" / "cache"


def stable_phases(elements: list[str], max_sites: int = 80) -> dict | None:
    """MP phases on the convex hull for every sub-system of `elements`.

    Returns {"db_version", "phases": [{mp_id, formula, lattice, species,
    frac_coords}], "skipped": [...]}; None without MP_API_KEY and no cache.
    Single-element oxygen is left out: the O2 reference is computed as an
    isolated molecule by the caller. Phases above `max_sites` are skipped and
    listed, since leaving one out can make other compositions look more stable.
    """
    path = CACHE / f"stable_phases_{'-'.join(sorted(elements))}.json"
    if path.exists() and path.stat().st_size:
        return json.loads(path.read_text())
    key = os.environ.get("MP_API_KEY")
    if not key:
        return None
    from mp_api.client import MPRester

    out = {"phases": [], "skipped": []}
    with MPRester(key) as mpr:
        out["db_version"] = mpr.get_database_version()
        for r in range(1, len(elements) + 1):
            for combo in combinations(sorted(elements), r):
                if combo == ("O",):
                    continue
                docs = mpr.materials.summary.search(
                    chemsys="-".join(combo), is_stable=True,
                    fields=["material_id", "formula_pretty", "nsites", "structure"])
                for d in docs:
                    if d.nsites > max_sites:
                        out["skipped"].append({"mp_id": str(d.material_id),
                                               "formula": d.formula_pretty,
                                               "nsites": d.nsites})
                        continue
                    s = d.structure
                    out["phases"].append({
                        "mp_id": str(d.material_id),
                        "formula": d.formula_pretty,
                        "lattice": s.lattice.matrix.tolist(),
                        "species": [sp.symbol for sp in s.species],
                        "frac_coords": s.frac_coords.tolist(),
                    })
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


# ------------------------------------------------------------- Stage 0 ----

SUMMARY_FIELDS = ["material_id", "formula_pretty", "nsites", "energy_above_hull", "symmetry",
                  "ordering", "total_magnetization", "theoretical", "elements",
                  "possible_species", "structure"]


def _doc_to_dict(d) -> dict:
    s = d.structure
    return {
        "mp_id": str(d.material_id),
        "formula": d.formula_pretty,
        "nsites": int(d.nsites),
        "e_above_hull_eV_per_atom": float(d.energy_above_hull),
        "spacegroup": d.symmetry.symbol,
        "spacegroup_number": int(d.symmetry.number),
        "mp_ordering": str(getattr(d.ordering, "value", d.ordering)) if d.ordering is not None else None,
        "mp_total_magnetization_muB": d.total_magnetization,
        "theoretical": bool(d.theoretical),
        "elements": sorted(str(e) for e in d.elements),
        "possible_species": sorted(d.possible_species or []),
        "lattice": s.lattice.matrix.tolist(),
        "species": [sp.symbol for sp in s.species],
        "frac_coords": s.frac_coords.tolist(),
    }


def _oxidation_states(possible_species: list[str]) -> dict[str, list[int]]:
    """{'Fe': [2, 3], 'O': [-2]} from MP species strings such as 'Fe3+', 'O2-', 'Cu+'."""
    import re

    out: dict[str, list[int]] = {}
    for sp in possible_species:
        m = re.fullmatch(r"([A-Z][a-z]?)(\d*)([+-])", sp)
        if not m:
            continue
        val = int(m.group(2) or 1) * (1 if m.group(3) == "+" else -1)
        out.setdefault(m.group(1), []).append(val)
    return {k: sorted(v) for k, v in out.items()}


def stage0_check(doc: dict, th: dict, working: str = "Li") -> dict:
    """Stage 0 host filter on one MP summary record. Pure function: no network.

    Returns {"pass", "reasons", "redox_active"}; `redox_active` maps each
    required transition metal that sits above its lowest reachable oxidation
    state to that state list.
    """
    s0 = th["stage0"]
    els = set(doc["elements"])
    reasons = []
    if "O" not in els:
        reasons.append("no oxygen")
    if not els & set(s0["required_any"]):
        reasons.append("no required transition metal")
    if working in els:
        reasons.append(f"contains {working} (extraction track, not built)")
    bad = els & set(s0["excluded_elements"])
    if bad:
        reasons.append(f"excluded element {sorted(bad)}")
    if len(els) > s0["max_elements"]:
        reasons.append("too many elements")
    if doc["nsites"] > s0["max_sites"]:
        reasons.append("too many sites")
    if doc["e_above_hull_eV_per_atom"] > s0["max_e_above_hull"]:
        reasons.append("host above hull limit")
    oxi = _oxidation_states(doc["possible_species"])
    redox = {el: oxi[el] for el in sorted(els & set(s0["required_any"]))
             if el in oxi and max(oxi[el]) > s0["min_oxidation_state"][el]}
    if not redox:
        reasons.append("no redox-active cation with a lower oxidation state available"
                       if oxi else "no oxidation states assigned by MP")
    return {"pass": not reasons, "reasons": reasons, "redox_active": redox}


def candidate_docs(elements: list[str], th: dict, working: str = "Li") -> dict | None:
    """MP summary records for oxides of `elements` plus the always-included hosts, cached.

    Returns {"db_version", "docs": [...]}; None without MP_API_KEY and no cache.
    The cache key holds the query; the stored `db_version` is checked by the caller.
    """
    s0, sc = th["stage0"], th["screen"]
    import hashlib

    named = hashlib.sha256(json.dumps([sc["always_include"], sc["always_include_chemsys"]]).encode()).hexdigest()[:8]
    tag = ("-".join(sorted(elements)) + f"_n{s0['max_elements']}_s{s0['max_sites']}"
           f"_h{s0['max_e_above_hull']}_{named}")
    path = CACHE / f"stage0_{tag}.json"
    if path.exists() and path.stat().st_size:
        return json.loads(path.read_text())
    key = os.environ.get("MP_API_KEY")
    if not key:
        return None
    from mp_api.client import MPRester

    docs: dict[str, dict] = {}
    with MPRester(key) as mpr:
        version = mpr.get_database_version()
        for el in elements:
            for d in mpr.materials.summary.search(
                    elements=[el, "O"], exclude_elements=[working, "H"],
                    num_elements=(2, s0["max_elements"]), num_sites=(1, s0["max_sites"]),
                    energy_above_hull=(0, s0["max_e_above_hull"]), fields=SUMMARY_FIELDS):
                docs[str(d.material_id)] = {**_doc_to_dict(d), "source": "stage0 query"}
        # named hosts are exempt from the hull filter; their value is reported
        for formula in sc["always_include"]:
            found = mpr.materials.summary.search(formula=formula, num_sites=(1, s0["max_sites"]),
                                                 fields=SUMMARY_FIELDS)
            for d in found:
                docs.setdefault(str(d.material_id), _doc_to_dict(d))
                docs[str(d.material_id)]["named"] = formula
        for chemsys in sc["always_include_chemsys"]:
            for d in mpr.materials.summary.search(chemsys=chemsys, num_sites=(1, s0["max_sites"]),
                                                  fields=SUMMARY_FIELDS):
                docs.setdefault(str(d.material_id), _doc_to_dict(d))
                docs[str(d.material_id)]["named_chemsys"] = chemsys
    out = {"db_version": version, "query_elements": sorted(elements), "docs": list(docs.values())}
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def select_candidates(docs: list[dict], th: dict, max_candidates: int, has_tc=lambda d: False,
                      working: str = "Li") -> tuple[list[dict], list[dict]]:
    """Pick the hosts to screen. Returns (selected, rejected-with-reasons). No network.

    Named hosts come first (lowest-hull entry per formula, hull filter waived),
    then the lowest-hull redox-active entry of each named chemical system (hull
    filter waived as well), then the rest in a
    fixed order: curated ordering temperature known, experimentally observed,
    lower hull energy, fewer sites, mp-id. One entry per formula + space group.
    """
    sc = th["screen"]
    limit = th["stage0"]["max_e_above_hull"]
    checked = []
    for d in docs:
        c = stage0_check(d, th, working)
        checked.append({**d, "stage0": c})

    def hull_only(d):
        return d["stage0"]["reasons"] == ["host above hull limit"]

    selected, seen = [], set()

    def take(d, why):
        key = (d["formula"], d["spacegroup"])
        if key in seen or len(selected) >= max_candidates:
            return
        seen.add(key)
        selected.append({**d, "selected_as": why,
                         "hull_filter_waived": d["e_above_hull_eV_per_atom"] > limit})

    for formula in sc["always_include"]:
        pool = [d for d in checked if d.get("named") == formula
                and (d["stage0"]["pass"] or hull_only(d))]
        if pool:
            take(min(pool, key=lambda d: (d["e_above_hull_eV_per_atom"], d["nsites"], d["mp_id"])),
                 "named host")
    for chemsys in sc["always_include_chemsys"]:
        pool = [d for d in checked if d.get("named_chemsys") == chemsys
                and (d["stage0"]["pass"] or hull_only(d))
                and len(d["elements"]) == len(chemsys.split("-"))]
        if pool:
            take(min(pool, key=lambda d: (d["e_above_hull_eV_per_atom"], d["nsites"], d["mp_id"])),
                 f"named system {chemsys}")
    rest = sorted((d for d in checked if d["stage0"]["pass"]),
                  key=lambda d: (not has_tc(d), d["theoretical"], round(d["e_above_hull_eV_per_atom"], 3),
                                 d["nsites"], d["mp_id"]))
    for d in rest:
        take(d, "stage0 order")
    rejected = [{"mp_id": d["mp_id"], "formula": d["formula"], "reasons": d["stage0"]["reasons"]}
                for d in checked if not d["stage0"]["pass"]]
    return selected, rejected


def insertion_electrode_reference(mp_id: str, elements: list[str], working: str = "Li") -> dict:
    """MP insertion-electrode entry whose material list holds `mp_id`, as an independent check."""
    path = CACHE / f"electrode_{working}_{mp_id}.json"
    if path.exists() and path.stat().st_size:
        return json.loads(path.read_text())
    key = os.environ.get("MP_API_KEY")
    if not key:
        return {"status": "not_run", "reason": "MP_API_KEY not set"}
    from mp_api.client import MPRester

    try:
        with MPRester(key) as mpr:
            found = mpr.materials.insertion_electrodes.search(
                working_ion=working, elements=sorted(set(elements) | {working}),
                num_elements=(len(elements) + 1, len(elements) + 1))
        hits = [e for e in found if mp_id in {str(m) for m in (e.material_ids or [])}]
        out = {"status": "found" if hits else "no_entry", "entries": [
            {"battery_id": str(getattr(e, "battery_id", "")), "average_voltage_V": e.average_voltage,
             "max_delta_volume_fraction": e.max_delta_volume, "formula_charge": e.formula_charge,
             "formula_discharge": e.formula_discharge} for e in hits]}
    except Exception as exc:   # the cross-reference is optional; a failure must not stop the screen
        return {"status": "error", "reason": f"{type(exc).__name__}: {str(exc)[:120]}"}
    path.write_text(json.dumps(out))
    return out
