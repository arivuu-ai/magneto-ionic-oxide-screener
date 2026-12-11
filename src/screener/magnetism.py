"""Ordering-temperature lookup and the electron-counting proxy for the change in moment.

Nothing here is computed from first principles. The ordering temperature is
looked up in a curated, cited table. The change in net moment (`dM_proxy`) is
spin-only electron counting on the host's known collinear ordering, with two
rules taken from the thesis: a coupling rule for the reduced ion and a
framework rule for transformed material.
"""
from __future__ import annotations

import csv

import numpy as np

from .config import ROOT, load_yaml

TC_TABLE = "data/curated/ordering_temperatures.csv"
MODELS = "data/curated/host_magnetic_models.yaml"
FRAMEWORK_FLAGS = ("framework_changed", "framework_change_favoured")


def spin_only_moment(d: int) -> int:
    """High-spin, spin-only moment (muB) of a d^n ion."""
    if not 0 <= d <= 10:
        raise ValueError(f"d count {d} out of range")
    return d if d <= 5 else 10 - d


def ordering_temperature(formula: str, room_temperature_K: float = 300.0,
                         spacegroup: str | None = None) -> dict:
    """Curated ordering temperature; `Tc_unknown` when the table has no row. Never guessed.

    When `spacegroup` is given, a row must match it too: polymorphs of one
    formula order at different temperatures.
    """
    with open(ROOT / TC_TABLE, newline="") as fh:
        for row in csv.DictReader(fh):
            if same_formula(row["formula"], formula) and (
                    spacegroup is None or not row["spacegroup"] or row["spacegroup"] == spacegroup):
                t = float(row["temperature_K"])
                return {"ordering": row["ordering"], "temperature_K": t, "kind": row["kind"],
                        "citation": row["citation"], "citation_verified": row["verified"] == "yes",
                        "ordered_at_room_temperature": t > room_temperature_K, "flags": []}
    return {"ordering": None, "temperature_K": None, "flags": ["Tc_unknown"]}


def host_moment(model: dict) -> float:
    """Net spin-only moment of the host, muB per formula unit."""
    return float(sum(s["sign"] * spin_only_moment(s["d"]) * s["per_fu"]
                     for s in model["sublattices"]))


def dm_per_li(model: dict) -> float:
    """Change in net moment per inserted Li (muB), from the coupling rule.

    One Li reduces one ion of the named sublattice from d^n to d^(n+1). The
    reduced ion points along its sublattice ("parallel") or against it
    ("antiparallel"); the direction is set by its exchange with the
    neighbours and must come from a cited source, not from the host ordering.
    """
    red = model["reduction"]
    sub = next(s for s in model["sublattices"] if s["name"] == red["sublattice"])
    if red["coupling"] not in ("parallel", "antiparallel"):
        raise ValueError("reduction.coupling must be 'parallel' or 'antiparallel'")
    new_sign = sub["sign"] * (1 if red["coupling"] == "parallel" else -1)
    return float(new_sign * spin_only_moment(sub["d"] + 1) - sub["sign"] * spin_only_moment(sub["d"]))


def dm_proxy(model: dict, x: float, flags: list[str]) -> dict:
    """`dM_proxy` at x Li per formula unit.

    `counting` assumes the host framework and ordering are kept. The framework
    rule then applies: with `framework_changed` the room-temperature moment of
    the transformed phase replaces it; with `framework_change_favoured` both
    values are reported as a range, since the change may be kinetically blocked.
    """
    m0 = host_moment(model)
    red = model["reduction"]
    sub = next(s for s in model["sublattices"] if s["name"] == red["sublattice"])
    out_flags = []
    if x > sub["per_fu"] + 1e-9:
        out_flags.append("beyond_counting_model")   # more Li than reducible ions on that sublattice
    per_li = dm_per_li(model)
    m = m0 + per_li * x

    if abs(m0) < 1e-9:
        # compensated host: a percentage of zero is undefined; the "switch-on" class
        out_flags.append("compensated_host")

    def pct(v):
        if v is None or abs(m0) < 1e-9:
            return None
        return round(100.0 * (v - abs(m0)) / abs(m0), 1)

    counting = {
        "moment_muB_per_fu": round(m, 3),
        "dM_muB_per_Li": per_li,
        # A magnetometer at saturation reads |M|; the sign flips if M crosses zero.
        "dM_percent_of_host_magnitude": pct(abs(m)),
        "net_moment_reverses": bool(m * m0 < 0),
    }
    t_moment = (model.get("transformed_phase") or {}).get("room_temperature_moment")
    transformed = None if t_moment is None else {
        "moment_muB_per_fu": float(t_moment), "dM_percent_of_host_magnitude": pct(abs(t_moment))}
    which = next((f for f in FRAMEWORK_FLAGS if f in flags), None)
    if which == "framework_changed":
        value, rule = (transformed or {}).get("dM_percent_of_host_magnitude"), "framework rule"
        if transformed is None:
            out_flags.append("transformed_moment_unknown")
    elif which == "framework_change_favoured":
        lo = (transformed or {}).get("dM_percent_of_host_magnitude")
        value = [counting["dM_percent_of_host_magnitude"], lo]
        rule = "range: counting (framework kept) to framework rule (transformed)"
        if transformed is None:
            out_flags.append("transformed_moment_unknown")
    else:
        value, rule = counting["dM_percent_of_host_magnitude"], "counting with coupling rule"
    return {
        "label": "dM_proxy",
        "x_per_formula_unit": x,
        "host_moment_muB_per_fu": m0,
        "counting": counting,
        "transformed": transformed,
        "dM_proxy_percent": value,
        "rule_applied": rule,
        "coupling_source": red["source"],
        "flags": out_flags,
    }


def assign_reduced_sites(host_mags, lith_mags, symbols: list[str], n_li: int,
                         min_change: float = 0.3) -> dict:
    """Sites whose CHGNet moment magnitude changed most on lithiation.

    Magnitudes are unsigned and indicate valence only. `resolved` is False when
    the n_li largest changes are not clearly separated from the rest, as for
    itinerant systems (CrO2) where the added electrons are smeared over all sites.
    """
    mh = np.asarray(host_mags, dtype=float)
    ml = np.asarray(lith_mags, dtype=float)[: len(mh)]
    tm = np.array([s not in ("O", "Li", "Na") for s in symbols[: len(mh)]])
    change = np.where(tm, np.abs(ml - mh), 0.0)
    order = np.argsort(-change)
    top, rest = change[order[:n_li]], change[order[n_li:]]
    next_largest = float(rest.max()) if len(rest) else 0.0
    resolved = bool(len(top) == n_li and top.min() >= min_change and top.min() >= 2.0 * next_largest)
    return {
        "sites": [int(i) for i in order[:n_li]],
        "species": [symbols[int(i)] for i in order[:n_li]],
        "changes_muB": [round(float(c), 3) for c in top],
        "next_largest_change_muB": round(next_largest, 3),
        "resolved": resolved,
    }


def same_formula(a: str, b: str) -> bool:
    """True when two formula strings are the same composition (CoFe2O4 == Fe2CoO4 == Co(FeO2)2)."""
    from pymatgen.core import Composition

    return Composition(a).reduced_composition == Composition(b).reduced_composition


def magnetic_models() -> dict:
    return load_yaml(MODELS)


def magnetic_model_for(formula: str) -> dict | None:
    """Curated magnetic model for a composition, whatever way its formula is written."""
    return next((m for name, m in magnetic_models().items() if same_formula(name, formula)), None)
