"""Stage 1 for one candidate host: insertion sweep, stability tests, magnetic proxy.

The same building blocks as the calibration (`sweeps.insertion_sweep`, the
single-calculator hull, the rock-salt and layered comparisons, `dM_proxy`),
applied to a structure taken from the Materials Project.
"""
from __future__ import annotations

import copy

import numpy as np
from pymatgen.core import Composition, Structure
from pymatgen.io.ase import AseAtomsAdaptor

from . import magnetism as mg
from .config import load_yaml, working_ion
from .relax import relax, relax_host
from .stability import insertion_voltage, strain_percent
from .sweeps import (apply_layered_arrangement, apply_rocksalt_generic, apply_spinel_generic,
                     insertion_sweep)

to_atoms = AseAtomsAdaptor.get_atoms
to_structure = AseAtomsAdaptor.get_structure

HARD_FLAGS = ("not_converged", "voltage_not_positive", "strain_fail", "framework_changed",
              "conversion_likely", "not_ordered_at_room_temperature")


def host_structure(doc: dict) -> Structure:
    return Structure(doc["lattice"], doc["species"], doc["frac_coords"])


def redox_ion_count(structure: Structure, redox_active: dict, th: dict) -> int:
    """Number of one-electron reductions available on the redox-active transition metals.

    From charge balance with O2- and the other cations in their MP-listed
    states: each redox-active ion counts once if its average oxidation state is
    at least one above the lowest reachable state, and fractionally otherwise
    (Fe3O4: 2 of 3 Fe per formula unit).
    """
    lowest = th["stage0"]["min_oxidation_state"]
    comp = structure.composition
    override = {el: states for el, states in redox_active.items()}
    guesses = comp.oxi_state_guesses(oxi_states_override=override)
    total = 0.0
    for el in redox_active:
        n = comp[el]
        avg = guesses[0][el] if guesses else max(redox_active[el])
        total += n * min(1.0, max(0.0, avg - lowest[el]))
    return max(1, int(round(total)))


def choose_supercell(structure: Structure, n_redox: int, th: dict) -> list[int]:
    """Smallest diagonal supercell with every edge >= the minimum that can hold the lowest x exactly.

    Falls back to the smallest cell meeting the edge rule when no cell under
    the atom limit can; the x values actually reached are
    then recorded instead of the nominal ones.
    """
    sc = th["screen"]
    steps = int(round(1.0 / min(sc["x_per_redox_tm"])))     # redox count must be a multiple of this
    abc = structure.lattice.abc
    options = []
    for i in range(1, 5):
        for j in range(1, 5):
            for k in range(1, 5):
                m = (i, j, k)
                if any(L * f < sc["min_cell_edge_A"] for L, f in zip(abc, m)):
                    continue
                n_atoms = len(structure) * i * j * k
                options.append((n_atoms, max(m) - min(m), m))
    options.sort()
    if not options:
        return [1, 1, 1]
    for n_atoms, _, m in options:
        if n_atoms <= sc["max_cell_atoms"] and (n_redox * int(np.prod(m))) % steps == 0:
            return list(m)
    return list(options[0][2])


def layered_spec(metal: str) -> dict:
    """Layered O3 LiMO2 starting cell for a single-metal MO2 host (starting values from LiCrO2)."""
    spec = copy.deepcopy(load_yaml("benchmarks/targets.yaml")["CrO2"]["layered_arrangement"])
    for w in spec["wyckoff"]:
        if w["species"] == "Cr":
            w["species"] = metal
    spec["supercell"] = [2, 2, 1]      # 4 formula units: x = 0.25, 0.5, 1.0 are representable
    return spec


def cross_check(collect: dict, states: list[dict], calc2, e_li2: float, th: dict) -> dict:
    """Re-relax the host and each recorded state with the second model (CHGNet).

    Raises `model_disagreement` on a state when delta-V differs by more than
    the limit in percentage points or the average voltage by more than the limit in volts.
    """
    lim = th["screen"]["model_agreement"]
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    host_atoms, host_rec = relax(collect["host"], calc2, fmax, steps)
    out = {"host_converged": host_rec["converged"], "states": []}
    for st in states:
        n = st.get("n_li")
        if n not in collect or not st.get("converged"):
            continue
        atoms, rec = relax(collect[n], calc2, fmax, steps)
        row = {"n_li": n, "converged": bool(rec["converged"] and host_rec["converged"])}
        if row["converged"]:
            row["delta_V_percent"] = strain_percent(host_rec, rec)["delta_V_percent"]
            row["average_voltage_V"] = round(
                insertion_voltage(host_rec["energy_eV"], rec["energy_eV"], e_li2, n), 4)
            ddv = abs(row["delta_V_percent"] - st["delta_V_percent"])
            dvolt = abs(row["average_voltage_V"] - st["average_voltage_V"])
            row["delta_V_difference_points"] = round(ddv, 2)
            row["voltage_difference_V"] = round(dvolt, 3)
            if ddv > lim["dv_points"] or dvolt > lim["voltage_V"]:
                st["flags"] = st["flags"] + ["model_disagreement"]
            if "site_magmom_magnitudes_muB" in rec and "site_magmom_magnitudes_muB" in host_rec:
                row["reduced_site_assignment"] = mg.assign_reduced_sites(
                    host_rec["site_magmom_magnitudes_muB"], rec["site_magmom_magnitudes_muB"],
                    atoms.get_chemical_symbols(), n)
        else:
            st["flags"] = st["flags"] + ["cross_check_not_converged"]
        out["states"].append(row)
    return out


def magnetic_block(doc: dict, states: list[dict], redox_per_fu: float, th: dict) -> dict:
    """Ordering temperature and `dM_proxy` for each state; never computed, never guessed."""
    rt = th["magnetism"]["room_temperature_K"]
    tc = mg.ordering_temperature(doc["formula"], rt, doc["spacegroup"])
    model = mg.magnetic_model_for(doc["formula"])
    out = {"ordering_temperature": tc,
           "ordering_source": "curated" if tc["temperature_K"] is not None else "mp_default",
           "mp_ordering": doc.get("mp_ordering"),
           "mp_total_magnetization_muB_per_cell": doc.get("mp_total_magnetization_muB"),
           "magnetic_model": "curated" if model else None}
    for st in states:
        if not st.get("converged"):
            continue
        extra = list(tc["flags"])
        if tc["temperature_K"] is not None and not tc["ordered_at_room_temperature"]:
            extra.append("not_ordered_at_room_temperature")
        if model is None:
            st["dM_proxy"] = None
            extra.append("magnetic_model_missing")
        else:
            x_fu = st["x_per_redox_ion"] * redox_per_fu
            st["dM_proxy"] = mg.dm_proxy(model, x_fu, st["flags"])
            extra += st["dM_proxy"]["flags"]
            if model["reduction"].get("assumed"):
                extra.append("coupling_assumed")
        st["flags"] = st["flags"] + [f for f in extra if f not in st["flags"]]
    return out


def screen_host(doc: dict, calc, e_li: float, th: dict, pd=None, calc2=None,
                e_li2: float | None = None, log=lambda msg: None) -> dict:
    """Stage 1 for one Stage 0 record. Returns a JSON-ready result; failures are recorded, not raised."""
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    ion = working_ion(th)["symbol"]
    out = {k: doc[k] for k in ("mp_id", "formula", "spacegroup", "nsites", "e_above_hull_eV_per_atom",
                               "theoretical", "selected_as", "hull_filter_waived")}
    out["host_mp_e_above_hull_eV_per_atom"] = out.pop("e_above_hull_eV_per_atom")
    mp_struct = host_structure(doc)
    unit_atoms, unit_rec = relax_host(to_atoms(mp_struct), calc, fmax, steps)
    out["host_cell"] = {k: unit_rec[k] for k in ("abc_A", "angles_deg", "volume_A3", "converged",
                                                 "symmetry_breaking_gain_meV_per_atom")}
    out["host_volume_change_vs_mp_percent"] = round(100.0 * (unit_rec["volume_A3"] / mp_struct.volume - 1.0), 2)
    if not unit_rec["converged"]:
        return {**out, "error": "host relaxation not converged", "states": [], "flags": ["not_converged"]}

    redox = doc["stage0"]["redox_active"]
    n_redox_unit = redox_ion_count(mp_struct, redox, th)
    m = choose_supercell(to_structure(unit_atoms), n_redox_unit, th)
    n_redox = n_redox_unit * int(np.prod(m))
    n_fu_unit = mp_struct.composition.get_reduced_composition_and_factor()[1]
    redox_per_fu = n_redox_unit / n_fu_unit
    record_at = {}
    for x in th["screen"]["x_per_redox_tm"]:
        n = max(1, int(round(x * n_redox)))
        record_at[n] = round(n / n_redox, 4)
    out.update({"redox_active": redox, "redox_ions_per_formula_unit": round(redox_per_fu, 3),
                "supercell": m, "n_redox_ions_in_cell": n_redox})
    log(f"supercell {m}, {len(unit_atoms) * int(np.prod(m))} atoms, {ion} counts {sorted(record_at)}")

    collect: dict = {}
    sweep = insertion_sweep(unit_atoms, m, 1, record_at, calc, e_li, th, pd,
                            n_units=n_redox, collect=collect)
    for st in sweep["states"]:
        if "x_per_formula_unit" in st:
            st["x_per_redox_ion"] = st.pop("x_per_formula_unit")
        st.setdefault("flags", [])
        if not st.get("converged"):
            st["flags"] = st["flags"] + ["not_converged"]

    # explicit alternative arrangements (framework_change_favoured)
    alternatives = []
    sup = to_structure(collect["host"])
    counts = sup.composition.get_el_amt_dict()
    cations = {el: n for el, n in counts.items() if el != "O"}
    if sum(cations.values()) <= counts["O"]:
        log("rock-salt comparison")
        apply_rocksalt_generic(sweep, sup, n_redox, calc, th)
        alternatives.append("rocksalt")
    if len(cations) == 1 and abs(counts["O"] - 2 * sum(cations.values())) < 1e-6:
        log("layered comparison")
        metal = next(iter(cations))
        n_fu = int(round(cations[metal]))
        apply_layered_arrangement(sweep, layered_spec(metal), n_fu, calc, th)
        alternatives.append("layered")
    log("spinel comparison (if spinel-like)")
    if apply_spinel_generic(sweep, collect["host"], n_redox, calc, th):
        alternatives.append("spinel tetrahedral-to-octahedral")
    out["spinel_checked"] = True
    out["alternative_arrangements_built"] = alternatives
    if not alternatives:
        out["note"] = "no alternative arrangement applies; framework_change_favoured cannot be raised"

    if calc2 is not None:
        log("cross-check with second model")
        out["cross_check"] = cross_check(collect, sweep["states"], calc2, e_li2, th)
    out["magnetism"] = magnetic_block(doc, sweep["states"], redox_per_fu, th)
    out["host_e_above_hull_same_calculator_eV_per_atom"] = sweep.get("host_e_above_hull_eV_per_atom")
    out["method"] = sweep["method"]
    out["states"] = sweep["states"]
    out["relaxed_host_unit_cell"] = to_structure(unit_atoms).as_dict()
    return out


SPINEL = "spinel tetrahedral-to-octahedral"


def add_spinel_test(result: dict, calc, th: dict, log=lambda msg: None) -> bool:
    """Apply the spinel comparison to a cached result that predates it. Returns True if it changed.

    The magnetic block is recomputed afterwards, because a new framework flag
    changes which `dM_proxy` rule applies.
    """
    if (result.get("error") or "relaxed_host_unit_cell" not in result
            or "spinel_checked" in result):
        return False
    result["spinel_checked"] = True
    sup = Structure.from_dict(result["relaxed_host_unit_cell"])
    sup.make_supercell(result["supercell"])
    sweep = {"states": result["states"]}
    log("spinel comparison")
    if apply_spinel_generic(sweep, to_atoms(sup), result["n_redox_ions_in_cell"], calc, th):
        result["alternative_arrangements_built"] = result.get("alternative_arrangements_built", []) + [SPINEL]
        doc = {"formula": result["formula"], "spacegroup": result["spacegroup"],
               "mp_ordering": result["magnetism"].get("mp_ordering"),
               "mp_total_magnetization_muB": result["magnetism"].get("mp_total_magnetization_muB_per_cell")}
        result["magnetism"] = magnetic_block(doc, result["states"],
                                             result["redox_ions_per_formula_unit"], th)
    return True
