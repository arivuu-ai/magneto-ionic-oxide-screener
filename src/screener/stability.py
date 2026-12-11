"""Strain, insertion voltage and host-framework displacement."""
from __future__ import annotations

import numpy as np
from ase import Atoms


def strain_percent(host: dict, lith: dict) -> dict:
    """Volume and per-axis strain of a lithiated cell relative to its host cell."""
    axes = [100.0 * (l - h) / h for h, l in zip(host["abc_A"], lith["abc_A"])]
    return {
        "delta_V_percent": round(
            100.0 * (lith["volume_A3"] - host["volume_A3"]) / host["volume_A3"], 3),
        "axis_strain_percent": [round(a, 3) for a in axes],
        "max_abs_axis_strain_percent": round(max(abs(a) for a in axes), 3),
    }


def insertion_voltage(e_host: float, e_lith: float, e_li_per_atom: float, n_li: int) -> float:
    """Average voltage vs Li/Li+ (V); positive means insertion is favourable."""
    return -(e_lith - e_host - n_li * e_li_per_atom) / n_li


def host_displacement(host: Atoms, lith: Atoms) -> dict:
    """Largest displacement of host atoms after lithiation (A).

    Host atoms must be the first len(host) atoms of `lith`, in the same
    order. Displacements are taken in fractional space (minimum image),
    mapped through the lithiated cell, with rigid drift removed.
    """
    n = len(host)
    df = lith.get_scaled_positions(wrap=False)[:n] - host.get_scaled_positions(wrap=False)
    df -= np.round(df)
    dr = df @ lith.cell.array
    dr -= dr.mean(axis=0)
    norms = np.linalg.norm(dr, axis=1)
    cation = np.array([s != "O" for s in host.get_chemical_symbols()])
    return {
        "max_host_cation_displacement_A": round(float(norms[cation].max()), 4),
        "max_host_anion_displacement_A": round(float(norms[~cation].max()), 4),
    }


def mp2020_corrected_energy(structure, energy: float) -> float:
    """Total energy with the Materials Project 2020 corrections applied.

    Both models reproduce raw PBE energies for metals and raw PBE+U energies
    for oxides of Co, Cr, Fe, Mn, Mo, Ni, V, W. The two are not on one scale,
    and raw O2 is overbound; uncorrected, NiO comes out unstable against
    Ni + O2. The corrections are fixed per-atom constants that depend only on
    composition and oxide type, so the energies still come from one calculator.
    """
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
    from pymatgen.entries.computed_entries import ComputedStructureEntry

    compat = MaterialsProject2020Compatibility(check_potcar=False)
    symbols = {el.symbol for el in structure.composition}
    hubbards = {}
    for anion in ("O", "F"):
        if anion in symbols:
            hubbards.update({m: u for m, u in compat.u_settings[anion].items() if m in symbols})
    entry = ComputedStructureEntry(structure, energy, parameters={
        "run_type": "GGA+U" if hubbards else "GGA",
        "is_hubbard": bool(hubbards),
        "hubbards": {sym: hubbards.get(sym, 0.0) for sym in symbols},
    })
    out = compat.process_entry(entry, clean=True)
    if out is None:
        raise ValueError(f"MP2020 correction rejected {structure.composition.reduced_formula}")
    return float(out.energy)


def build_phase_diagram(elements: list[str], calc, th: dict):
    """Convex hull for `elements` from MP's stable phases re-relaxed with `calc`.

    Every energy comes from the one calculator; MP supplies structures only.
    Oxygen is an isolated O2 molecule. Returns (PhaseDiagram or None, info).
    """
    from ase.build import molecule
    from ase.optimize import BFGS
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition, Structure
    from pymatgen.io.ase import AseAtomsAdaptor

    from .fetch import stable_phases
    from .relax import relax

    data = stable_phases(elements)
    if data is None:
        return None, {"status": "not_run", "reason": "MP_API_KEY not set and no cached phases"}
    entries, used, failed = [], [], []
    for ph in data["phases"]:
        s = Structure(ph["lattice"], ph["species"], ph["frac_coords"])
        atoms, rec = relax(AseAtomsAdaptor.get_atoms(s), calc,
                           th["relax"]["fmax"], th["relax"]["max_steps"])
        if not rec["converged"]:
            failed.append({"mp_id": ph["mp_id"], "formula": ph["formula"]})
            continue
        relaxed = AseAtomsAdaptor.get_structure(atoms)
        entries.append(PDEntry(s.composition, mp2020_corrected_energy(relaxed, rec["energy_eV"]), name=f"{ph['formula']} ({ph['mp_id']})"))
        used.append(f"{ph['formula']} ({ph['mp_id']})")
    if "O" in elements:
        o2 = molecule("O2")
        o2.set_cell([12.0, 12.0, 12.0])
        o2.center()
        o2.pbc = True
        o2.calc = calc
        BFGS(o2, logfile=None).run(fmax=th["relax"]["fmax"], steps=200)
        entries.append(PDEntry(Composition("O2"), float(o2.get_potential_energy()),
                               name="O2 (isolated molecule)"))
        o2.calc = None
    missing = [el for el in elements if not any(
        len(e.composition) == 1 and el in e.composition for e in entries)]
    info = {"status": "built", "db_version": data.get("db_version"), "phases_used": used,
            "phases_not_converged": failed, "phases_skipped_too_large": data["skipped"],
            "energy_corrections": "MP2020 (oxide/peroxide/superoxide anion and GGA/GGA+U "
                                  "mixing), applied to every entry",
            "oxygen_reference": "isolated O2 molecule from the same calculator"}
    if missing:
        return None, {**info, "status": "failed",
                      "reason": f"no elemental reference for {missing}"}
    return PhaseDiagram(entries), info


def hull_distance(pd, formula: str, energy: float, structure=None) -> dict:
    """Energy above the hull (eV/atom) and decomposition products for one structure.

    Pass `structure` (pymatgen Structure) for a hull built by `build_phase_diagram`,
    so the same MP2020 corrections are applied to this energy.
    """
    from pymatgen.analysis.phase_diagram import PDEntry
    from pymatgen.core import Composition

    if structure is not None:
        energy = mp2020_corrected_energy(structure, energy)
    decomp, e = pd.get_decomp_and_e_above_hull(PDEntry(Composition(formula), energy),
                                               allow_negative=True)
    return {
        "e_above_hull_eV_per_atom": round(float(e), 4),
        "decomposes_to": sorted(entry.name for entry in decomp),
    }


def flags_for(state: dict, th: dict) -> list[str]:
    """Screening flags for one lithiated state, from the thresholds file."""
    flags = []
    if state.get("max_host_cation_displacement_A", 0.0) > th["topotactic"]["max_host_cation_displacement"]:
        flags.append("framework_changed")
    e = state.get("e_above_hull_eV_per_atom")
    if e is not None and e > th["conversion"]["max_e_above_hull"]:
        flags.append("conversion_likely")
    dv = abs(state.get("delta_V_percent", 0.0))
    if dv > th["strain"]["dv_fail"]:
        flags.append("strain_fail")
    elif dv > th["strain"]["dv_pass"]:
        flags.append("strain_caution")
    v = state.get("step_voltage_V", state.get("average_voltage_V"))
    if v is not None and v <= th["voltage"]["min_V"]:
        flags.append("voltage_not_positive")
    return flags
