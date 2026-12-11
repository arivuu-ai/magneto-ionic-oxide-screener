"""Composition sweeps for the calibration hosts.

CrO2: greedy Li insertion into a rutile supercell (one Li at a time, each at
the lowest-energy interstitial of the current relaxed structure).

Fe3O4: explicit comparison, at fixed Li content, of the spinel framework
(tetrahedral 8a Fe in place) against arrangements with 8a Fe moved onto empty
octahedral 16c sites (the rock-salt-like product). A local relaxation cannot
cross that barrier by itself, so both end states are built and compared.
"""
from __future__ import annotations

from itertools import combinations, permutations

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor

from .config import load_yaml, working_ion
from .lithiate import insert_li, interstitial_sites
from .relax import relax, relax_host
from .stability import (flags_for, host_displacement, hull_distance, insertion_voltage,
                        strain_percent)

to_atoms = AseAtomsAdaptor.get_atoms
to_structure = AseAtomsAdaptor.get_structure


def _single_point(struct: Structure, calc) -> float:
    atoms = to_atoms(struct)
    atoms.calc = calc
    return float(atoms.get_potential_energy())


def _tm_magnitudes(rec: dict, symbols: list[str]) -> list[float] | None:
    """Sorted unsigned CHGNet moment magnitudes of the non-O, non-Li sites."""
    m = rec.get("site_magmom_magnitudes_muB")
    if m is None:
        return None
    return sorted(round(v, 2) for v, s in zip(m, symbols) if s not in ("O", "Li", "Na"))


def _state(host_rec, host_atoms, rec, atoms, n_li, n_fu, e_li, pd=None) -> dict:
    out = {
        "x_per_formula_unit": round(n_li / n_fu, 4),
        "n_li": n_li,
        "converged": rec["converged"],
        "energy_eV": round(rec["energy_eV"], 5),
        **strain_percent(host_rec, rec),
        **host_displacement(host_atoms, atoms),
    }
    if n_li:
        out["average_voltage_V"] = round(
            insertion_voltage(host_rec["energy_eV"], rec["energy_eV"], e_li, n_li), 4)
    if pd is not None:
        out.update(hull_distance(pd, atoms.get_chemical_formula(), rec["energy_eV"],
                                 to_structure(atoms)))
    mags = _tm_magnitudes(rec, atoms.get_chemical_symbols())
    if mags is not None:
        out["chgnet_tm_magnitudes_muB_unsigned"] = mags
    return out


def extraction_sweep(lith_struct: Structure, supercell, states: dict, targets: list,
                     calc, e_li: float, th: dict, top_k: int = 2) -> dict:
    """Greedy Li extraction from a lithiated host, compared with experimental targets.

    Each step ranks the remaining Li by the single-point energy of the cell
    without it, relaxes the best `top_k` (symmetric and rattled starts) and
    keeps the lowest. `states` maps number of Li removed -> label.
    """
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    tol = th["reference_hosts"]
    ion = working_ion(th)["symbol"]
    sup = lith_struct.copy()
    sup.make_supercell(supercell)
    host_atoms, host_rec = relax_host(to_atoms(sup), calc, fmax, steps)
    current, results = to_structure(host_atoms), {}
    n_total = sum(1 for sp in current.species if sp.symbol == ion)
    for n in range(1, max(states) + 1):
        li_idx = [i for i, sp in enumerate(current.species) if sp.symbol == ion]
        trials = []
        for i in li_idx:
            t = current.copy()
            t.remove_sites([i])
            trials.append((_single_point(t, calc), t))
        trials.sort(key=lambda p: p[0])
        best = None
        for _, t in trials[:top_k]:
            atoms, rec = relax_host(to_atoms(t), calc, fmax, steps)
            if rec["converged"] and (best is None or rec["energy_eV"] < best[1]["energy_eV"]):
                best = (atoms, rec)
        if best is None:
            results[states.get(n, f"{n} Li removed")] = {
                "converged": False, "error": "no converged extraction"}
            break
        current = to_structure(best[0])
        if n in states:
            rec = best[1]
            results[states[n]] = {
                "li_removed": n, "li_total": n_total, "converged": True,
                **strain_percent(host_rec, rec),
                "c_axis_strain_percent": strain_percent(host_rec, rec)["axis_strain_percent"][2],
                "average_voltage_V": round(
                    insertion_voltage(rec["energy_eV"], host_rec["energy_eV"], e_li, n), 4),
                "symmetry_breaking_gain_meV_per_atom": rec["symmetry_breaking_gain_meV_per_atom"],
            }
    checks = []
    for t in targets:
        got = results.get(t["state"], {}).get(t["quantity"])
        limit = (tol["voltage_tolerance_V"] if t["quantity"].endswith("_V")
                 else tol["strain_tolerance_points"])
        checks.append({
            "state": t["state"], "quantity": t["quantity"], "computed": got,
            "experiment": t["value"], "tolerance": limit, "ref": t["ref"],
            "within_tolerance": got is not None and abs(got - t["value"]) <= limit,
        })
    return {
        "method": f"greedy Li extraction, best of {top_k} relaxed candidates per step",
        "host_cell": {k: host_rec[k] for k in ("n_atoms", "abc_A", "angles_deg", "volume_A3",
                                                "converged", "symmetry_breaking_gain_meV_per_atom")},
        "states": results,
        "checks": checks,
        "pass": all(c["within_tolerance"] for c in checks),
    }


def _favoured(state: dict) -> None:
    """Raise `framework_change_favoured` on a state, unless a change was already observed.

    `framework_changed` means host atoms actually moved during relaxation.
    `framework_change_favoured` means an explicitly built alternative
    arrangement is lower in energy while the host framework is still a local
    minimum: the change is thermodynamically favoured but needs cation or
    anion-layer migration, so it may be slow at room temperature.
    """
    flags = state["flags"]
    if "framework_changed" not in flags and "framework_change_favoured" not in flags:
        state["flags"] = ["framework_change_favoured"] + flags


def _fcc_supercell(n_sites: int) -> list[int]:
    """Most compact (i, j, k) with i*j*k == n_sites, for a supercell of the primitive fcc cell."""
    best = None
    for i in range(1, n_sites + 1):
        if n_sites % i:
            continue
        for j in range(i, n_sites // i + 1):
            if (n_sites // i) % j:
                continue
            k = n_sites // (i * j)
            if k >= j and (best is None or k - i < best[2] - best[0]):
                best = (i, j, k)
    return list(best)


def rocksalt_search(n_li: int, metals: dict, a: float, supercell, n_sampled: int, n_relaxed: int,
                    calc, th: dict, seed: int = 0) -> dict:
    """Lowest energy found for a rock-salt arrangement of n_li working ions + `metals` ({symbol: count}).

    Cations are placed at random on the octahedral sites of a cubic
    close-packed oxygen array (unused sites stay vacant). `n_sampled` random
    orderings are ranked by single-point energy and the best `n_relaxed` are
    relaxed. The search is not exhaustive, so the result is an upper bound on
    the rock-salt energy.
    """
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    prim = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(a), ["X", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]],
    ).get_primitive_structure()
    prim.make_supercell(supercell)
    cat = [i for i, sp in enumerate(prim.species) if sp.symbol == "X"]
    labels = [working_ion(th)["symbol"]] * n_li + [m for m, n in sorted(metals.items()) for _ in range(n)]
    if len(labels) > len(cat):
        return {"converged": False, "error": "more cations than rock-salt sites"}
    rng = np.random.default_rng(seed)
    trials, seen = [], set()
    for _ in range(n_sampled * 5):
        if len(trials) == n_sampled:
            break
        order = rng.permutation(len(cat))
        key = tuple(sorted((labels[n], int(order[n])) for n in range(len(labels))))
        if key in seen:
            continue
        seen.add(key)
        s = prim.copy()
        for n, label in enumerate(labels):
            s.replace(cat[order[n]], label)
        s.remove_sites([cat[j] for j in order[len(labels):]])
        trials.append((_single_point(s, calc), s))
    trials.sort(key=lambda p: p[0])
    best = None
    for _, s in trials[:n_relaxed]:
        atoms, rec = relax(to_atoms(s), calc, fmax, steps)
        if rec["converged"] and (best is None or rec["energy_eV"] < best[1]["energy_eV"]):
            best = (atoms, rec)
    if best is None:
        return {"converged": False, "error": "no converged rock-salt ordering"}
    return {"converged": True, "energy_eV": round(best[1]["energy_eV"], 5),
            "volume_A3": round(best[1]["volume_A3"], 3), "n_atoms": best[1]["n_atoms"],
            "orderings_sampled": len(trials), "orderings_relaxed": n_relaxed,
            "formula": best[0].get_chemical_formula()}


def rocksalt_arrangement(n_li: int, n_metal: int, metal: str, spec: dict, calc, th: dict,
                         seed: int = 0) -> dict:
    """Rock-salt arrangement for a single-metal host, cell taken from the benchmark spec."""
    return rocksalt_search(n_li, {metal: n_metal}, spec["a"], spec["supercell"],
                           spec["orderings_sampled"], spec["orderings_relaxed"], calc, th, seed)


def apply_rocksalt_generic(sweep: dict, host_supercell: Structure, n_units: int, calc, th: dict) -> None:
    """Rock-salt comparison for any host: same atoms, cubic close-packed oxygen, random cation order.

    The cell is a supercell of primitive fcc with one site per host anion and
    the host's volume per anion as the starting volume. Energies are compared
    per redox unit (`n_units`), and `framework_change_favoured` is raised where
    the rock-salt arrangement is lower.
    """
    spec = th["screen"]["rocksalt"]
    ion = working_ion(th)["symbol"]
    counts = host_supercell.composition.get_el_amt_dict()
    n_anion = int(round(counts.pop("O")))
    metals = {el: int(round(n)) for el, n in counts.items() if el != ion}
    a = float((4.0 * host_supercell.volume / n_anion) ** (1.0 / 3.0))
    for st in sweep["states"]:
        if not st.get("converged") or "energy_eV" not in st:
            continue
        rs = rocksalt_search(st["n_li"], metals, a, _fcc_supercell(n_anion),
                             spec["orderings_sampled"], spec["orderings_relaxed"], calc, th)
        if rs.get("converged"):
            gain = (st["energy_eV"] - rs["energy_eV"]) / n_units
            rs["energy_gain_over_host_framework_eV_per_redox_ion"] = round(gain, 4)
            if gain > 0:
                _favoured(st)
        st["transformed_arrangement"] = {"type": "rocksalt", **rs}


def apply_transformed_arrangement(sweep: dict, t: dict, n_fu: int, calc, th: dict) -> None:
    """Compare each recorded state of `sweep` with the explicit transformed arrangement.

    Adds `transformed_arrangement` to each state and raises
    `framework_change_favoured` where the transformed arrangement is lower in
    energy (the rule used for the spinel 8a -> 16c move). Both cells must hold the same number of formula units.
    """
    spec = t["transformed_arrangement"]
    n_metal = n_fu * spec["metal_per_formula_unit"]
    n_anion = n_fu * (t["atoms_per_formula_unit"] - spec["metal_per_formula_unit"])
    if n_anion != int(np.prod(spec["supercell"])):
        raise ValueError("transformed cell and host cell hold different numbers of anions")
    for st in sweep["states"]:
        if not st.get("converged") or "energy_eV" not in st:
            continue
        rs = rocksalt_arrangement(st["n_li"], n_metal, spec["metal"], spec, calc, th)
        if rs.get("converged"):
            gain = (st["energy_eV"] - rs["energy_eV"]) / n_fu
            rs["energy_gain_over_host_framework_eV_per_fu"] = round(gain, 4)
            if gain > 0:
                _favoured(st)
        st["transformed_arrangement"] = {"type": spec["type"], **rs}


def layered_arrangement(x: float, spec: dict, calc, th: dict, seed: int = 0) -> dict:
    """Lowest energy found for a layered (O3) Li_x MO2 at Li content x per formula unit.

    Starts from the fully lithiated layered structure and keeps a random
    subset of the Li; `orderings_sampled` subsets are ranked by single-point
    energy and the best `orderings_relaxed` are relaxed. Upper bound, as for
    the rock-salt search.
    """
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    lat = spec["lattice"]
    full = Structure.from_spacegroup(
        spec["spacegroup"], Lattice.hexagonal(lat["a"], lat["c"]),
        [w["species"] for w in spec["wyckoff"]], [w["coords"] for w in spec["wyckoff"]],
    ).get_primitive_structure()
    full.make_supercell(spec["supercell"])
    ion = working_ion(th)["symbol"]
    li = [i for i, sp in enumerate(full.species) if sp.symbol == ion]
    n_fu = len(li)
    n_keep = round(x * n_fu)
    if abs(n_keep - x * n_fu) > 1e-6:
        return {"converged": False, "error": f"x = {x} not representable with {n_fu} formula units"}
    rng = np.random.default_rng(seed)
    trials, seen = [], set()
    for _ in range(spec["orderings_sampled"] * 5):
        if len(trials) == spec["orderings_sampled"]:
            break
        keep = tuple(sorted(rng.choice(len(li), n_keep, replace=False)))
        if keep in seen:
            continue
        seen.add(keep)
        s = full.copy()
        s.remove_sites([li[j] for j in range(len(li)) if j not in keep])
        trials.append((_single_point(s, calc), s))
    trials.sort(key=lambda p: p[0])
    best = None
    for _, s in trials[:spec["orderings_relaxed"]]:
        atoms, rec = relax(to_atoms(s), calc, fmax, steps)
        if rec["converged"] and (best is None or rec["energy_eV"] < best[1]["energy_eV"]):
            best = (atoms, rec)
    if best is None:
        return {"converged": False, "error": "no converged layered ordering"}
    return {"converged": True, "energy_eV_per_fu": round(best[1]["energy_eV"] / n_fu, 5),
            "volume_A3_per_fu": round(best[1]["volume_A3"] / n_fu, 3),
            "orderings_sampled": len(trials), "orderings_relaxed": spec["orderings_relaxed"],
            "formula": best[0].get_chemical_formula()}


def apply_layered_arrangement(sweep: dict, spec: dict, n_fu: int, calc, th: dict) -> None:
    """Compare each recorded state with the layered arrangement at the same x.

    Same rule as `apply_transformed_arrangement`: `framework_change_favoured`
    is raised where the layered arrangement is lower in energy.
    """
    for st in sweep["states"]:
        if not st.get("converged") or "energy_eV" not in st:
            continue
        la = layered_arrangement(st["n_li"] / n_fu, spec, calc, th)
        if la.get("converged"):
            gain = st["energy_eV"] / n_fu - la["energy_eV_per_fu"]
            la["energy_gain_over_host_framework_eV_per_fu"] = round(gain, 4)
            if gain > 0:
                _favoured(st)
        st["layered_arrangement"] = la


# ---------------------------------------------------------------- CrO2 ----

def greedy_lithiate(host_atoms, n_li: int, calc, th: dict, top_k: int = 2,
                    max_candidates: int = 80) -> list[tuple]:
    """Insert Li one at a time. Returns [(n, atoms, record)] for n = 1..n_li.

    Each step ranks the candidate sites of the current relaxed structure by
    single-point energy, fully relaxes the best `top_k`, and keeps the lowest.
    This is a greedy search, not an exhaustive enumeration of Li orderings.
    """
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    current = to_structure(host_atoms)
    ion = working_ion(th)
    out = []
    for n in range(1, n_li + 1):
        cands = interstitial_sites(current, ion["min_o"], ion["min_m"])[:max_candidates]
        if not cands:
            out.append((n, None, {"converged": False, "error": "no candidate Li site"}))
            break
        scored = sorted(
            ((_single_point(insert_li(current, c["frac_coords"], ion["symbol"]), calc), i)
             for i, c in enumerate(cands)), key=lambda t: t[0])
        best = None
        for _, i in scored[:top_k]:
            atoms, rec = relax(to_atoms(insert_li(current, cands[i]["frac_coords"], ion["symbol"])),
                               calc, fmax, steps)
            if rec["converged"] and (best is None or rec["energy_eV"] < best[1]["energy_eV"]):
                best = (atoms, rec)
        if best is None:
            out.append((n, None, {"converged": False, "error": "no converged insertion"}))
            break
        current = to_structure(best[0])
        out.append((n, best[0], best[1]))
    return out


def insertion_sweep(host_unit_atoms, supercell, atoms_per_fu: int, record_at: dict,
                    calc, e_li: float, th: dict, pd=None, cell_label: str = "",
                    n_units: int | None = None, collect: dict | None = None) -> dict:
    """Greedy Li insertion into a supercell, recording the states in `record_at` (n_li -> x).

    x is counted per formula unit, or per `n_units` when given (the screen
    counts per redox-active ion). `collect`, if given, receives the relaxed
    structures: collect["host"] and collect[n_li].
    """
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    sup = to_structure(host_unit_atoms)
    sup.make_supercell(supercell)
    n_fu = n_units or len(sup) // atoms_per_fu
    host_atoms, host_rec = relax_host(to_atoms(sup), calc, fmax, steps)
    if collect is not None:
        collect["host"], collect["host_record"] = host_atoms, host_rec
    states, prev = [], (0, host_rec["energy_eV"])
    for n, atoms, rec in greedy_lithiate(host_atoms, max(record_at), calc, th):
        if atoms is None:
            states.append({"n_li": n, **rec})
            break
        if n in record_at:
            if collect is not None:
                collect[n] = atoms
            st = _state(host_rec, host_atoms, rec, atoms, n, n_fu, e_li, pd)
            st["step_voltage_V"] = round(
                insertion_voltage(prev[1], rec["energy_eV"], e_li, n - prev[0]), 4)
            st["flags"] = flags_for(st, th)
            prev = (n, rec["energy_eV"])
            states.append(st)
    out = {"cell": cell_label or f"supercell of {n_fu} formula units"}
    if pd is not None:
        out["host_e_above_hull_eV_per_atom"] = hull_distance(
            pd, host_atoms.get_chemical_formula(), host_rec["energy_eV"],
            to_structure(host_atoms))["e_above_hull_eV_per_atom"]
    return {
        **out,
        "method": "greedy Li insertion, best of 2 relaxed candidates per step",
        "host_converged": host_rec["converged"],
        "host_symmetry_breaking_gain_meV_per_atom": host_rec["symmetry_breaking_gain_meV_per_atom"],
        "states": states,
    }


# --------------------------------------------------------------- Fe3O4 ----

def cro2_sweep(host_unit_atoms, calc, e_li: float, th: dict, pd=None) -> dict:
    """LixCrO2 at x = 0.1, 0.2, 0.3, 0.5 in a sqrt5 x sqrt5 x 2 rutile cell (20 f.u.)."""
    return insertion_sweep(
        host_unit_atoms, [[2, 1, 0], [-1, 2, 0], [0, 0, 2]], 3,
        {2: 0.1, 4: 0.2, 6: 0.3, 10: 0.5}, calc, e_li, th, pd,
        "sqrt5 x sqrt5 x 2 rutile supercell, 20 formula units")


def fe3o4_cell_with_sites() -> tuple[Structure, list[int], np.ndarray]:
    """Primitive spinel cell, indices of its 8a Fe, fractional coords of 16c sites."""
    t = load_yaml("benchmarks/targets.yaml")["Fe3O4"]
    conv = Structure.from_spacegroup(
        t["spacegroup"], Lattice.cubic(t["experiment"]["a"]),
        [w["species"] for w in t["wyckoff"]] + ["He"],
        [w["coords"] for w in t["wyckoff"]] + [[0.0, 0.0, 0.0]],   # 16c marked with He
    )
    prim = conv.get_primitive_structure()
    frac_16c = np.array([s.frac_coords for s in prim if s.specie.symbol == "He"])
    prim.remove_species(["He"])
    dm = prim.distance_matrix
    is_o = np.array([s.specie.symbol == "O" for s in prim])
    idx_8a = [i for i, s in enumerate(prim)
              if s.specie.symbol == "Fe" and int(((dm[i] < 2.0) & is_o).sum()) == 4]
    assert len(prim) == 14 and len(idx_8a) == 2 and len(frac_16c) == 4
    return prim, idx_8a, frac_16c


def fe3o4_variants(host: Structure, idx_8a: list[int], frac_16c: np.ndarray,
                   n_li: int) -> dict[int, list[Structure]]:
    """Symmetry-distinct LixFe3O4 arrangements, keyed by number of 8a Fe moved to 16c.

    Li fills free 16c sites first, then any vacated 8a sites.
    """
    out: dict[int, list[Structure]] = {}
    matcher = StructureMatcher(ltol=0.05, stol=0.05, angle_tol=1, primitive_cell=False,
                               scale=False, attempt_supercell=False)
    for k in range(len(idx_8a) + 1):
        structs = []
        for moved in combinations(idx_8a, k):
            vacated = [host[i].frac_coords for i in moved]
            for dest in permutations(range(len(frac_16c)), k):
                free_16c = [f for j, f in enumerate(frac_16c) if j not in dest]
                if n_li <= len(free_16c):
                    li_sets = [list(c) for c in combinations(free_16c, n_li)]
                elif n_li - len(free_16c) <= len(vacated):
                    li_sets = [free_16c + list(c)
                               for c in combinations(vacated, n_li - len(free_16c))]
                else:
                    li_sets = []
                for li in li_sets:
                    s = host.copy()
                    for i, j in zip(moved, dest):
                        s.replace(i, "Fe", coords=frac_16c[j])
                    for f in li:
                        s.append("Li", f)   # thesis system: Li only
                    structs.append(s)
        distinct = [g[0] for g in matcher.group_structures(structs)] if structs else []
        if distinct:
            out[k] = distinct
    return out


def fe3o4_sweep(calc, e_li: float, th: dict, pd=None) -> dict:
    """LixFe3O4 at x = 0, 0.5, 1, 2: spinel framework vs 8a Fe moved to 16c.

    The x = 0 reference is the lowest-energy Li-free state whose framework is
    still spinel. That can be lower than the directly relaxed host: the
    charge-ordered energy surface has several minima, and a start with one Fe
    displaced can fall back into a deeper one.
    """
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    limit = th["topotactic"]["max_host_cation_displacement"]
    prim, idx_8a, frac_16c = fe3o4_cell_with_sites()
    host_atoms, host_rec = relax_host(to_atoms(prim), calc, fmax, steps)
    host = to_structure(host_atoms)
    n_fu = len(prim) // 7

    def best_per_class(n_li):
        found = {}
        for k, structs in fe3o4_variants(host, idx_8a, frac_16c, n_li).items():
            best, n_bad = None, 0
            for st in structs:
                atoms, rec = relax(to_atoms(st), calc, fmax, steps)
                if not rec["converged"]:
                    n_bad += 1
                elif best is None or rec["energy_eV"] < best[1]["energy_eV"]:
                    best = (atoms, rec)
            found[k] = (best, len(structs), n_bad)
        return found

    # x = 0: pick the reference among Li-free states that are still spinel.
    ref_atoms, ref_rec, ref_from = host_atoms, host_rec, "relaxed host"
    li_free = best_per_class(0)
    for k, (best, _, _) in li_free.items():
        if k == 0 or best is None:
            continue
        moved = host_displacement(host_atoms, best[0])["max_host_cation_displacement_A"]
        if moved <= limit and best[1]["energy_eV"] < ref_rec["energy_eV"]:
            ref_atoms, ref_rec, ref_from = best[0], best[1], f"start with {k} Fe displaced, relaxed back to spinel"

    states, prev = [], (0, ref_rec["energy_eV"])
    for n_li in (0, 1, 2, 4):
        found = li_free if n_li == 0 else best_per_class(n_li)
        by_k = {}
        for k, (best, n_structs, n_bad) in found.items():
            entry = {"n_arrangements": n_structs, "n_not_converged": n_bad}
            if best is not None:
                entry.update(_state(ref_rec, ref_atoms, best[1], best[0], n_li, n_fu, e_li, pd))
            by_k[k] = entry
        done = {k: v for k, v in by_k.items() if "energy_eV" in v}
        k_min = min(done, key=lambda k: done[k]["energy_eV"])
        low = done[k_min]
        st = {
            "x_per_formula_unit": n_li / n_fu,
            "by_number_of_8a_Fe_moved_at_start": {str(k): by_k[k] for k in sorted(by_k)},
            "lowest_energy_start": f"{k_min} of {len(idx_8a)} tetrahedral Fe moved",
            "lowest_energy_eV": low["energy_eV"],
            "delta_V_percent": low["delta_V_percent"],
            "max_host_cation_displacement_A": low["max_host_cation_displacement_A"],
        }
        displaced_lowest = bool(low["max_host_cation_displacement_A"] > limit)
        kept = [v for v in done.values() if v["max_host_cation_displacement_A"] <= limit]
        st["spinel_framework_survives_relaxation"] = bool(kept)
        # changed: no start keeps the spinel framework through relaxation.
        # change_favoured: spinel is still a local minimum but the displaced
        # arrangement is lower in energy.
        st["framework_status"] = ("changed" if not kept else
                                  "change_favoured" if displaced_lowest else "retained")
        if kept and displaced_lowest:
            st["energy_gain_over_spinel_eV_per_fu"] = round(
                (min(v["energy_eV"] for v in kept) - low["energy_eV"]) / n_fu, 4)
        if n_li:
            st["average_voltage_V"] = low["average_voltage_V"]
            st["step_voltage_V"] = round(
                insertion_voltage(prev[1], low["energy_eV"], e_li, n_li - prev[0]), 4)
            prev = (n_li, low["energy_eV"])
        if "e_above_hull_eV_per_atom" in low:
            st["e_above_hull_eV_per_atom"] = low["e_above_hull_eV_per_atom"]
            st["decomposes_to"] = low["decomposes_to"]
        flags = [f for f in flags_for(st, th) if f != "framework_changed"] if n_li else []
        if n_li and st["framework_status"] != "retained":
            flags = ["framework_changed" if st["framework_status"] == "changed"
                     else "framework_change_favoured"] + flags
        st["flags"] = flags
        states.append(st)
    return {
        "cell": "primitive spinel cell, 2 formula units",
        "method": "all symmetry-distinct arrangements relaxed; lowest energy kept per class",
        "host_symmetry_breaking_gain_meV_per_atom": host_rec["symmetry_breaking_gain_meV_per_atom"],
        "reference_state": {
            "from": ref_from,
            "energy_eV": round(ref_rec["energy_eV"], 5),
            "below_relaxed_host_eV_per_fu": round(
                (host_rec["energy_eV"] - ref_rec["energy_eV"]) / n_fu, 4),
        },
        "states": states,
    }


# ------------------------------------------------- generic spinel test ----

def spinel_sites(structure: Structure, cutoff: float = 2.45, ion: str = "Li"):
    """Tetrahedral cations and the empty octahedral (16c-type) sites of a spinel-like host.

    A host qualifies when cations : oxygen = 3 : 4, one third of the cations
    have four oxygen neighbours and the rest five or six. The tetrahedral
    cations form a diamond network, and each empty octahedral site lies at the
    midpoint of a bond of that network; that construction also works in
    distorted cells (inverse spinels, hausmannite). Returns None for other
    hosts, else {"tetra": [site index], "octa": [frac coords], "adjacent": {index: [octa index]}}.
    """
    cat = [i for i, s in enumerate(structure) if s.specie.symbol not in ("O", ion)]
    n_o = sum(1 for s in structure if s.specie.symbol == "O")
    if not cat or 3 * n_o != 4 * len(cat):
        return None
    cn = {i: sum(1 for nb in structure.get_neighbors(structure[i], cutoff) if nb.specie.symbol == "O")
          for i in cat}
    tetra = [i for i in cat if cn[i] == 4]
    if 3 * len(tetra) != len(cat) or any(cn[i] < 5 for i in cat if i not in tetra):
        return None
    tset = set(tetra)
    pairs = {i: [nb for nb in structure.get_neighbors(structure[i], 5.0) if nb.index in tset]
             for i in tetra}
    d_min = min(nb.nn_distance for nbs in pairs.values() for nb in nbs)
    lat = structure.lattice
    octa: list[np.ndarray] = []
    adjacent: dict[int, list[int]] = {i: [] for i in tetra}
    for i in tetra:
        for nb in pairs[i]:
            if nb.nn_distance > 1.15 * d_min:
                continue
            mid = np.mod((structure[i].frac_coords + nb.frac_coords) / 2.0, 1.0)
            for j, q in enumerate(octa):
                d = mid - q
                if np.linalg.norm(lat.get_cartesian_coords(d - np.round(d))) < 0.3:
                    break
            else:
                octa.append(mid)
                j = len(octa) - 1
            if j not in adjacent[i]:
                adjacent[i].append(j)
    if len(octa) != 2 * len(tetra):
        return None
    return {"tetra": tetra, "octa": octa, "adjacent": adjacent}


def spinel_alternative(host: Structure, sites: dict, n_li: int, k: int, calc, th: dict,
                       seed: int = 0):
    """Lowest energy found with k tetrahedral cations moved to a neighbouring empty octahedral site.

    Li goes on the remaining empty octahedral sites, then on the vacated
    tetrahedral sites. Random arrangements are ranked by single-point energy
    and the best few relaxed: an upper bound, like the rock-salt search.
    Returns (atoms, record) of the best relaxed arrangement, or (None, {"error": ...}).
    """
    spec = th["screen"]["spinel"]
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    ion = working_ion(th)["symbol"]
    tetra, octa, adjacent = sites["tetra"], sites["octa"], sites["adjacent"]
    if n_li > len(octa):
        return None, {"error": "more Li than empty octahedral and vacated tetrahedral sites"}
    rng = np.random.default_rng(seed + 1000 * k + n_li)
    trials, seen = [], set()
    for _ in range(spec["orderings_sampled"] * 20):
        if len(trials) == spec["orderings_sampled"]:
            break
        moved = [int(i) for i in rng.choice(tetra, k, replace=False)]
        dest, ok = {}, True
        for i in moved:
            free = [j for j in adjacent[i] if j not in dest.values()]
            if not free:
                ok = False
                break
            dest[i] = int(rng.choice(free))
        if not ok:
            continue
        free_octa = [j for j in range(len(octa)) if j not in dest.values()]
        n_on_octa = min(n_li, len(free_octa))
        li_octa = sorted(int(j) for j in rng.choice(free_octa, n_on_octa, replace=False))
        li_tet = sorted(int(i) for i in rng.choice(moved, n_li - n_on_octa, replace=False)) \
            if n_li > n_on_octa else []
        key = (tuple(sorted(dest.items())), tuple(li_octa), tuple(li_tet))
        if key in seen:
            continue
        seen.add(key)
        s = host.copy()
        vacated = {i: host[i].frac_coords.copy() for i in moved}
        for i, j in dest.items():
            s.replace(i, host[i].specie, coords=octa[j])
        for j in li_octa:
            s.append(ion, octa[j])
        for i in li_tet:
            s.append(ion, vacated[i])
        trials.append((_single_point(s, calc), s))
    if not trials:
        return None, {"error": "no arrangement could be built"}
    trials.sort(key=lambda p: p[0])
    best = None
    for _, s in trials[:spec["orderings_relaxed"]]:
        atoms, rec = relax(to_atoms(s), calc, fmax, steps)
        if rec["converged"] and (best is None or rec["energy_eV"] < best[1]["energy_eV"]):
            best = (atoms, rec)
    if best is None:
        return None, {"error": "no converged arrangement"}
    return best[0], {**best[1], "orderings_sampled": len(trials)}


def apply_spinel_generic(sweep: dict, host_atoms, n_units: int, calc, th: dict) -> bool:
    """Spinel framework vs tetrahedral cations moved to octahedral sites, at each recorded state.

    The generic form of the Fe3O4 calibration test (8a -> 16c). The moved
    arrangement is built in the same cell as the insertion sweep, so energies
    compare directly. `framework_change_favoured` is raised when a moved
    arrangement is lower in energy and its cations are still displaced after
    relaxation; one that relaxes back to the host framework is only a better
    Li ordering and is recorded as such. Returns False when the host is not spinel-like.
    """
    host = to_structure(host_atoms)
    sites = spinel_sites(host, th["screen"]["spinel"]["oxygen_cutoff_A"], working_ion(th)["symbol"])
    if sites is None:
        return False
    limit = th["topotactic"]["max_host_cation_displacement"]
    n_t = len(sites["tetra"])
    for st in sweep["states"]:
        if not st.get("converged") or "energy_eV" not in st:
            continue
        by_k, best_gain = {}, None
        for k in sorted({1, max(1, n_t // 2), n_t}):
            atoms, rec = spinel_alternative(host, sites, st["n_li"], k, calc, th)
            if atoms is None:
                by_k[str(k)] = rec
                continue
            moved = host_displacement(host_atoms, atoms)["max_host_cation_displacement_A"]
            gain = (st["energy_eV"] - rec["energy_eV"]) / n_units
            by_k[str(k)] = {"energy_eV": round(rec["energy_eV"], 5),
                            "energy_gain_over_host_framework_eV_per_redox_ion": round(gain, 4),
                            "max_host_cation_displacement_A": moved,
                            "still_displaced_after_relaxation": bool(moved > limit),
                            "orderings_sampled": rec["orderings_sampled"]}
            if moved > limit and (best_gain is None or gain > best_gain):
                best_gain = gain
        st["spinel_arrangement"] = {"tetrahedral_cations_in_cell": n_t,
                                    "by_number_of_tetrahedral_cations_moved": by_k,
                                    "best_gain_eV_per_redox_ion": None if best_gain is None else round(best_gain, 4)}
        if best_gain is not None and best_gain > 0:
            _favoured(st)
    return True
