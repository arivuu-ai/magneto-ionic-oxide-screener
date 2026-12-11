"""Calibration baseline for the thesis hosts (Fe3O4, CrO2).

For each calculator (MatterSim, CHGNet) and each host:
  1. relax the host cell and compare lattice parameters with experiment;
  2. find the lowest-energy interstitial Li site (1 Li per primitive cell);
  3. relax a dilute supercell with and without that Li;
  4. report strain, insertion voltage, host-framework displacement and,
     for CHGNet only, unsigned site magnetic-moment magnitudes.

Lattice parameters are judged in two tiers: a warning against experiment
and a hard gate against Materials Project DFT (needs MP_API_KEY).

Writes benchmarks/thesis_validation.json. Exits 0 only when every
relaxation converged and the MP DFT gate ran and passed.
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
from pymatgen.io.ase import AseAtomsAdaptor

from . import magnetism as mg
from . import relax as rx
from .config import ROOT, calibration_config_hash, load_yaml, thresholds, working_ion
from .kinetics import migration_barriers
from .lithiate import insert_li, interstitial_sites
from .stability import (build_phase_diagram, host_displacement, insertion_voltage,
                        strain_percent)
from .structures import build_control, build_host, build_reference, metal_bcc
from .sweeps import apply_layered_arrangement, apply_transformed_arrangement, cro2_sweep, extraction_sweep, fe3o4_sweep, insertion_sweep

CALCULATORS = ("mattersim", "chgnet")
PRIMARY = "mattersim"          # hard gates, hull distances and controls use this model
HOST_METAL = {"Fe3O4": "Fe", "CrO2": "Cr", "NiO": "Ni", "CoO": "Co", "Fe2O3": "Fe"}


def chemsys(name: str, th: dict) -> tuple:
    """Elements of the phase diagram for a host: working ion, host metal, oxygen."""
    return (working_ion(th)["symbol"], HOST_METAL[name], "O")
# Supercells of the primitive cell giving >= 9 A between Li images.
DILUTE_SUPERCELL = {"Fe3O4": (2, 2, 2), "CrO2": (3, 3, 4)}
OUT = ROOT / "benchmarks" / "thesis_validation.json"

to_atoms = AseAtomsAdaptor.get_atoms
to_structure = AseAtomsAdaptor.get_structure


def fetch_mp_reference(targets: dict) -> dict | None:
    """MP DFT lattice and magnetic data for the pinned hosts (cached on disk).

    Returns None without MP_API_KEY. An id whose formula or space group does
    not match the target is returned with verified=False and no lattice.
    """
    key = os.environ.get("MP_API_KEY")
    if not key:
        return None
    from mp_api.client import MPRester
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    cache = ROOT / "data" / "cache" / "mp_benchmark_hosts_v2.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    with MPRester(key) as mpr:
        db_version = mpr.get_database_version()
        for name, t in targets.items():
            doc = mpr.materials.summary.search(
                material_ids=[t["mp_id_candidate"]],
                fields=["material_id", "formula_pretty", "symmetry", "structure", "ordering",
                        "total_magnetization", "energy_above_hull"],
            )[0]
            verified = (doc.formula_pretty == name
                        and int(doc.symmetry.number) == t["spacegroup_number"])
            rec = {
                "mp_id": str(doc.material_id),
                "db_version": db_version,
                "formula": doc.formula_pretty,
                "spacegroup_number": int(doc.symmetry.number),
                "verified": bool(verified),
                "ordering_mp_default": str(doc.ordering),
                "total_magnetization_muB_per_cell": doc.total_magnetization,
                "n_sites": len(doc.structure),
                "energy_above_hull_eV_per_atom": doc.energy_above_hull,
            }
            if verified:
                keys = list(t["experiment"])

                def conv_lattice(structure):
                    lat = SpacegroupAnalyzer(
                        structure, symprec=0.01).get_conventional_standard_structure().lattice
                    return {k: getattr(lat, k) for k in keys}

                # The summary structure is usually r2SCAN; the models are trained on
                # PBE(+U). Gate against the lowest-energy GGA(+U) relaxation instead.
                mat = mpr.materials.search(
                    material_ids=[t["mp_id_candidate"]],
                    fields=["origins", "task_types", "run_types"])[0]
                run_types = {str(k): str(v) for k, v in mat.run_types.items()}
                origin = next((str(o.task_id) for o in mat.origins if o.name == "structure"), None)
                rec["summary_structure"] = {"run_type": run_types.get(origin),
                                            "task_id": origin,
                                            "lattice_A": conv_lattice(doc.structure)}
                ids = [str(k) for k, v in mat.task_types.items()
                       if "Structure Optimization" in str(v)
                       and run_types.get(str(k), "").startswith("GGA")]
                best = None
                for task in mpr.materials.tasks.search(task_ids=ids, fields=["task_id", "output"]):
                    s = task.output.structure
                    if (s.composition.reduced_formula != name or SpacegroupAnalyzer(
                            s, symprec=0.01).get_space_group_number() != t["spacegroup_number"]):
                        continue
                    e = task.output.energy / len(s)
                    if best is None or e < best[0]:
                        best = (e, str(task.task_id), s)
                if best is None:
                    rec["verified"] = False
                    rec["error"] = "no GGA(+U) relaxation in the target space group"
                else:
                    rec["reference"] = {"run_type": run_types[best[1]], "task_id": best[1],
                                        "rule": "lowest-energy GGA(+U) relaxation in target space group"}
                    rec["lattice_A"] = conv_lattice(best[2])
            out[name] = rec
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=2))
    return out


def lattice_check(name: str, host_rec: dict, n_prim_per_conv: int, cal: dict,
                  mp_ref: dict | None, primary: bool = True) -> dict:
    exp = load_yaml("benchmarks/targets.yaml")[name]["experiment"]
    if name == "Fe3O4":
        # Primitive fcc cell -> conventional cubic edge.
        calc = {"a": (n_prim_per_conv * host_rec["volume_A3"]) ** (1 / 3)}
    else:
        calc = {"a": host_rec["abc_A"][0], "c": host_rec["abc_A"][2]}
    out = {}
    for k, v_exp in exp.items():
        err = (calc[k] - v_exp) / v_exp
        out[k] = {
            "calc_A": round(calc[k], 4),
            "vs_experiment": {
                "ref_A": v_exp,
                "error_percent": round(100 * err, 3),
                "warning": bool(abs(err) > cal["experiment_warn_tolerance"]),
            },
        }
        if mp_ref is None:
            out[k]["vs_mp_dft"] = "not_run"
        elif not mp_ref.get("verified"):
            out[k]["vs_mp_dft"] = {"error": mp_ref.get(
                "error", f"{mp_ref['mp_id']} is {mp_ref['formula']} "
                         f"sg {mp_ref['spacegroup_number']}, not {name}")}
        else:
            v_mp = mp_ref["lattice_A"][k]
            err_mp = (calc[k] - v_mp) / v_mp
            out[k]["vs_mp_dft"] = {
                "reference": f"{mp_ref['reference']['run_type']} task {mp_ref['reference']['task_id']}",
                "ref_A": round(v_mp, 4),
                "error_percent": round(100 * err_mp, 3),
                # Hard gate for the primary model; a warning for the cross-check model.
                ("pass" if primary else "within_tolerance"):
                    bool(abs(err_mp) <= cal["mp_dft_tolerance"]),
            }
            if not primary and not out[k]["vs_mp_dft"]["within_tolerance"]:
                out[k]["vs_mp_dft"]["warning"] = True
    return out


def magmom_summary(symbols: list[str], host_rec: dict, lith_rec: dict) -> dict | None:
    """CHGNet only. Magnitudes are unsigned; they indicate valence, not ordering."""
    key = "site_magmom_magnitudes_muB"
    if key not in host_rec:
        return None
    mh = np.array(host_rec[key])
    ml = np.array(lith_rec[key][: len(mh)])
    sym = np.array(symbols)
    per_species = {}
    for el in sorted(set(symbols)):
        m = sym == el
        per_species[el] = {
            "host_mean": round(float(mh[m].mean()), 3),
            "lithiated_mean": round(float(ml[m].mean()), 3),
            "host_min_max": [float(mh[m].min()), float(mh[m].max())],
            "lithiated_min_max": [float(ml[m].min()), float(ml[m].max())],
        }
    order = np.argsort(-np.abs(ml - mh))[:3]
    return {
        "note": "unsigned site magnitudes; not a net moment and not an ordering",
        "per_species_muB": per_species,
        "largest_site_changes": [
            {"site": int(i), "species": symbols[i], "host": float(mh[i]), "lithiated": float(ml[i])}
            for i in order
        ],
        "li_magnitude_muB": float(lith_rec[key][-1]),
    }


def strip(rec: dict) -> dict:
    """Relaxation record without the per-site magmom list (summarised elsewhere)."""
    return {k: (round(v, 5) if isinstance(v, float) else v)
            for k, v in rec.items() if k != "site_magmom_magnitudes_muB"}


def run_host(name: str, calc, e_li: float, th: dict, mp_ref: dict | None,
             primary: bool = True, pd=None) -> dict:
    fmax, steps = th["relax"]["fmax"], th["relax"]["max_steps"]
    conv = build_host(name)
    prim = conv.get_primitive_structure() if name == "Fe3O4" else conv
    n_prim_per_conv = round(len(conv) / len(prim))
    n_fu = len(prim) // (7 if name == "Fe3O4" else 3)

    host_atoms, host_rec = rx.relax_host(to_atoms(prim), calc, fmax, steps)
    result = {
        "host_cell": strip(host_rec),
        "lattice_vs_experiment": lattice_check(
            name, host_rec, n_prim_per_conv, th["calibration"], mp_ref, primary
        ),
    }

    # Site search on the relaxed host, 1 Li per primitive cell.
    host_struct = to_structure(host_atoms)
    ion = working_ion(th)
    cands = interstitial_sites(host_struct, ion["min_o"], ion["min_m"])
    tried = []
    best = None
    for c in cands[: th["lithiate"]["max_sites_relaxed"]]:
        atoms, rec = rx.relax(to_atoms(insert_li(host_struct, c["frac_coords"], ion["symbol"])), calc, fmax, steps)
        tried.append({
            "start_frac_coords": [round(x, 4) for x in c["frac_coords"]],
            "start_d_li_o_A": c["d_li_o_A"],
            "start_d_li_m_A": c["d_li_m_A"],
            "energy_eV": round(rec["energy_eV"], 5),
            "converged": rec["converged"],
        })
        if rec["converged"] and (best is None or rec["energy_eV"] < best[1]["energy_eV"]):
            best = (atoms, rec, c)
    result["li_sites"] = {"n_distinct_candidates": len(cands), "relaxed": tried}
    if best is None:
        result["error"] = "no converged Li site"
        return result

    lith_atoms, lith_rec, site = best
    x = 1 / n_fu
    result[f"x={x:g}_per_formula_unit"] = {
        "li_start_frac_coords": [round(v, 4) for v in site["frac_coords"]],
        "lithiated_cell": strip(lith_rec),
        **strain_percent(host_rec, lith_rec),
        "insertion_voltage_V": round(
            insertion_voltage(host_rec["energy_eV"], lith_rec["energy_eV"], e_li, 1), 4),
        **host_displacement(host_atoms, lith_atoms),
        "chgnet_magmoms": magmom_summary(host_atoms.get_chemical_symbols(), host_rec, lith_rec),
    }
    if "site_magmom_magnitudes_muB" in host_rec:
        result[f"x={x:g}_per_formula_unit"]["reduced_site_assignment"] = mg.assign_reduced_sites(
            host_rec["site_magmom_magnitudes_muB"], lith_rec["site_magmom_magnitudes_muB"],
            host_atoms.get_chemical_symbols(), 1)

    # Dilute limit: one Li in a supercell of the relaxed host.
    sc = DILUTE_SUPERCELL[name]
    sup = host_struct.copy()
    sup.make_supercell(sc)
    sup_li = insert_li(sup, [f / s for f, s in zip(site["frac_coords"], sc)], ion["symbol"])
    sup_atoms, sup_rec = rx.relax_host(to_atoms(sup), calc, fmax, steps)
    supli_atoms, supli_rec = rx.relax(to_atoms(sup_li), calc, fmax, steps)
    x_dil = 1 / (n_fu * int(np.prod(sc)))
    result[f"dilute_x={x_dil:.4g}_per_formula_unit"] = {
        "supercell": list(sc),
        "host_cell": strip(sup_rec),
        "lithiated_cell": strip(supli_rec),
        **strain_percent(sup_rec, supli_rec),
        "insertion_voltage_V": round(
            insertion_voltage(sup_rec["energy_eV"], supli_rec["energy_eV"], e_li, 1), 4),
        **host_displacement(sup_atoms, supli_atoms),
        "chgnet_magmoms": magmom_summary(sup_atoms.get_chemical_symbols(), sup_rec, supli_rec),
    }
    result["composition_sweep"] = (
        fe3o4_sweep(calc, e_li, th, pd) if name == "Fe3O4"
        else cro2_sweep(host_atoms, calc, e_li, th, pd))
    return result


def fill_no_target(node):
    """Thesis targets with every empty field spelled out as 'no_target'."""
    if isinstance(node, dict):
        return {k: fill_no_target(v) for k, v in node.items()}
    return "no_target" if node is None else node


def collect_failures(node, path="") -> list[str]:
    fails = []
    if isinstance(node, dict):
        if node.get("converged") is False:
            fails.append(f"{path}: not converged")
        if node.get("pass") is False:
            fails.append(f"{path}: outside tolerance ({node.get('error_percent')}%)")
        if "error" in node:
            fails.append(f"{path}: {node['error']}")
        for k, v in node.items():
            fails += collect_failures(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            fails += collect_failures(v, f"{path}[{i}]")
    return fails


def collect_warnings(node, path="") -> list[str]:
    warns = []
    if isinstance(node, dict):
        if node.get("warning") is True:
            warns.append(f"{path}: {node.get('error_percent')}% off")
        for k, v in node.items():
            warns += collect_warnings(v, f"{path}/{k}")
    return warns


def run_kinetics(calc, th: dict, tag: str) -> dict:
    """Dilute-limit Li migration barriers for the thesis systems."""
    out = {}
    for name in load_yaml("benchmarks/targets.yaml"):
        print(f"[{tag}] kinetics {name} ...", file=sys.stderr, flush=True)
        host_atoms, host_rec = rx.relax_host(to_atoms(build_host(name)), calc,
                                             th["relax"]["fmax"], th["relax"]["max_steps"])
        out[name] = (migration_barriers(host_atoms, calc, th, build_host(name)) if host_rec["converged"]
                     else {"error": "host not converged"})
    return out


def update_kinetics() -> int:
    """Recompute only the migration barriers and merge them into the existing report."""
    th = thresholds()
    report = json.loads(OUT.read_text())
    calc = rx.get_calculator(PRIMARY, rx.default_device())
    report["results"][PRIMARY]["kinetics"] = run_kinetics(calc, th, PRIMARY)
    report["kinetics_updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return finalize(report, not report["calibration_step_1_host_structures"]["not_run"])


def run_reference_hosts(calc, e_li: float, th: dict, tag: str) -> dict:
    out = {}
    for name in load_yaml("benchmarks/reference_hosts.yaml"):
        print(f"[{tag}] reference {name} ...", file=sys.stderr, flush=True)
        s, t = build_reference(name)
        out[name] = extraction_sweep(s, t["supercell"], {int(k): v for k, v in t["states"].items()},
                                     t["targets"], calc, e_li, th)
    return out


def mark_caught(sweep: dict) -> None:
    caught = sorted({f for s in sweep["states"] for f in s.get("flags", [])
                     if f in ("conversion_likely", "framework_changed",
                              "framework_change_favoured")})
    sweep["caught_by"] = caught
    sweep["pass"] = bool(caught)


def update_transformed() -> int:
    """Recompute only the transformed-arrangement comparison of the negative controls."""
    th = thresholds()
    report = json.loads(OUT.read_text())
    calc = rx.get_calculator(PRIMARY, rx.default_device())
    controls = report["results"][PRIMARY]["negative_controls"]
    for name, t in load_yaml("benchmarks/controls.yaml").items():
        if "transformed_arrangement" not in t:
            continue
        print(f"[{PRIMARY}] transformed arrangement {name} ...", file=sys.stderr, flush=True)
        conv, _ = build_control(name)
        n_fu = len(conv) * int(np.prod(t["supercell"])) // t["atoms_per_formula_unit"]
        apply_transformed_arrangement(controls[name], t, n_fu, calc, th)
        mark_caught(controls[name])
    for name, t in load_yaml("benchmarks/targets.yaml").items():
        sweep = report["results"][PRIMARY][name]["composition_sweep"]
        if "transformed_arrangement" in t:
            print(f"[{PRIMARY}] transformed arrangement {name} ...", file=sys.stderr, flush=True)
            n_fu = round(sweep["states"][0]["n_li"] / sweep["states"][0]["x_per_formula_unit"])
            apply_transformed_arrangement(sweep, t, n_fu, calc, th)
            if "layered_arrangement" in t:
                apply_layered_arrangement(sweep, t["layered_arrangement"], n_fu, calc, th)
    report["transformed_arrangement_updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return finalize(report, not report["calibration_step_1_host_structures"]["not_run"])


def apply_magnetism(report: dict) -> None:
    """Attach the ordering temperature and `dM_proxy` to the thesis systems (no model needed)."""
    models = mg.magnetic_models()
    prim = report["results"][PRIMARY]
    for name, model in models.items():
        if name not in prim:        # models of screening candidates live in the same file
            continue
        prim[name]["ordering_temperature"] = mg.ordering_temperature(
            name, report["thresholds"]["magnetism"]["room_temperature_K"])
        for st in prim[name]["composition_sweep"]["states"]:
            if st["x_per_formula_unit"] > 0:
                st["dM_proxy"] = mg.dm_proxy(model, st["x_per_formula_unit"], st.get("flags", []))


def thesis_boundary_checks(report: dict) -> list[dict]:
    """Calibration step 2: the composition boundaries measured in the thesis."""
    th = report["thresholds"]
    tol_dm, tol_v = th["magnetism"]["dm_tolerance_points"], th["reference_hosts"]["voltage_tolerance_V"]
    prim = report["results"][PRIMARY]
    cr = {s["x_per_formula_unit"]: s for s in prim["CrO2"]["composition_sweep"]["states"]}
    fe = {s["x_per_formula_unit"]: s for s in prim["Fe3O4"]["composition_sweep"]["states"]}
    checks = []

    def add(system, what, computed, target, ok, ref, note=""):
        checks.append({"system": system, "check": what, "computed": computed, "thesis": target,
                       "status": "not_run" if ok is None else ("pass" if ok else "fail"),
                       "ref": ref, **({"note": note} if note else {})})

    def near(value, target):
        return value is not None and abs(value - target) <= tol_dm

    def counting(st):
        return st["dM_proxy"]["counting"]["dM_percent_of_host_magnitude"]

    # ---- CrO2
    moved = [x for x, s in cr.items() if "framework_changed" in s["flags"]]
    add("CrO2", "rutile framework retained in relaxation to x = 0.5", f"framework_changed at x = {moved}",
        "rutile retained", not moved, "5.3.1")
    add("CrO2", "no flags at x = 0.1", cr[0.1]["flags"], "near-perfect electrochemical reversibility",
        not cr[0.1]["flags"], "5.3.2")
    late = sorted({f for x, s in cr.items() if 0.3 <= x <= 0.5 for f in s["flags"]})
    add("CrO2", "flagged by x = 0.3-0.5", late, "poor reversibility from x = 0.3", bool(late), "5.3.2")
    add("CrO2", "dM per 0.1 Li (%)", counting(cr[0.1]), -20, near(counting(cr[0.1]), -20), "5.4",
        "thesis: -20 +/- 2 measured, -25 from its own counting model")
    add("CrO2", "dM at x = 0.5 (%)", counting(cr[0.5]), -70, near(counting(cr[0.5]), -70), "5.3.1",
        "counting value; outside the stated validity of the counting model (x < 0.2); "
        "the net moment reverses in the model")
    v = [s["step_voltage_V"] for s in cr.values()]
    add("CrO2", "step voltages inside 0.9-4.5 V", v, [0.9, 4.5], all(0.9 <= u <= 4.5 for u in v), "5.2")
    # ---- Fe3O4
    first = min((x for x, s in fe.items() if set(s["flags"]) & set(mg.FRAMEWORK_FLAGS)), default=None)
    add("Fe3O4", "framework flag raised by x = 2", f"first raised at x = {first}",
        "8a Fe moves to 16c, rock-salt-like", first is not None and first <= 2.0, "4.3.3")
    vals = []
    for x in (0.5, 1.0, 2.0):
        val = fe[x]["dM_proxy"]["dM_proxy_percent"]
        vals += val if isinstance(val, list) else [val]
    add("Fe3O4", "dM is zero or negative at every x", vals, "moment falls or stays flat",
        all(u is not None and u <= 0 for u in vals), "4.3.4")
    # Magnitudes are reported, not gated: the proxy is an equilibrium statement
    # with no transformed fraction, and the thesis calls the mechanism unclear
    # (unreacted cores, hematite impurity). See CALIBRATION_LOG.md, 2026-12-06.
    for x, target, note in ((0.5, 0, "thesis: negligible change in Ms up to x ~ 1 (nanoparticles)"),
                            (1.0, 0, "thesis: negligible change in Ms up to x ~ 1 (nanoparticles)"),
                            (2.0, [-75, -53.4], "thesis gives -53.4%, -70.8% and 'up to 75%' near x = 2")):
        checks.append({"system": "Fe3O4", "check": f"dM at x = {x:g} (%)",
                       "computed": fe[x]["dM_proxy"]["dM_proxy_percent"], "thesis": target,
                       "status": "documented_limit", "ref": "4.3.2, 4.3.4, 4.7", "note": note})
    v = [s["step_voltage_V"] for s in fe.values() if "step_voltage_V" in s]
    add("Fe3O4", f"step voltages inside 1.0-3.0 V (+/- {tol_v} V)", v, [1.0, 3.0],
        all(1.0 - tol_v <= u <= 3.0 + tol_v for u in v), "4.6")
    # ---- kinetics
    kin = prim.get("kinetics")
    lim = th["kinetics"]["max_barrier_eV"]
    for name, ref, expect in (("CrO2", "5.3.3, 5.3.5", "kinetically limited: rate and temperature dependent"),
                              ("Fe3O4", "4.3.1, 4.5", "kinetically limited: dense film lithiates at the surface only")):
        k = (kin or {}).get(name)
        if not k or "percolation_barrier_eV" not in k:
            add(name, "Li migration barrier computed", None if not k else k.get("error"), expect,
                None if not k else False, ref)
        else:
            add(name, "Li migration barrier computed", k["percolation_barrier_eV"], expect,
                "kinetics_incomplete" not in k.get("flags", []), ref,
                f"reported against the {lim} eV limit; the thesis gives no barrier to compare with; "
                f"{k.get('n_hop_classes_not_converged', 0)} hop class(es) not converged")
    return checks


def finalize(report: dict, mp_complete: bool) -> int:
    """Fill in the calibration status blocks, write the report, return the exit code."""
    prim = report["results"][PRIMARY]
    report["thresholds"] = thresholds()
    report["config_hash"] = calibration_config_hash(report["thresholds"])
    apply_magnetism(report)
    checks = thesis_boundary_checks(report)
    statuses = {c["status"] for c in checks}
    report["calibration_step_2_thesis_boundaries"] = {
        "status": "fail" if "fail" in statuses else "incomplete" if "not_run" in statuses else "pass",
        "checks": checks,
    }
    step1_view = {c: {k: v for k, v in blk.items()
                      if k not in ("negative_controls", "reference_hosts", "kinetics")}
                  for c, blk in report["results"].items()}
    failures = collect_failures(step1_view)
    status = "fail" if failures else ("pass" if mp_complete else "incomplete")
    report["calibration_step_1_host_structures"] = {
        "status": status,
        "failures": failures,
        "warnings": collect_warnings(report["results"]),
        "not_run": [] if mp_complete else ["MP DFT lattice gate (MP_API_KEY not set)"],
    }
    controls = prim["negative_controls"]
    report["calibration_step_3_negative_controls"] = {
        "status": "pass" if all(c["pass"] for c in controls.values()) else "fail",
        "caught_by": {n: c["caught_by"] for n, c in controls.items()},
        "non_converged_states": collect_failures(controls),
    }
    refs = prim.get("reference_hosts")
    report["calibration_step_4_reference_hosts"] = {"status": "not_run"} if refs is None else {
        "status": "pass" if all(r["pass"] for r in refs.values()) else "fail",
        "checks": [{"host": n, **c} for n, r in refs.items() for c in r["checks"]],
    }
    ok = all(report[k]["status"] == "pass" for k in (
        "calibration_step_1_host_structures", "calibration_step_2_thesis_boundaries",
        "calibration_step_3_negative_controls", "calibration_step_4_reference_hosts"))
    report["calibration_passed"] = bool(ok)
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {OUT}", file=sys.stderr)
    return 0 if ok else 1


def update_reference_hosts() -> int:
    """Recompute only calibration step 4 and merge it into the existing report."""
    th = thresholds()
    ion = working_ion(th)
    report = json.loads(OUT.read_text())
    device = rx.default_device()
    calc = rx.get_calculator(PRIMARY, device)
    _, li_rec = rx.relax(to_atoms(metal_bcc(ion["symbol"], ion["bcc_a"])), calc,
                           th["relax"]["fmax"], th["relax"]["max_steps"])
    report["results"][PRIMARY]["reference_hosts"] = run_reference_hosts(
        calc, li_rec["energy_eV"] / li_rec["n_atoms"], th, PRIMARY)
    report["thresholds"] = th
    report["reference_hosts_updated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    mp_complete = not report["calibration_step_1_host_structures"]["not_run"]
    return finalize(report, mp_complete)


def main() -> int:
    warnings.filterwarnings("ignore")
    if "--only-reference-hosts" in sys.argv:
        return update_reference_hosts()
    if "--only-transformed" in sys.argv:
        return update_transformed()
    if "--only-kinetics" in sys.argv:
        return update_kinetics()
    if "--only-magnetism" in sys.argv:      # pure post-processing of the existing report
        report = json.loads(OUT.read_text())
        return finalize(report, not report["calibration_step_1_host_structures"]["not_run"])
    th = thresholds()
    targets = load_yaml("benchmarks/targets.yaml")
    thesis = load_yaml("benchmarks/thesis_targets.yaml")
    device = rx.default_device()
    mp_ref = fetch_mp_reference(targets)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": device,
        "working_ion": working_ion(th)["symbol"],
        "versions": {p: version(p) for p in ("mattersim", "chgnet", "pymatgen", "ase", "torch")},
        "checkpoints": {c: rx.checkpoint_name(c, device) for c in CALCULATORS},
        "thresholds": th,
        "structure_source": "built from experimental space group + Wyckoff positions "
                            "(benchmarks/targets.yaml)",
        "materials_project": {
            "api_key_present": bool(os.environ.get("MP_API_KEY")),
            "hosts": mp_ref if mp_ref is not None else {
                n: {"mp_id_candidate": targets[n]["mp_id_candidate"], "verified": False}
                for n in targets},
            "dft_data": "fetched" if mp_ref is not None else "not_fetched",
        },
        "thesis_targets": fill_no_target(thesis),
        "results": {},
    }

    ion = working_ion(th)
    for cname in CALCULATORS:
        calc = rx.get_calculator(cname, device)
        _, li_rec = rx.relax(to_atoms(metal_bcc(ion["symbol"], ion["bcc_a"])), calc,
                           th["relax"]["fmax"], th["relax"]["max_steps"])
        e_li = li_rec["energy_eV"] / li_rec["n_atoms"]
        block = {"li_bcc_reference": {"energy_eV_per_atom": round(e_li, 5),
                                      "a_A": li_rec["abc_A"][0],
                                      "converged": li_rec["converged"]}}
        primary = cname == PRIMARY
        pds = {}
        if primary:
            block["phase_diagrams"] = {}
            for els in sorted({chemsys(n, th) for n in HOST_METAL}):
                print(f"[{cname}] hull {'-'.join(els)} ...", file=sys.stderr, flush=True)
                pds[els], block["phase_diagrams"]["-".join(els)] = build_phase_diagram(
                    list(els), calc, th)
        for name in targets:
            print(f"[{cname}] {name} ...", file=sys.stderr, flush=True)
            block[name] = run_host(name, calc, e_li, th, (mp_ref or {}).get(name),
                                   primary, pds.get(chemsys(name, th)))
        if primary:
            for name, t in targets.items():
                if "transformed_arrangement" in t:
                    print(f"[{cname}] transformed arrangement {name} ...", file=sys.stderr, flush=True)
                    sweep = block[name]["composition_sweep"]
                    n_fu = round(sweep["states"][0]["n_li"] / sweep["states"][0]["x_per_formula_unit"])
                    apply_transformed_arrangement(sweep, t, n_fu, calc, th)
                    if "layered_arrangement" in t:
                        apply_layered_arrangement(sweep, t["layered_arrangement"], n_fu, calc, th)
            block["negative_controls"] = {}
            for name in load_yaml("benchmarks/controls.yaml"):
                print(f"[{cname}] control {name} ...", file=sys.stderr, flush=True)
                conv, t = build_control(name)
                unit_atoms, _ = rx.relax_host(to_atoms(conv), calc,
                                              th["relax"]["fmax"], th["relax"]["max_steps"])
                sweep = insertion_sweep(
                    unit_atoms, t["supercell"], t["atoms_per_formula_unit"],
                    {int(k): v for k, v in t["record_at"].items()}, calc, e_li, th,
                    pds.get(chemsys(name, th)))
                if "transformed_arrangement" in t:
                    apply_transformed_arrangement(
                        sweep, t, len(unit_atoms) * int(np.prod(t["supercell"]))
                        // t["atoms_per_formula_unit"], calc, th)
                mark_caught(sweep)
                block["negative_controls"][name] = sweep
            block["reference_hosts"] = run_reference_hosts(calc, e_li, th, cname)
            block["kinetics"] = run_kinetics(calc, th, cname)
        report["results"][cname] = block
        del calc

    return finalize(report, mp_ref is not None)


if __name__ == "__main__":
    sys.exit(main())
