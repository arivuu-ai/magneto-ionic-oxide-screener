"""CPU-only unit tests: no model weights, no network."""
import numpy as np
import pytest
from ase import Atoms
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from screener.lithiate import insert_li, interstitial_sites
from screener.stability import host_displacement, insertion_voltage, strain_percent
from screener.structures import build_host


def test_fe3o4_structure():
    s = build_host("Fe3O4")
    assert s.composition.reduced_formula == "Fe3O4"
    assert len(s) == 56
    assert SpacegroupAnalyzer(s).get_space_group_number() == 227
    d = s.distance_matrix[np.triu_indices(len(s), 1)]
    assert 1.85 < d.min() < 1.95  # tetrahedral Fe-O


def test_cro2_structure():
    s = build_host("CrO2")
    assert s.composition.reduced_formula == "CrO2"
    assert len(s) == 6
    assert SpacegroupAnalyzer(s).get_space_group_number() == 136
    d = s.distance_matrix[np.triu_indices(len(s), 1)]
    assert 1.85 < d.min() < 1.95  # Cr-O


def test_fe3o4_interstitials_include_16c():
    prim = build_host("Fe3O4").get_primitive_structure()
    sites = interstitial_sites(prim)
    assert sites, "no candidate sites"
    # The empty octahedral 16c site has six O neighbours at ~2.1 A.
    assert any(2.0 < s["d_li_o_A"] < 2.2 for s in sites)
    for s in sites:
        assert s["d_li_o_A"] >= 1.5 and s["d_li_m_A"] >= 1.7


def test_cro2_interstitials_exist_and_insert():
    host = build_host("CrO2")
    sites = interstitial_sites(host)
    assert sites
    lith = insert_li(host, sites[0]["frac_coords"])
    assert len(lith) == len(host) + 1
    assert lith[-1].specie.symbol == "Li"
    assert [sp.symbol for sp in lith.species[:-1]] == [sp.symbol for sp in host.species]


def test_strain_percent():
    host = {"volume_A3": 100.0, "abc_A": [4.0, 5.0, 5.0]}
    lith = {"volume_A3": 108.0, "abc_A": [4.2, 5.0, 4.9]}
    out = strain_percent(host, lith)
    assert out["delta_V_percent"] == pytest.approx(8.0)
    assert out["axis_strain_percent"] == pytest.approx([5.0, 0.0, -2.0])
    assert out["max_abs_axis_strain_percent"] == pytest.approx(5.0)


def test_insertion_voltage_sign():
    # Lithiated cell 3 eV lower than host + Li metal -> +3 V.
    assert insertion_voltage(-10.0, -15.0, -2.0, 1) == pytest.approx(3.0)
    assert insertion_voltage(-10.0, -11.0, -2.0, 1) == pytest.approx(-1.0)


def test_host_displacement_removes_drift_and_wraps():
    host = Atoms("FeO2", positions=[[0.1, 0, 0], [2, 0, 0], [0, 2, 0]], cell=[4, 4, 4], pbc=True)
    lith = host.copy()
    lith.positions += [0.3, 0.3, 0.3]          # rigid drift: no real displacement
    lith.positions[0] += [-0.6, 0, 0]          # Fe moves 0.6 A and crosses the boundary
    lith.wrap()
    lith += Atoms("Li", positions=[[2, 2, 2]])
    out = host_displacement(host, lith)
    assert out["max_host_cation_displacement_A"] == pytest.approx(0.4, abs=1e-3)
    assert out["max_host_anion_displacement_A"] == pytest.approx(0.2, abs=1e-3)


def test_controls_build():
    from screener.structures import build_control

    nio, t = build_control("NiO")
    assert nio.composition.reduced_formula == "NiO" and len(nio) == 8
    fe2o3, t = build_control("Fe2O3")
    assert fe2o3.composition.reduced_formula == "Fe2O3" and len(fe2o3) == 30
    d = fe2o3.distance_matrix[np.triu_indices(len(fe2o3), 1)]
    assert 1.9 < d.min() < 2.0  # shortest Fe-O in hematite


def test_hull_distance_and_flags():
    from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
    from pymatgen.core import Composition

    from screener.config import thresholds
    from screener.stability import flags_for, hull_distance

    pd = PhaseDiagram([PDEntry(Composition("Li"), 0.0), PDEntry(Composition("O2"), 0.0),
                       PDEntry(Composition("Ni"), 0.0), PDEntry(Composition("NiO"), -2.0),
                       PDEntry(Composition("Li2O"), -6.0)])
    # 2 Li + NiO -> Li2O + Ni is downhill by 4 eV: Li2NiO at the NiO + 2 Li energy
    # sits 4 eV / 4 atoms above the hull.
    h = hull_distance(pd, "Li2NiO", -2.0)
    assert h["e_above_hull_eV_per_atom"] == pytest.approx(1.0)
    assert h["decomposes_to"] == ["Li2O", "Ni"]

    th = thresholds()
    state = {**h, "max_host_cation_displacement_A": 1.4, "delta_V_percent": 9.0,
             "step_voltage_V": -0.2}
    assert flags_for(state, th) == ["framework_changed", "conversion_likely",
                                    "strain_caution", "voltage_not_positive"]
    assert flags_for({"max_host_cation_displacement_A": 0.1, "delta_V_percent": 2.0,
                      "step_voltage_V": 3.0, "e_above_hull_eV_per_atom": 0.01}, th) == []


def test_mp2020_correction_puts_nio_on_one_scale():
    from pymatgen.core import Lattice, Structure

    from screener.stability import mp2020_corrected_energy

    nio = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.177), ["Ni", "O"],
                                    [[0, 0, 0], [0.5, 0.5, 0.5]])
    # 4 Ni x (-2.541) GGA/GGA+U mixing + 4 O x (-0.687) oxide
    assert abs(mp2020_corrected_energy(nio, 0.0) - (4 * -2.541 + 4 * -0.687)) < 1e-6
    ni = Structure(Lattice.cubic(3.52), ["Ni"], [[0, 0, 0]])
    assert mp2020_corrected_energy(ni, -5.0) == -5.0


def test_reference_hosts_build_with_sensible_bonds():
    from screener.structures import build_reference

    lco, _ = build_reference("LiCoO2")
    assert lco.composition.reduced_formula == "LiCoO2" and len(lco) == 12
    co = next(i for i, s in enumerate(lco.species) if s.symbol == "Co")
    li = next(i for i, s in enumerate(lco.species) if s.symbol == "Li")
    d_co = min(n.nn_distance for n in lco.get_neighbors(lco[co], 3.0) if n.specie.symbol == "O")
    d_li = min(n.nn_distance for n in lco.get_neighbors(lco[li], 3.0) if n.specie.symbol == "O")
    assert 1.85 < d_co < 2.0 and 2.0 < d_li < 2.2
    lmo, _ = build_reference("LiMn2O4")
    assert lmo.composition.reduced_formula == "LiMn2O4" and len(lmo) == 14


def test_dm_proxy_reproduces_thesis_models():
    from screener import magnetism as mg

    models = mg.magnetic_models()
    assert mg.host_moment(models["Fe3O4"]) == 4.0 and mg.host_moment(models["CrO2"]) == 2.0
    assert mg.dm_per_li(models["CrO2"]) == -5.0      # thesis 5.3.4
    assert mg.dm_per_li(models["Fe3O4"]) == -1.0     # thesis 4.4, "4 - x"
    cr = mg.dm_proxy(models["CrO2"], 0.1, [])
    assert cr["dM_proxy_percent"] == -25.0           # thesis model: -25% per 0.1 Li
    fe = mg.dm_proxy(models["Fe3O4"], 1.0, ["framework_changed"])
    assert fe["dM_proxy_percent"] == -100.0 and fe["rule_applied"] == "framework rule"
    fav = mg.dm_proxy(models["Fe3O4"], 0.5, ["framework_change_favoured"])
    assert fav["dM_proxy_percent"] == [-12.5, -100.0]
    assert "beyond_counting_model" in mg.dm_proxy(models["Fe3O4"], 2.0, [])["flags"]


def test_ordering_temperature_lookup_never_guesses():
    from screener import magnetism as mg

    assert mg.ordering_temperature("CrO2")["ordered_at_room_temperature"] is True
    assert mg.ordering_temperature("CoO")["ordered_at_room_temperature"] is False
    assert mg.ordering_temperature("Xx2O3")["flags"] == ["Tc_unknown"]


def test_reduced_site_assignment_flags_smeared_changes():
    from screener.magnetism import assign_reduced_sites

    sym = ["Fe", "Fe", "Fe", "O"]
    assert assign_reduced_sites([4.3, 4.3, 4.3, 0.3], [3.8, 4.3, 4.28, 0.2], sym, 1) \
        == {"sites": [0], "species": ["Fe"], "changes_muB": [0.5],
            "next_largest_change_muB": 0.02, "resolved": True}
    assert assign_reduced_sites([2.5, 2.5, 2.5, 0.1], [2.7, 2.7, 2.7, 0.1], sym, 1)["resolved"] is False


def test_percolation_finds_axis_bottlenecks():
    from screener.kinetics import percolation_barriers

    # One site per cell: a short hop along c (0.2 eV) and a long hop along a (0.9 eV).
    edges = [{"i": 0, "j": 0, "offset": (0, 0, 1), "length_A": 1.5},
             {"i": 0, "j": 0, "offset": (0, 0, -1), "length_A": 1.5},
             {"i": 0, "j": 0, "offset": (1, 0, 0), "length_A": 3.2},
             {"i": 0, "j": 0, "offset": (-1, 0, 0), "length_A": 3.2}]
    assert percolation_barriers(1, edges, {1.5: 0.2, 3.2: 0.9}) == {"a": 0.9, "b": None, "c": 0.2}
    # Two sites: a hop inside the cell alone does not percolate; it needs the hop across the boundary.
    edges = [{"i": 0, "j": 1, "offset": (0, 0, 0), "length_A": 1.0},
             {"i": 1, "j": 0, "offset": (0, 0, 0), "length_A": 1.0},
             {"i": 1, "j": 0, "offset": (0, 0, 1), "length_A": 2.0},
             {"i": 0, "j": 1, "offset": (0, 0, -1), "length_A": 2.0}]
    assert percolation_barriers(2, edges, {1.0: 0.1, 2.0: 0.5}) == {"a": None, "b": None, "c": 0.5}
    assert percolation_barriers(2, edges, {1.0: 0.1, 2.0: None}) == {"a": None, "b": None, "c": None}


def test_equivalent_sites_and_supercell_for_rutile():
    from screener.kinetics import equivalent_sites, site_network, supercell_for
    from screener.structures import build_host

    host = build_host("CrO2")
    assert supercell_for(host.lattice.abc, 8.0) == [2, 2, 3]
    sites, sg, ops = equivalent_sites(host, [0.5, 0.004, 0.01])   # slightly off the ideal 4c site
    assert sg == "P4_2/mnm" and len(sites) == 4          # 4c channel sites
    edges = site_network(host, sites, 4.6, ops)
    assert min(e["length_A"] for e in edges) == round(host.lattice.c / 2, 2)   # along the c channel
    # symmetry-related hops share a class; hops through an intermediate site are dropped
    assert len({e["class"] for e in edges}) == 5
    assert not any(abs(abs(e["dfrac"][2]) - 1.0) < 0.05 and np.linalg.norm(e["dfrac"][:2]) < 0.05
                   for e in edges)


def test_site_snapping_finds_16c_in_spinel_and_keeps_rutile_sites_apart():
    from screener.kinetics import equivalent_sites, site_network
    from screener.structures import build_host
    fe = build_host("Fe3O4")
    # relaxed Li positions seen in calibration runs, 0.6-0.8 A off the ideal 16c site
    for frac in ([0.9767, 0.3122, 0.2218], [0.6981, 0.2027, 0.4386], [0.05, 0.7042, 0.8105]):
        sites, _, ops = equivalent_sites(fe, frac, tol=0.8)
        assert len(sites) == 16
        edges = site_network(fe, sites, 4.5, ops)
        assert {e["class"][0] for e in edges} == {2.97}
        assert sum(1 for e in edges if e["i"] == 0) == 6
    # rutile channel sites are 1.5 A apart: the wide snap must not merge them into the point between
    cr = build_host("CrO2")
    sites, _, _ = equivalent_sites(cr, [0.9993, 0.4987, 0.0], tol=0.8)
    assert len(sites) == 4 and abs(sites[0][2] % 0.5) < 0.01


def test_largest_ascent_counts_climb_out_of_a_dip():
    from screener.kinetics import _largest_ascent
    assert _largest_ascent([0.0, 0.1, 0.3, 0.1, 0.0]) == pytest.approx(0.3)
    assert _largest_ascent([0.0, -0.19, -0.01, 0.16, 0.16]) == pytest.approx(0.35)


# ---------------------------------------------------------------- screening loop ----

def _doc(**kw):
    base = {"mp_id": "mp-1", "formula": "Fe3O4", "nsites": 14, "e_above_hull_eV_per_atom": 0.01,
            "spacegroup": "Fd-3m", "elements": ["Fe", "O"], "possible_species": ["Fe2+", "Fe3+", "O2-"],
            "theoretical": False, "mp_ordering": "FiM"}
    return {**base, **kw}


def test_stage0_filter_on_mocked_records():
    from screener.config import thresholds
    from screener.fetch import stage0_check
    th = thresholds()
    assert stage0_check(_doc(), th)["pass"]
    assert stage0_check(_doc(), th)["redox_active"] == {"Fe": [2, 3]}
    # Fe2+ only: nothing left to reduce
    r = stage0_check(_doc(formula="FeO", possible_species=["Fe2+", "O2-"]), th)
    assert not r["pass"] and "redox" in r["reasons"][0]
    assert not stage0_check(_doc(elements=["Fe", "Li", "O"]), th)["pass"]
    assert not stage0_check(_doc(elements=["Fe", "O", "U"]), th)["pass"]
    assert not stage0_check(_doc(nsites=41), th)["pass"]
    assert stage0_check(_doc(e_above_hull_eV_per_atom=0.08), th)["reasons"] == ["host above hull limit"]
    assert not stage0_check(_doc(elements=["Mg", "O"], possible_species=["Mg2+", "O2-"]), th)["pass"]


def test_candidate_selection_order_and_hull_waiver():
    from screener.config import thresholds
    from screener.fetch import select_candidates
    th = thresholds()
    th["screen"]["always_include"], th["screen"]["always_include_chemsys"] = ["CuFe2O4"], []
    docs = [
        _doc(mp_id="mp-9", formula="Fe2CuO4", elements=["Cu", "Fe", "O"], e_above_hull_eV_per_atom=0.08,
             possible_species=["Cu2+", "Fe3+", "O2-"], named="CuFe2O4"),
        _doc(mp_id="mp-3", formula="AFeO3", elements=["A", "Fe", "O"], possible_species=["Fe3+", "O2-"],
             theoretical=True),
        _doc(mp_id="mp-2"),
        _doc(mp_id="mp-4", formula="FeO", possible_species=["Fe2+", "O2-"]),
    ]
    sel, rej = select_candidates(docs, th, 10, has_tc=lambda d: d["mp_id"] == "mp-2")
    assert [d["mp_id"] for d in sel] == ["mp-9", "mp-2", "mp-3"]
    assert sel[0]["hull_filter_waived"] and not sel[1]["hull_filter_waived"]
    assert [r["mp_id"] for r in rej] == ["mp-9", "mp-4"]
    assert len(select_candidates(docs, th, 1)[0]) == 1


def test_redox_count_and_supercell_choice():
    from screener.config import thresholds
    from screener.pipeline import choose_supercell, redox_ion_count
    from screener.structures import build_host
    th = thresholds()
    fe = build_host("Fe3O4").get_primitive_structure()
    assert redox_ion_count(fe, {"Fe": [2, 3]}, th) == 4          # 2 Fe3+ per formula unit, 2 f.u.
    cr = build_host("CrO2")
    assert redox_ion_count(cr, {"Cr": [4]}, th) == 2
    m = choose_supercell(cr, 2, th)
    assert all(L * f >= th["screen"]["min_cell_edge_A"] for L, f in zip(cr.lattice.abc, m))
    assert (2 * m[0] * m[1] * m[2]) % 8 == 0
    assert int(np.prod(choose_supercell(fe, 4, th))) == 2      # 8 redox ions: x = 0.125 is one Li


def test_ranking_gates_before_metrics():
    from screener.rank import rank

    def host(mp_id, flags, dm, dv, later=()):
        st = {"x_per_redox_ion": 0.25, "n_li": 1, "flags": list(flags), "delta_V_percent": dv,
              "e_above_hull_eV_per_atom": 0.01,
              "dM_proxy": None if dm is None else {"dM_proxy_percent": dm}}
        st2 = {"x_per_redox_ion": 0.5, "n_li": 2, "flags": list(later), "delta_V_percent": dv}
        return {"mp_id": mp_id, "formula": mp_id, "states": [st, st2]}

    rows = rank([
        host("big_dm_but_converts", ["conversion_likely"], -80.0, 1.0),
        host("clean_small", [], -10.0, 2.0),
        host("clean_large", [], -40.0, 2.0, later=["strain_fail"]),
        host("soft_flag", ["strain_caution"], -90.0, 9.0),
        host("no_tc", ["Tc_unknown"], [-20.0, -100.0], 1.0),
        {"mp_id": "failed", "formula": "failed", "error": "host relaxation not converged", "states": []},
    ])
    assert [r["mp_id"] for r in rows[:4]] == ["clean_large", "clean_small", "no_tc", "soft_flag"]
    assert {r["mp_id"] for r in rows[4:]} == {"big_dm_but_converts", "failed"}
    assert rows[0]["x_max_clean"] == 0.25 and rows[1]["x_max_clean"] == 0.5
    assert rows[2]["metric"] == 20.0          # the conservative end of a range
    no_hull = host("no_hull", [], -10.0, 2.0)
    del no_hull["states"][0]["e_above_hull_eV_per_atom"]
    assert rank([no_hull])[0]["gate_reasons"] == ["conversion_not_tested"]


def test_screen_refuses_without_matching_calibration(tmp_path, monkeypatch):
    import json
    from screener import run
    from screener.config import calibration_config_hash, thresholds
    th = thresholds()
    bench = tmp_path / "thesis_validation.json"
    monkeypatch.setattr(run, "BENCH", bench)
    assert not run.calibration_status(th)[0]
    bench.write_text(json.dumps({"calibration_passed": True, "config_hash": "stale", "working_ion": "Li"}))
    assert not run.calibration_status(th)[0]
    bench.write_text(json.dumps({"calibration_passed": True, "working_ion": "Li",
                                 "config_hash": calibration_config_hash(th)}))
    assert run.calibration_status(th)[0]
    th2 = thresholds()
    th2["stage0"]["max_sites"] = 10            # screening-only setting: calibration stays valid
    assert run.calibration_status(th2)[0]
    th2["strain"]["dv_pass"] = 9.0             # calibration setting: it does not
    assert not run.calibration_status(th2)[0]


def test_curated_lookup_ignores_formula_spelling():
    from screener import magnetism as mg
    assert mg.ordering_temperature("Fe2CoO4", 300.0, "Fd-3m")["temperature_K"] == 793
    assert mg.ordering_temperature("Fe2CoO4", 300.0, "Imma")["flags"] == ["Tc_unknown"]
    assert mg.magnetic_model_for("Mg(FeO2)2") is not None
    dm = mg.dm_proxy(mg.magnetic_model_for("Mg(FeO2)2"), 0.5, [])
    assert dm["dM_proxy_percent"] is None and "compensated_host" in dm["flags"]
