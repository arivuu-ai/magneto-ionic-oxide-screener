"""Working-ion migration barriers by climbing-image NEB.

Ranking-grade only: universal potentials soften the energy surface, so
barriers skew low. Barriers are for a single ion in the otherwise empty host
(dilute limit), with the supercell held fixed.

Method: the lowest-energy interstitial site is found, its symmetry-equivalent
copies give the site network, hops are grouped by length, one NEB is run per
distinct hop length, and the lowest barrier that lets the ion percolate is
found for each lattice axis. Hops related by a symmetry operation of the host
are treated as equivalent; hops that pass through another site are skipped.
"""
from __future__ import annotations

import numpy as np
from ase.optimize import FIRE
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from .config import working_ion
from .lithiate import interstitial_sites

to_atoms = AseAtomsAdaptor.get_atoms
to_structure = AseAtomsAdaptor.get_structure


def supercell_for(lattice_abc, min_separation: float) -> list[int]:
    """Smallest diagonal supercell with every cell edge >= min_separation."""
    return [max(1, int(np.ceil(min_separation / L - 1e-9))) for L in lattice_abc]


def equivalent_sites(host: Structure, frac, symprec: float = 0.1, tol: float = 0.8,
                     symmetry_reference: Structure | None = None):
    """Symmetry-equivalent copies of a fractional position in the host cell.

    Operations are taken from `symmetry_reference` when given (the ideal
    structure in the same cell setting): a relaxed host with charge order or
    small distortions can lose its symmetry in the analysis while the site
    network is still that of the ideal framework.
    Returns (sites, space group symbol, operations).
    """
    sga = SpacegroupAnalyzer(symmetry_reference or host, symprec=symprec)
    ops = sga.get_symmetry_operations(cartesian=False)
    # Snap the position onto its ideal site: average over the operations that
    # map it (nearly) onto itself, so symmetry-related hops come out identical.
    frac = np.asarray(frac, dtype=float)
    cart_norm = lambda d: float(np.linalg.norm(host.lattice.get_cartesian_coords(d)))

    def centre(point, radius):
        shifts = []
        for op in ops:
            d = op.operate(point) - point
            d -= np.round(d)
            if cart_norm(d) < radius:
                shifts.append(d)
        return np.mean(shifts, axis=0)

    def orbit(point):
        sites: list[np.ndarray] = []
        for op in ops:
            p = np.mod(op.operate(point), 1.0)
            if all(cart_norm((p - q) - np.round(p - q)) >= 0.25 for q in sites):
                sites.append(p)
        return sites

    # Snap with the narrow radius first. A point up to tol from a symmetric
    # site has that site's images up to 2*tol away, so the wider average is
    # also tried, but kept only if it stays within tol and gives a smaller
    # orbit (otherwise it has merged two neighbouring sites into the point
    # between them, as it would for the rutile channel sites 1.5 A apart).
    # The wide average can pick up a few images that belong to a neighbouring
    # site, so it is followed by a narrow one from the new point.
    sites = orbit(frac + centre(frac, tol))
    wide = frac + centre(frac, 2 * tol)
    wide = wide + centre(wide, tol)
    if cart_norm(wide - frac) <= tol:
        alt = orbit(wide)
        if len(alt) < len(sites):
            sites = alt
    return np.array(sites), sga.get_space_group_symbol(), ops


def _hop_class(dfrac, length: float, ops) -> tuple:
    """Label shared by symmetry-related hops: length plus the canonical rotated displacement."""
    if not ops:
        return (round(length, 2),)
    images = [tuple(float(v) for v in np.abs(np.round(op.rotation_matrix @ dfrac, 2)) + 0.0)
              for op in ops]
    return (round(length, 2), *min(images))


def site_network(host: Structure, sites: np.ndarray, max_hop: float, ops=None,
                 pass_through: float = 0.5) -> list[dict]:
    """Elementary hops between sites (including periodic images) no longer than max_hop.

    A hop whose straight line passes within `pass_through` A of another site
    is a sequence of shorter hops and is left out.
    """
    lat, edges = host.lattice, []
    cart = lat.get_cartesian_coords
    span = [int(np.ceil(max_hop / L)) + 1 for L in lat.abc]
    offsets = [(a, b, c) for a in range(-span[0], span[0] + 1)
               for b in range(-span[1], span[1] + 1) for c in range(-span[2], span[2] + 1)]
    for i, p in enumerate(sites):
        for j, q in enumerate(sites):
            for off in offsets:
                if i == j and off == (0, 0, 0):
                    continue
                dfrac = q + np.array(off) - p
                d = float(np.linalg.norm(cart(dfrac)))
                if d <= max_hop:
                    edges.append({"i": i, "j": j, "offset": off, "length_A": round(d, 2),
                                  "dfrac": dfrac, "class": _hop_class(dfrac, d, ops)})
    # drop hops that run through an intermediate site
    points = [(k, np.array(off)) for k in range(len(sites)) for off in offsets]
    keep = []
    for e in edges:
        a, v = cart(sites[e["i"]]), cart(e["dfrac"])
        through = False
        for k, off in points:
            w = cart(sites[k] + off) - a
            t = float(w @ v) / float(v @ v)
            if 0.1 < t < 0.9 and np.linalg.norm(w - t * v) < pass_through:
                through = True
                break
        if not through:
            keep.append(e)
    return keep


def percolation_barriers(n_sites: int, edges: list[dict], barrier_by_length: dict,
                         key: str = "length_A") -> dict:
    """Lowest barrier at which the hop network percolates along each lattice axis.

    Edges are switched on in order of barrier. The network percolates along an
    axis once it contains a closed loop whose periodic-image offsets do not
    cancel along that axis.
    """
    out = {"a": None, "b": None, "c": None}
    for b in sorted({v for v in barrier_by_length.values() if v is not None}):
        live = [e for e in edges if barrier_by_length.get(e[key]) is not None
                and barrier_by_length[e[key]] <= b + 1e-12]
        adj: dict[int, list] = {i: [] for i in range(n_sites)}
        for e in live:
            adj[e["i"]].append((e["j"], np.array(e["offset"])))
        winding = np.zeros(3, dtype=bool)
        seen: dict[int, np.ndarray] = {}
        for start in range(n_sites):
            if start in seen:
                continue
            seen[start] = np.zeros(3, dtype=int)
            stack = [start]
            while stack:
                u = stack.pop()
                for v, off in adj[u]:
                    pos = seen[u] + off
                    if v not in seen:
                        seen[v] = pos
                        stack.append(v)
                    else:
                        winding |= (pos - seen[v]) != 0
        for k, axis in enumerate("abc"):
            if winding[k] and out[axis] is None:
                out[axis] = round(float(b), 4)
    return out


def relax_positions(atoms, calc, fmax: float, max_steps: int):
    """Relax atomic positions with the cell held fixed. Returns (atoms, energy, converged)."""
    atoms = atoms.copy()
    atoms.calc = calc
    opt = FIRE(atoms, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)
    energy = float(atoms.get_potential_energy())
    converged = bool(np.linalg.norm(atoms.get_forces(), axis=1).max() <= fmax)
    atoms.calc = None
    return atoms, energy, converged


def _largest_ascent(energies) -> float:
    """Largest climb from any point on the path to a later, higher one.

    Equal to (highest image - start) when the start is the lowest point; when
    an image along the path lies below the start, the climb out of it counts.
    """
    low, best = energies[0], 0.0
    for e in energies:
        low = min(low, e)
        best = max(best, e - low)
    return best


def neb_barrier(initial, final, calc, n_images: int, fmax: float, max_steps: int) -> dict:
    """NEB between two relaxed end points (same atom order, same cell).

    Two stages: a plain band first, then the climbing image. Switching the
    climbing image on from the start can throw an image off a nearly flat
    path. If only the plain band converges, its barrier is kept and marked
    `climbing_image: false` (a slight underestimate of the saddle).
    """
    from ase.mep import NEB

    images = [initial.copy() for _ in range(n_images + 1)] + [final.copy()]
    for im in images:
        im.calc = calc
    neb = NEB(images, climb=False, allow_shared_calculator=True, method="improvedtangent")
    neb.interpolate(method="idpp", mic=True)

    def run():
        opt = FIRE(neb, logfile=None)
        opt.run(fmax=fmax, steps=max_steps)
        ok = bool(np.linalg.norm(neb.get_forces().reshape(-1, 3), axis=1).max() <= fmax)
        return ok, int(opt.nsteps), [float(im.get_potential_energy()) for im in images]

    ok_plain, steps_plain, e_plain = run()
    climbed, steps_climb, energies = False, 0, e_plain
    if ok_plain:
        neb.climb = True
        ok_climb, steps_climb, e_climb = run()
        if ok_climb:
            climbed, energies = True, e_climb
    for im in images:
        im.calc = None
    e0 = energies[0]
    return {
        "converged": ok_plain,
        "climbing_image": climbed,
        "n_images": n_images,
        "steps": steps_plain + steps_climb,
        "barrier_eV": round(_largest_ascent(energies), 4),
        "reverse_barrier_eV": round(_largest_ascent(energies[::-1]), 4),
        "profile_eV": [round(e - e0, 4) for e in energies],
    }


def migration_barriers(host_unit_atoms, calc, th: dict,
                       symmetry_reference: Structure | None = None) -> dict:
    """Dilute-limit migration barriers and percolation barrier per lattice axis.

    `host_unit_atoms` is the relaxed host cell. Non-converged end points or
    bands are recorded as failures and are not used for percolation.
    """
    k, r = th["kinetics"], th["relax"]
    w = working_ion(th)
    ion = w["symbol"]
    host = to_structure(host_unit_atoms)
    sc = supercell_for(host.lattice.abc, k["min_image_separation_A"])
    sup = host.copy()
    sup.make_supercell(sc)
    out = {"ion": ion, "supercell": sc, "n_host_atoms": len(sup),
           "note": "dilute limit, fixed cell; symmetry-related hops assumed equivalent; "
                   "universal potentials tend to underestimate barriers"}

    def with_ion(frac_unit):
        s = sup.copy()
        s.append(ion, np.array(frac_unit) / np.array(sc), coords_are_cartesian=False)
        return to_atoms(s)

    # 1. lowest-energy site
    cands = interstitial_sites(host, w["min_o"], w["min_m"])
    best = None
    for c in cands[: th["lithiate"]["max_sites_relaxed"]]:
        atoms, e, ok = relax_positions(with_ion(c["frac_coords"]), calc, r["fmax"], r["max_steps"])
        if ok and (best is None or e < best[1]):
            best = (atoms, e)
    if best is None:
        return {**out, "error": "no converged ion site"}
    start_atoms, e_start = best
    start_unit = to_structure(start_atoms).frac_coords[-1] * np.array(sc)
    p_unit = np.mod(start_unit, 1.0)

    # 2. site network
    # The network (sites, hop lengths, hop classes) is built on the ideal cell
    # when one is given: in a distorted host the same hop would otherwise be
    # split into many classes by small differences in length.
    net = symmetry_reference or host
    sites, sg, ops = equivalent_sites(net, p_unit, tol=k["site_snap_A"])
    distorted = (symmetry_reference is not None and
                 SpacegroupAnalyzer(host, symprec=0.1).get_space_group_number()
                 != SpacegroupAnalyzer(symmetry_reference, symprec=0.1).get_space_group_number())
    out["host_distorted"] = bool(distorted)
    out["site_offset_from_ideal_A"] = round(float(np.linalg.norm(host.lattice.get_cartesian_coords(
        (p_unit - sites[0] + 0.5) % 1.0 - 0.5))), 3)
    edges = site_network(net, sites, k["max_hop_A"], ops)
    # The relaxed ion may sit in any unit cell of the supercell, while sites[0]
    # is wrapped into the first one. Hop targets are shifted by the difference
    # so that each band runs between neighbouring sites.
    d0 = start_unit - sites[0]
    cell_shift = np.round(d0)
    out.update({"site_frac_coords": [round(float(v), 4) for v in p_unit],
                "host_spacegroup_found": sg, "n_equivalent_sites_per_cell": len(sites),
                "n_hops_within_cutoff": len(edges)})
    if not edges:
        return {**out, "error": f"no hop shorter than {k['max_hop_A']} A"}

    # 3. NEBs from the starting site: one per hop class, or several
    # symmetry-related hops per class when the relaxed host is distorted
    # (they are then no longer equivalent, and the class barrier is their median).
    lat = host.lattice
    n_samples = k["hops_sampled_distorted_host"] if distorted else 1
    barrier_by_length, hops, classes = {}, [], []
    for ci, cls in enumerate(sorted({e["class"] for e in edges})):
        chosen = [e for e in edges if e["class"] == cls and e["i"] == 0][:n_samples]
        values = []
        for e in chosen:
            length = e["length_A"]
            target = sites[e["j"]] + np.array(e["offset"])
            vec = lat.get_cartesian_coords(target - sites[0])
            hop = {"class_index": ci, "length_A": length,
                   "direction_fractional": [round(float(v), 3) for v in (target - sites[0])],
                   "direction_cartesian_unit": [round(float(v), 3) for v in vec / np.linalg.norm(vec)]}
            end_atoms, e_end, ok = relax_positions(with_ion(target + cell_shift), calc,
                                                   r["fmax"], r["max_steps"])
            end_frac = to_structure(end_atoms).frac_coords[-1] * np.array(sc)
            d = end_frac - (target + cell_shift)
            d -= np.round(d / np.array(sc)) * np.array(sc)
            drift = float(np.linalg.norm(lat.get_cartesian_coords(d)))
            # the band must span the labelled hop: compare the ion's actual displacement with it
            sep = end_frac - start_unit
            sep -= np.round(sep / np.array(sc)) * np.array(sc)
            hop["ion_displacement_A"] = round(float(np.linalg.norm(lat.get_cartesian_coords(sep))), 2)
            hop.update({"end_point_converged": ok, "end_point_drift_A": round(drift, 3),
                        "end_point_energy_vs_start_eV": round(e_end - e_start, 4)})
            if not ok or drift > k["site_snap_A"] + 0.3:
                hop["error"] = "end point not a stable site"
            else:
                n_img = max(k["n_images"], int(np.ceil(length / k["max_image_spacing_A"])) - 1)
                hop.update(neb_barrier(start_atoms, end_atoms, calc, n_img, k["fmax"], k["max_steps"]))
                if hop["converged"]:
                    values.append(max(hop["barrier_eV"], hop["reverse_barrier_eV"]))
            hops.append(hop)
        barrier_by_length[cls] = round(float(np.median(values)), 4) if values else None
        classes.append({"class_index": ci, "length_A": cls[0], "n_sampled": len(chosen),
                        "n_converged": len(values),
                        "barrier_eV": barrier_by_length[cls],
                        "barrier_min_eV": min(values) if values else None,
                        "barrier_max_eV": max(values) if values else None})
    out["hops"] = hops
    out["hop_classes"] = classes

    # 4. percolation
    per_axis = percolation_barriers(len(sites), edges, barrier_by_length, key="class")
    out["percolation_barrier_eV_by_axis"] = per_axis
    found = [v for v in per_axis.values() if v is not None]
    if not found:
        return {**out, "error": "no percolating path from converged hops"}
    out["percolation_barrier_eV"] = min(found)
    failed = sum(1 for c in classes if not c["n_converged"])
    out["n_hop_classes_not_converged"] = failed
    # A missing hop class could be the fast path, so "slow" cannot be concluded without it.
    if min(found) <= k["max_barrier_eV"]:
        out["flags"] = []
    else:
        out["flags"] = ["kinetics_incomplete"] if failed else ["slow_kinetics"]
    return out
