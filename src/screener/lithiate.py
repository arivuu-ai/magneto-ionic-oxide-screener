"""Interstitial Li site generation from Voronoi vertices."""
from __future__ import annotations

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial import Voronoi


def _min_distances(structure: Structure, frac: np.ndarray) -> tuple[float, float]:
    """Shortest distance from a fractional point to (O, any non-O atom)."""
    d = structure.lattice.get_all_distances(frac, structure.frac_coords)[0]
    is_o = np.array([sp.symbol == "O" for sp in structure.species])
    d_o = float(d[is_o].min()) if is_o.any() else float("inf")
    d_m = float(d[~is_o].min()) if (~is_o).any() else float("inf")
    return d_o, d_m


def _voronoi_vertices(structure: Structure, mask: np.ndarray) -> np.ndarray:
    """Fractional Voronoi vertices of the masked atoms that lie in the cell."""
    lat = structure.lattice
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])
    frac_all = (structure.frac_coords[mask][None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    if len(frac_all) < 5:
        return np.empty((0, 3))
    vor = Voronoi(lat.get_cartesian_coords(frac_all))
    frac_v = lat.get_fractional_coords(vor.vertices)
    inside = np.all((frac_v >= -1e-6) & (frac_v < 1 - 1e-6), axis=1)
    return frac_v[inside]


def interstitial_sites(
    structure: Structure,
    min_li_o: float = 1.5,
    min_li_m: float = 1.7,
    merge_tol: float = 0.4,
) -> list[dict]:
    """Symmetry-distinct candidate Li sites, most open first.

    Candidates are Voronoi vertices of all atoms plus Voronoi vertices of the
    anion sublattice alone (the tetrahedral/octahedral holes of the oxygen
    framework, which all-atom vertices miss when a cation sits nearby, as at
    the spinel 16c site). A vertex is rejected if it is closer than `min_li_o` to O or `min_li_m` to a cation.
    Vertices related by a space-group operation (within `merge_tol` A) are
    reported once.
    """
    lat = structure.lattice
    is_o = np.array([sp.symbol == "O" for sp in structure.species])
    frac_v = np.vstack([
        _voronoi_vertices(structure, np.ones(len(structure), dtype=bool)),
        _voronoi_vertices(structure, is_o),
    ])

    ops = SpacegroupAnalyzer(structure, symprec=0.01).get_symmetry_operations()
    kept: list[dict] = []
    for f in frac_v:
        d_o, d_m = _min_distances(structure, f)
        if d_o < min_li_o or d_m < min_li_m:
            continue
        images = np.array([op.operate(f) for op in ops])
        duplicate = False
        for k in kept:
            d = lat.get_all_distances(images, np.array(k["frac_coords"]))
            if d.min() < merge_tol:
                duplicate = True
                break
        if not duplicate:
            kept.append(
                {
                    "frac_coords": [float(x) % 1.0 for x in f],
                    "d_li_o_A": round(d_o, 3),
                    "d_li_m_A": round(d_m, 3),
                }
            )
    kept.sort(key=lambda k: -min(k["d_li_o_A"], k["d_li_m_A"]))
    return kept


def insert_li(structure: Structure, frac_coords, ion: str = "Li") -> Structure:
    """Copy of `structure` with one Li appended (host site order unchanged)."""
    s = structure.copy()
    s.append(ion, frac_coords, coords_are_cartesian=False)
    return s
