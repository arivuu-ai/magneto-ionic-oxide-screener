"""Calibration host structures built from experimental crystallography."""
from __future__ import annotations

from pymatgen.core import Lattice, Structure

from .config import load_yaml


def build_host(name: str) -> Structure:
    """Conventional cell of a calibration host from benchmarks/targets.yaml."""
    t = load_yaml("benchmarks/targets.yaml")[name]
    exp = t["experiment"]
    if "c" in exp:
        lattice = Lattice.tetragonal(exp["a"], exp["c"])
    else:
        lattice = Lattice.cubic(exp["a"])
    return Structure.from_spacegroup(
        t["spacegroup"],
        lattice,
        [w["species"] for w in t["wyckoff"]],
        [w["coords"] for w in t["wyckoff"]],
    )


def build_control(name: str) -> tuple[Structure, dict]:
    """Conventional cell and settings of a negative control from benchmarks/controls.yaml."""
    t = load_yaml("benchmarks/controls.yaml")[name]
    lat = t["lattice"]
    lattice = Lattice.hexagonal(lat["a"], lat["c"]) if "c" in lat else Lattice.cubic(lat["a"])
    s = Structure.from_spacegroup(
        t["spacegroup"], lattice,
        [w["species"] for w in t["wyckoff"]], [w["coords"] for w in t["wyckoff"]])
    return s, t


def build_reference(name: str) -> tuple[Structure, dict]:
    """Cell and settings of a reference intercalation host (benchmarks/reference_hosts.yaml)."""
    t = load_yaml("benchmarks/reference_hosts.yaml")[name]
    lat = t["lattice"]
    lattice = Lattice.hexagonal(lat["a"], lat["c"]) if "c" in lat else Lattice.cubic(lat["a"])
    s = Structure.from_spacegroup(
        t["spacegroup"], lattice,
        [w["species"] for w in t["wyckoff"]], [w["coords"] for w in t["wyckoff"]])
    if t.get("primitive"):
        s = s.get_primitive_structure()
    return s, t


def metal_bcc(symbol: str = "Li", a: float = 3.44) -> Structure:
    """bcc metal of the working ion: the reference for voltages."""
    return Structure.from_spacegroup("Im-3m", Lattice.cubic(a), [symbol], [[0, 0, 0]])


def li_bcc() -> Structure:
    return metal_bcc("Li", 3.44)
