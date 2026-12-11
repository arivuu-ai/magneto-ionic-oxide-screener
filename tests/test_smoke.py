"""GPU smoke test: MatterSim loads, relaxes Si and Fe3O4, and gives sane cells.

The 5% bound here only catches broken structures or a broken install. The
2% calibration gate against experiment lives in screener.benchmark.
"""
import pytest
from ase.build import bulk
from pymatgen.io.ase import AseAtomsAdaptor

from screener.relax import get_calculator, relax
from screener.structures import build_host

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def mattersim():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    return get_calculator("mattersim", "cuda")


def test_si_relaxes(mattersim):
    atoms, rec = relax(bulk("Si", "diamond", a=5.6), mattersim)
    assert rec["converged"]
    assert rec["max_force_eV_per_A"] < 0.02
    a_conv = (4 * rec["volume_A3"]) ** (1 / 3)
    assert abs(a_conv - 5.431) / 5.431 < 0.05
    assert "site_magmom_magnitudes_muB" not in rec  # MatterSim has no magnetism


def test_fe3o4_relaxes(mattersim):
    prim = build_host("Fe3O4").get_primitive_structure()
    atoms, rec = relax(AseAtomsAdaptor.get_atoms(prim), mattersim)
    assert rec["converged"]
    a_conv = (4 * rec["volume_A3"]) ** (1 / 3)
    assert abs(a_conv - 8.396) / 8.396 < 0.05
