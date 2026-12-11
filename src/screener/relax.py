"""Calculator factory and variable-cell relaxation.

MatterSim returns energies, forces and stresses only. Magnetic moments are
reported only when the calculator is CHGNet, and those are unsigned site
magnitudes, not a magnetic ordering.
"""
from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from ase.units import GPa

MATTERSIM_CKPT = {"cuda": "MatterSim-v1.0.0-5M.pth", "cpu": "MatterSim-v1.0.0-1M.pth"}


def _mattersim_ckpt(device: str) -> str:
    """Checkpoint for the device; SCREENER_MATTERSIM_CKPT overrides it
    (e.g. to run the 5M model on CPU when the GPU is unavailable)."""
    import os

    return os.environ.get("SCREENER_MATTERSIM_CKPT") or MATTERSIM_CKPT[device]


def default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def get_calculator(name: str, device: str | None = None):
    device = device or default_device()
    if name == "mattersim":
        from mattersim.forcefield import MatterSimCalculator

        return MatterSimCalculator(load_path=_mattersim_ckpt(device), device=device)
    if name == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator

        return CHGNetCalculator(use_device=device)
    raise ValueError(f"unknown calculator {name!r}")


def checkpoint_name(name: str, device: str | None = None) -> str:
    device = device or default_device()
    if name == "mattersim":
        return _mattersim_ckpt(device)
    from importlib.metadata import version

    return f"chgnet-{version('chgnet')}-default"


def relax(atoms: Atoms, calc, fmax: float = 0.02, max_steps: int = 1000) -> tuple[Atoms, dict]:
    """Relax positions and cell. Returns (relaxed atoms, record).

    `converged` is False when the step budget ran out; callers must treat
    that as a failure rather than use the geometry.
    """
    atoms = atoms.copy()
    atoms.calc = calc
    ecf = FrechetCellFilter(atoms)
    opt = FIRE(ecf, logfile=None)
    opt.run(fmax=fmax, steps=max_steps)

    grad = float(np.linalg.norm(ecf.get_forces(), axis=1).max())
    forces = atoms.get_forces()
    stress = atoms.get_stress(voigt=True)
    cell = atoms.cell.cellpar()
    rec = {
        "n_atoms": len(atoms),
        "energy_eV": float(atoms.get_potential_energy()),
        "volume_A3": float(atoms.get_volume()),
        "abc_A": [round(float(x), 5) for x in cell[:3]],
        "angles_deg": [round(float(x), 3) for x in cell[3:]],
        "max_force_eV_per_A": float(np.linalg.norm(forces, axis=1).max()),
        "max_stress_GPa": float(np.abs(stress).max() / GPa),
        "steps": int(opt.nsteps),
        "converged": bool(grad <= fmax),
    }
    if "magmoms" in getattr(calc, "implemented_properties", []):
        rec["site_magmom_magnitudes_muB"] = [
            round(abs(float(m)), 3) for m in atoms.get_magnetic_moments()
        ]
    # Detach the shared calculator: its cached results follow whatever it
    # evaluates next and would otherwise be read back for this structure.
    atoms.calc = None
    return atoms, rec


def relax_host(atoms: Atoms, calc, fmax: float = 0.02, max_steps: int = 1000,
               rattle: float = 0.05, seed: int = 0) -> tuple[Atoms, dict]:
    """Relax a host from its symmetric positions and from a rattled copy; keep the lower.

    A relaxation started from a high-symmetry structure keeps that symmetry
    even when a distorted (for example charge-ordered) state is lower in
    energy, because the symmetry-breaking forces are exactly zero. The record
    reports how much energy the rattled start gained.
    """
    sym_atoms, sym_rec = relax(atoms, calc, fmax, max_steps)
    shaken = atoms.copy()
    shaken.rattle(stdev=rattle, seed=seed)
    rat_atoms, rat_rec = relax(shaken, calc, fmax, max_steps)
    gain = (sym_rec["energy_eV"] - rat_rec["energy_eV"]) / len(atoms) * 1000.0
    if rat_rec["converged"] and (gain > 1.0 or not sym_rec["converged"]):
        best_atoms, best_rec, start = rat_atoms, rat_rec, "rattled"
    else:
        best_atoms, best_rec, start = sym_atoms, sym_rec, "symmetric"
    best_rec = dict(best_rec)
    best_rec["lowest_energy_start"] = start
    best_rec["symmetry_breaking_gain_meV_per_atom"] = round(max(gain, 0.0), 2)
    return best_atoms, best_rec
