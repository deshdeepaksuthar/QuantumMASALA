"""Ionic state shared by every ion-dynamics driver, plus velocity helpers.

Everything is in Hartree atomic units: positions in Bohr, time in hbar/Hartree
(~0.0242 fs), velocities in Bohr per that time, masses in electron masses,
energies in Hartree, forces in Hartree/Bohr. Temperatures are in Kelvin.
Per-atom arrays have shape (numatoms, 3), atoms ordered species by species
as in ``crystal.l_atoms``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qtm.constants import BOLTZMANN_HART, M_NUC_HART
from qtm.crystal import Crystal
from qtm.mpi import QTMComm

__all__ = ["IonState", "coords_from_crystal", "masses_from_crystal",
           "random_velocities", "remove_com_velocity", "fixed_mask",
           "kinetic_energy", "temperature"]


def coords_from_crystal(crystal: Crystal) -> np.ndarray:
    """Cartesian positions (Bohr) of all atoms, shape (numatoms, 3)."""
    return np.concatenate([sp.r_cart for sp in crystal.l_atoms], axis=1).T.copy()


def masses_from_crystal(crystal: Crystal) -> np.ndarray:
    """Mass of every atom in electron masses, shape (numatoms,)."""
    return np.repeat([sp.mass for sp in crystal.l_atoms],
                     [sp.numatoms for sp in crystal.l_atoms]) * M_NUC_HART


def fixed_mask(fixed_atoms, numatoms: int) -> np.ndarray | None:
    """Normalise a fixed-atom specification to a (numatoms, 3) bool mask,
    True where the coordinate is held fixed; None if nothing is fixed.

    ``fixed_atoms`` may be a sequence of atom indices (0-based, in crystal
    order), a (numatoms,) bool mask of fixed atoms, or a (numatoms, 3) bool
    mask of fixed Cartesian components."""
    if fixed_atoms is None:
        return None
    arr = np.asarray(fixed_atoms)
    if arr.dtype == bool:
        if arr.shape == (numatoms,):
            mask = np.repeat(arr[:, None], 3, axis=1)
        elif arr.shape == (numatoms, 3):
            mask = arr.copy()
        else:
            raise ValueError(f"bool fixed_atoms must have shape ({numatoms},) or "
                             f"({numatoms}, 3); got {arr.shape}")
    else:
        idx = arr.astype(int).ravel()
        if idx.size and (idx.min() < -numatoms or idx.max() >= numatoms):
            raise ValueError(f"fixed_atoms indices out of range for {numatoms} atoms")
        mask = np.zeros((numatoms, 3), dtype=bool)
        mask[idx] = True
    return mask if mask.any() else None


def _free_dof(masses: np.ndarray, fixed: np.ndarray | None) -> int:
    """Degrees of freedom for the temperature, as in pw.x: the free coordinates
    if any atom is fixed, else 3N - 3 (centre-of-mass motion is removed)."""
    if fixed is not None:
        return int(np.count_nonzero(~fixed))
    return 3 * len(masses) - 3 if len(masses) > 1 else 3


def kinetic_energy(vel: np.ndarray, masses: np.ndarray) -> float:
    return 0.5 * float(np.sum(masses[:, None] * vel**2))


def temperature(vel: np.ndarray, masses: np.ndarray,
                fixed: np.ndarray | None = None) -> float:
    """Instantaneous temperature (K) from equipartition over the free degrees
    of freedom (3N - 3 when nothing is fixed)."""
    ndof = _free_dof(masses, fixed)
    if ndof == 0:
        return 0.0
    return 2 * kinetic_energy(vel, masses) / (ndof * BOLTZMANN_HART)


def remove_com_velocity(vel: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Return ``vel`` with the centre-of-mass velocity subtracted."""
    v_com = masses @ vel / np.sum(masses)
    return vel - v_com


def random_velocities(masses: np.ndarray, temp: float, comm: QTMComm | None = None,
                      seed: int | None = None,
                      fixed: np.ndarray | None = None) -> np.ndarray:
    """Maxwell-Boltzmann velocities rescaled to exactly ``temp``. With no fixed
    atoms the total momentum is zero; fixed components get zero velocity (the
    fixed atoms anchor the system, so momentum is then not removed). Drawn on
    rank 0 and broadcast so that every process starts from the same velocities."""
    vel = None
    if comm is None or comm.rank == 0:
        rng = np.random.default_rng(seed)
        sigma = np.sqrt(BOLTZMANN_HART * temp / masses)
        vel = rng.normal(size=(len(masses), 3)) * sigma[:, None]
        if fixed is None:
            vel = remove_com_velocity(vel, masses)
        else:
            vel[fixed] = 0.0
        t_now = temperature(vel, masses, fixed)
        vel *= np.sqrt(temp / t_now) if t_now > 0 else 0.0
    if comm is not None:
        vel = comm.bcast(vel)
    return vel


@dataclass
class IonState:
    """Positions, velocities and the forces/energy at those positions.

    ``vel`` is ``None`` for drivers that have no physical velocities
    (relaxations). Drivers keep their own auxiliary variables (previous
    acceleration, Hessian, ...) on themselves, not here."""
    coords: np.ndarray
    masses: np.ndarray
    vel: np.ndarray | None = None
    forces: np.ndarray | None = None
    energy: float | None = None
    step: int = 0
    time: float = 0.0
    fixed: np.ndarray | None = None   # (numatoms, 3) bool, True = held fixed

    @property
    def numatoms(self) -> int:
        return len(self.masses)

    @property
    def kinetic_energy(self) -> float:
        return 0.0 if self.vel is None else kinetic_energy(self.vel, self.masses)

    @property
    def temperature(self) -> float:
        return 0.0 if self.vel is None else temperature(self.vel, self.masses, self.fixed)

    @property
    def total_energy(self) -> float:
        return self.energy + self.kinetic_energy

    @property
    def fmax(self) -> float:
        """Largest force norm on any atom (Hartree/Bohr); forces on fixed
        components are already zero."""
        return float(np.max(np.linalg.norm(self.forces, axis=1)))
