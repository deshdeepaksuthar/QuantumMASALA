"""Molecular-dynamics integrators."""
from __future__ import annotations

import numpy as np

from qtm.constants import BOLTZMANN_HART
from qtm.MD.drivers.base import MDDriver
from qtm.MD.state import remove_com_velocity

__all__ = ["VelocityVerlet", "Beeman", "Andersen"]


class VelocityVerlet(MDDriver):
    """Microcanonical (NVE) dynamics with the velocity-Verlet integrator."""

    def step(self, state, potential, comm):
        dt = self.dt
        acc = state.forces / state.masses[:, None]
        state.coords = state.coords + state.vel * dt + 0.5 * acc * dt**2
        state.energy, state.forces = potential(state.coords)
        acc_new = state.forces / state.masses[:, None]
        state.vel = state.vel + 0.5 * (acc + acc_new) * dt


class Beeman(MDDriver):
    """Microcanonical (NVE) dynamics with Beeman's integrator.

    The acceleration before the first step is taken equal to the initial one,
    which costs no extra SCF."""

    def setup(self, state, potential, comm):
        super().setup(state, potential, comm)
        self._acc_prev = state.forces / state.masses[:, None]

    def step(self, state, potential, comm):
        dt = self.dt
        acc = state.forces / state.masses[:, None]
        acc_prev = self._acc_prev
        state.coords = state.coords + state.vel * dt + (4 * acc - acc_prev) * dt**2 / 6
        state.energy, state.forces = potential(state.coords)
        acc_new = state.forces / state.masses[:, None]
        state.vel = state.vel + (2 * acc_new + 5 * acc - acc_prev) * dt / 6
        self._acc_prev = acc


class Andersen(VelocityVerlet):
    """Canonical (NVT) dynamics: velocity Verlet with an Andersen thermostat.

    After every step each atom, with probability ``nu*dt``, gets a new velocity
    drawn from the Maxwell-Boltzmann distribution at ``temperature``.

    Parameters
    ----------
    nu : collision frequency in 1/(Hartree time unit).
    """

    def __init__(self, dt: float, temperature: float, nu: float, seed: int | None = None):
        super().__init__(dt, temperature, seed)
        self.nu = float(nu)
        self._rng = np.random.default_rng(seed)

    def step(self, state, potential, comm):
        super().step(state, potential, comm)
        vel = state.vel
        if comm is None or comm.rank == 0:
            hit = self._rng.random(state.numatoms) < self.nu * self.dt
            sigma = np.sqrt(BOLTZMANN_HART * self.temperature / state.masses[hit])
            vel = vel.copy()
            vel[hit] = self._rng.normal(size=(hit.sum(), 3)) * sigma[:, None]
            if state.fixed is None:
                vel = remove_com_velocity(vel, state.masses)
            else:
                vel[state.fixed] = 0.0
        if comm is not None:
            vel = comm.bcast(vel)
        state.vel = vel
