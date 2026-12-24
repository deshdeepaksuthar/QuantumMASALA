from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import numpy as np

from qtm.mpi import QTMComm
from qtm.MD.potential import Potential
from qtm.MD.state import IonState, random_velocities

__all__ = ["Driver", "MDDriver", "RelaxDriver"]


class Driver(ABC):
    """One way of moving the ions: an MD integrator or a geometry optimiser.

    ``ion_dynamics`` calls ``setup`` once, then ``step`` until ``nsteps`` is
    reached or ``converged`` returns True. ``step`` must move ``state`` to the
    next configuration and leave ``state.energy`` and ``state.forces``
    evaluated at the new ``state.coords``.

    Fixed atoms (``state.fixed``) are handled by ``run_driver``: the forces
    the driver sees are zero on fixed components and their velocities are
    kept at zero, so a driver needs no special code for them.
    """
    kind: ClassVar[str]           # 'md' or 'relax'
    dt: float = 0.0               # time advanced per step (0 for relaxations)

    def setup(self, state: IonState, potential: Potential, comm: QTMComm | None) -> None:
        state.energy, state.forces = potential(state.coords)

    @abstractmethod
    def step(self, state: IonState, potential: Potential, comm: QTMComm | None) -> None:
        ...

    def converged(self, state: IonState) -> bool:
        return False

    def describe(self) -> str:
        params = ", ".join(f"{k}={v}" for k, v in vars(self).items()
                           if not k.startswith("_"))
        return f"{type(self).__name__}({params})"


class MDDriver(Driver):
    """Base for molecular-dynamics integrators.

    Parameters
    ----------
    dt : time step in Hartree atomic units.
    temperature : initial temperature (K) used to draw velocities when the
        run does not start from given velocities.
    seed : seed of the initial-velocity draw (None for a random one).
    """
    kind = "md"

    def __init__(self, dt: float, temperature: float = 0.0, seed: int | None = None):
        self.dt = float(dt)
        self.temperature = float(temperature)
        self.seed = seed

    def setup(self, state, potential, comm):
        if state.vel is None:
            if self.temperature > 0:
                state.vel = random_velocities(state.masses, self.temperature, comm,
                                              self.seed, state.fixed)
            else:
                state.vel = np.zeros_like(state.coords)
        super().setup(state, potential, comm)


class RelaxDriver(Driver):
    """Base for geometry optimisers.

    Parameters
    ----------
    fmax : converged when the largest force on any atom is below this
        (Hartree/Bohr). The default, 5e-4 Ha/Bohr, is 1e-3 Ry/Bohr, as
        Quantum ESPRESSO's ``forc_conv_thr``.
    etol : if given, also require the energy change of the last step to be
        below this (Hartree).
    maxstep : largest displacement of any atom in one step (Bohr).
    """
    kind = "relax"

    def __init__(self, fmax: float = 5e-4, etol: float | None = None,
                 maxstep: float = 0.2):
        self.fmax = float(fmax)
        self.etol = etol
        self.maxstep = float(maxstep)
        self._energy_prev = None

    def converged(self, state):
        ok = state.fmax < self.fmax
        if self.etol is not None:
            ok = ok and self._energy_prev is not None \
                and abs(state.energy - self._energy_prev) < self.etol
        return ok

    def _move(self, state, potential, dr: np.ndarray) -> None:
        """Displace by ``dr`` (capped at ``maxstep`` per atom) and re-evaluate."""
        if state.fixed is not None:
            dr = np.where(state.fixed, 0.0, dr)
        longest = np.max(np.linalg.norm(dr, axis=1))
        if longest > self.maxstep:
            dr = dr * (self.maxstep / longest)
        self._energy_prev = state.energy
        state.coords = state.coords + dr
        state.energy, state.forces = potential(state.coords)
