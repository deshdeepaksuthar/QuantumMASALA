"""Geometry optimisers (fixed cell)."""
from __future__ import annotations

import numpy as np

from qtm.MD.drivers.base import RelaxDriver

__all__ = ["SteepestDescent", "FIRE", "BFGS"]


class SteepestDescent(RelaxDriver):
    """Move along the forces, ``dr = alpha * F``.

    ``alpha`` (Bohr^2/Hartree) grows by 20% after a step that lowers the
    energy and is halved when the energy goes up; such a step is kept, as the
    next one points back downhill."""

    def __init__(self, alpha: float = 1.0, fmax: float = 5e-4,
                 etol: float | None = None, maxstep: float = 0.2):
        super().__init__(fmax, etol, maxstep)
        self.alpha = float(alpha)

    def step(self, state, potential, comm):
        if self._energy_prev is not None:
            self.alpha *= 1.2 if state.energy < self._energy_prev else 0.5
        self._move(state, potential, self.alpha * state.forces)


class FIRE(RelaxDriver):
    """Fast Inertial Relaxation Engine (Bitzek et al., PRL 97, 170201 (2006)),
    with unit masses. ``dt`` and ``dt_max`` are fictitious time steps."""

    def __init__(self, dt: float = 1.0, dt_max: float = 10.0, n_min: int = 5,
                 f_inc: float = 1.1, f_dec: float = 0.5, alpha_start: float = 0.1,
                 f_alpha: float = 0.99, fmax: float = 5e-4,
                 etol: float | None = None, maxstep: float = 0.2):
        super().__init__(fmax, etol, maxstep)
        self.dt_fire = float(dt)
        self.dt_max = float(dt_max)
        self.n_min = n_min
        self.f_inc = f_inc
        self.f_dec = f_dec
        self.alpha_start = alpha_start
        self.f_alpha = f_alpha

    def setup(self, state, potential, comm):
        super().setup(state, potential, comm)
        self._v = np.zeros_like(state.coords)
        self._alpha = self.alpha_start
        self._n_pos = 0
        self._dt = self.dt_fire

    def step(self, state, potential, comm):
        f = state.forces
        v = self._v
        if np.vdot(f, v) > 0:
            fnorm = np.linalg.norm(f)
            v = (1 - self._alpha) * v + self._alpha * np.linalg.norm(v) * f / fnorm
            if self._n_pos > self.n_min:
                self._dt = min(self._dt * self.f_inc, self.dt_max)
                self._alpha *= self.f_alpha
            self._n_pos += 1
        else:
            v = np.zeros_like(v)
            self._dt *= self.f_dec
            self._alpha = self.alpha_start
            self._n_pos = 0
        v = v + self._dt * f
        self._v = v
        self._move(state, potential, self._dt * v)


class BFGS(RelaxDriver):
    """Quasi-Newton relaxation with a BFGS update of the Hessian.

    ``hessian_init`` is the initial (diagonal) Hessian in Hartree/Bohr^2; the
    default, 0.7, is about 70 eV/Angstrom^2, a typical bond stiffness."""

    def __init__(self, hessian_init: float = 0.7, fmax: float = 5e-4,
                 etol: float | None = None, maxstep: float = 0.2):
        super().__init__(fmax, etol, maxstep)
        self.hessian_init = float(hessian_init)

    def setup(self, state, potential, comm):
        super().setup(state, potential, comm)
        self._H = self.hessian_init * np.eye(3 * state.numatoms)
        self._r0 = None
        self._f0 = None

    def _update(self, r, f):
        if self._r0 is None:
            return
        dr = r - self._r0
        df = f - self._f0
        a = dr @ df
        dg = self._H @ dr
        b = dr @ dg
        if abs(a) > 1e-12 and abs(b) > 1e-12:
            self._H -= np.outer(df, df) / a + np.outer(dg, dg) / b

    def step(self, state, potential, comm):
        r = state.coords.ravel()
        f = state.forces.ravel()
        self._update(r, f)
        omega, V = np.linalg.eigh(self._H)
        # Newton step in the eigenbasis; |omega| keeps it downhill
        dr = V @ ((f @ V) / np.abs(omega))
        self._r0, self._f0 = r.copy(), f.copy()
        self._move(state, potential, dr.reshape(-1, 3))
