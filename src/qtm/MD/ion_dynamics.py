"""Single entry point for moving ions on the Born-Oppenheimer surface:
molecular dynamics and fixed-cell relaxation, selected by the driver."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from qtm.constants import ELECTRONVOLT
from qtm.crystal import Crystal
from qtm.dft import DFTCommMod
from qtm.gspace import GSpace
from qtm.kpts import KList
from qtm.mpi import QTMComm
from qtm.MD.drivers import DRIVERS, Driver
from qtm.MD.potential import BOPotential, Potential
from qtm.MD.state import IonState, coords_from_crystal, fixed_mask, masses_from_crystal

__all__ = ["ion_dynamics", "run_driver", "IonDynamicsResult"]


@dataclass
class IonDynamicsResult:
    """Trajectory of an ``ion_dynamics`` run, Hartree atomic units throughout.

    Arrays have one entry per recorded step, the first being the starting
    configuration: ``coords``, ``vel`` and ``forces`` are (nframes, numatoms, 3);
    the rest are (nframes,). ``vel`` is None for relaxations, ``converged``
    is None for MD."""
    kind: str
    time: np.ndarray
    coords: np.ndarray
    vel: np.ndarray | None
    forces: np.ndarray
    energy_pot: np.ndarray
    energy_kin: np.ndarray
    temperature: np.ndarray
    converged: bool | None = None
    crystal: Crystal | None = None      # crystal at the final positions
    rho: object = None                  # final density, to restart from
    wfn: object = None                  # final wavefunctions, to restart from
    extra: dict = field(default_factory=dict)

    @property
    def energy_tot(self) -> np.ndarray:
        return self.energy_pot + self.energy_kin

    @property
    def nsteps(self) -> int:
        return len(self.time) - 1


def _print_step(state: IonState, kind: str) -> None:
    ev = 1 / ELECTRONVOLT
    if kind == "md":
        print(f"step {state.step:6d}  t = {state.time:10.2f}  "
              f"E_tot = {state.total_energy * ev:.8f} eV  "
              f"E_pot = {state.energy * ev:.8f} eV  "
              f"E_kin = {state.kinetic_energy * ev:.8f} eV  "
              f"T = {state.temperature:9.3f} K", flush=True)
    else:
        print(f"step {state.step:6d}  E = {state.energy * ev:.8f} eV  "
              f"fmax = {state.fmax:.3e} Ha/Bohr", flush=True)


def run_driver(driver: Driver, potential: Potential, state: IonState, nsteps: int,
               comm: QTMComm | None = None, verbose: bool = True,
               callback: Callable[[IonState], None] | None = None,
               fixed_atoms=None,
               ) -> IonDynamicsResult:
    """Drive ``state`` with ``driver`` on any ``potential(coords) -> (E, F)``.

    Runs at most ``nsteps`` steps; relaxations stop earlier once converged.
    ``callback(state)`` is called after setup and after every step.
    ``fixed_atoms`` (see ``ion_dynamics``) holds atoms or Cartesian
    components in place for any driver."""
    talk = verbose and (comm is None or comm.rank == 0)
    if fixed_atoms is not None:
        state.fixed = fixed_mask(fixed_atoms, state.numatoms)
    fixed = state.fixed

    if fixed is not None:
        unconstrained = potential

        def potential(coords):
            energy, forces = unconstrained(coords)
            return energy, np.where(fixed, 0.0, forces)

        if state.vel is not None:
            state.vel = np.where(fixed, 0.0, state.vel)

    def enforce():
        if fixed is not None and state.vel is not None:
            state.vel = np.where(fixed, 0.0, state.vel)

    driver.setup(state, potential, comm)
    enforce()
    if talk and fixed is not None:
        nfix = int(np.count_nonzero(fixed.all(axis=1)))
        print(f"ion_dynamics: {nfix} atoms fixed, "
              f"{int(np.count_nonzero(fixed))} of {fixed.size} coordinates held", flush=True)
    if talk:
        print(f"ion_dynamics: {driver.describe()}", flush=True)

    frames = []

    def record():
        frames.append((state.time, state.coords.copy(),
                       None if state.vel is None else state.vel.copy(),
                       state.forces.copy(), state.energy,
                       state.kinetic_energy, state.temperature))
        if talk:
            _print_step(state, driver.kind)
        if callback is not None:
            callback(state)

    record()
    converged = driver.converged(state)
    while not converged and state.step < nsteps:
        driver.step(state, potential, comm)
        enforce()
        state.step += 1
        state.time += driver.dt
        record()
        converged = driver.converged(state)

    if talk and driver.kind == "relax":
        status = "converged" if converged else "NOT converged"
        print(f"ion_dynamics: relaxation {status} after {state.step} steps", flush=True)

    t, x, v, f, epot, ekin, temp = zip(*frames)
    return IonDynamicsResult(
        kind=driver.kind,
        time=np.array(t), coords=np.array(x),
        vel=None if v[0] is None else np.array(v),
        forces=np.array(f), energy_pot=np.array(epot),
        energy_kin=np.array(ekin), temperature=np.array(temp),
        converged=converged if driver.kind == "relax" else None,
    )


def ion_dynamics(dftcomm: DFTCommMod,
                 crystal: Crystal,
                 driver: Driver | str,
                 nsteps: int,
                 kpts: KList,
                 grho: GSpace,
                 gwfn: GSpace,
                 numbnd: int,
                 is_spin: bool,
                 is_noncolin: bool,
                 *,
                 vel_init: np.ndarray | None = None,
                 fixed_atoms=None,
                 rho_start=None,
                 wfn_init=None,
                 remove_torque: bool = False,
                 verbose: bool = True,
                 callback: Callable[[IonState], None] | None = None,
                 driver_kwargs: dict | None = None,
                 **scf_kwargs) -> IonDynamicsResult:
    """Move the ions of ``crystal`` with ``driver``, computing energy and forces
    by a converged SCF at every configuration.

    Parameters
    ----------
    driver : a ``qtm.MD.drivers`` instance, e.g. ``VelocityVerlet(dt=20,
        temperature=300)``, ``Andersen(dt=20, temperature=300, nu=1e-3)``,
        ``BFGS(fmax=5e-4)``; or a name from ``qtm.MD.drivers.DRIVERS``
        ('nve', 'beeman', 'andersen', 'bfgs', 'fire', 'sd') with its
        parameters in ``driver_kwargs``.
    nsteps : number of MD steps; for relaxations, the maximum number of steps.
    vel_init : starting velocities (numatoms, 3) for MD; if None, they are drawn
        at the driver's ``temperature``.
    fixed_atoms : atoms held in place, for relaxation and MD alike: a sequence
        of atom indices (0-based, in crystal order: species by species as in
        ``crystal.l_atoms``), a (numatoms,) bool mask, or a (numatoms, 3) bool
        mask fixing individual Cartesian components. Their forces are zeroed,
        they never move, and MD temperature counts only free coordinates.
    rho_start, wfn_init : starting guess for the first SCF.
    remove_torque : remove the net torque from the forces.
    callback : called with the ``IonState`` after setup and after every step.
    **scf_kwargs : passed on to ``qtm.dft.scf`` (occ_typ, conv_thr, libxc_func, ...).

    Returns
    -------
    IonDynamicsResult with the trajectory, the final crystal, and the final
    density and wavefunctions.
    """
    if isinstance(driver, str):
        try:
            driver = DRIVERS[driver.lower()](**(driver_kwargs or {}))
        except KeyError:
            raise ValueError(f"unknown driver '{driver}'; "
                             f"choose from {sorted(DRIVERS)}") from None
    elif driver_kwargs:
        raise TypeError("driver_kwargs is only used when driver is given by name")

    potential = BOPotential(dftcomm, crystal, kpts, grho, gwfn, numbnd,
                            is_spin, is_noncolin, rho_start=rho_start,
                            wfn_init=wfn_init, remove_torque=remove_torque,
                            **scf_kwargs)
    state = IonState(coords=coords_from_crystal(crystal),
                     masses=masses_from_crystal(crystal),
                     vel=None if vel_init is None else np.array(vel_init, dtype=float))

    with dftcomm.image_comm as comm:
        result = run_driver(driver, potential, state, nsteps, comm=comm,
                            verbose=verbose, callback=callback,
                            fixed_atoms=fixed_atoms)

    result.crystal = potential.crystal_at(state.coords)
    result.rho = potential.rho
    result.wfn = potential.wfn
    result.extra["scf_calls"] = potential.ncalls
    return result
