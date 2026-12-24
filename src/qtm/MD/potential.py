"""Born-Oppenheimer potential energy surface: SCF + forces at given ionic positions."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from qtm.containers import get_FieldG
from qtm.crystal import BasisAtoms, Crystal
from qtm.dft import DFTCommMod, scf
from qtm.gspace import GSpace
from qtm.kpts import KList
from qtm.pot.force import force
from qtm.MD.common import WfnInit

__all__ = ["Potential", "BOPotential"]


class Potential(Protocol):
    """Anything a driver can evaluate: positions (numatoms, 3) in Bohr ->
    (energy in Hartree, forces (numatoms, 3) in Hartree/Bohr)."""
    def __call__(self, coords: np.ndarray) -> tuple[float, np.ndarray]:
        ...


# Arguments of ``scf`` that BOPotential sets itself.
_RESERVED_SCF_KWARGS = {"dftcomm", "crystal", "kpts", "grho", "gwfn", "numbnd",
                        "is_spin", "is_noncolin", "rho_start", "wfn_init", "verbose"}


class BOPotential:
    """Runs a converged SCF at the requested positions and returns the total
    energy and the forces on the ions.

    The density (and, with ``reuse_wfn``, the wavefunctions) of the previous
    call are used as the starting guess of the next one, which is what makes
    consecutive ionic steps cheap. Extra keyword arguments are passed to
    ``qtm.dft.scf`` unchanged (``occ_typ``, ``conv_thr``, ``libxc_func``, ...).
    """

    def __init__(self, dftcomm: DFTCommMod, crystal: Crystal, kpts: KList,
                 grho: GSpace, gwfn: GSpace, numbnd: int, is_spin: bool,
                 is_noncolin: bool, *, rho_start=None, wfn_init: WfnInit | None = None,
                 reuse_wfn: bool = True, remove_torque: bool = False,
                 force_verbosity: bool = False, **scf_kwargs):
        bad = _RESERVED_SCF_KWARGS.intersection(scf_kwargs)
        if bad:
            raise TypeError(f"BOPotential sets these scf arguments itself: {sorted(bad)}")
        self.dftcomm = dftcomm
        self.crystal = crystal
        self.kpts = kpts
        self.grho = grho
        self.gwfn = gwfn
        self.numbnd = numbnd
        self.is_spin = is_spin
        self.is_noncolin = is_noncolin
        self.reuse_wfn = reuse_wfn
        self.remove_torque = remove_torque
        self.force_verbosity = force_verbosity
        self.scf_kwargs = scf_kwargs

        self.rho = rho_start
        self.wfn_init = wfn_init
        self.wfn = None
        self.en = None
        self.scf_converged = None
        self.ncalls = 0

    def crystal_at(self, coords: np.ndarray) -> Crystal:
        """``self.crystal`` with its atoms moved to ``coords`` (Bohr, (numatoms, 3))."""
        l_atoms = []
        start = 0
        reallat = self.crystal.reallat
        for sp in self.crystal.l_atoms:
            sp_coords = coords[start:start + sp.numatoms]
            start += sp.numatoms
            l_atoms.append(BasisAtoms.from_cart(sp.label, sp.ppdata, sp.mass,
                                                reallat, *sp_coords))
        return Crystal(reallat, l_atoms)

    def __call__(self, coords: np.ndarray) -> tuple[float, np.ndarray]:
        crystal = self.crystal_at(coords)
        # scf checks that kpts and crystal share the same reciprocal lattice object
        self.kpts.recilat = crystal.recilat

        rho_start = self.rho
        if hasattr(rho_start, "gspc"):   # a density field, not starting magnetisations
            rho_start = get_FieldG(self.grho)(rho_start.data)

        self.scf_converged, self.rho, self.wfn, self.en = scf(
            dftcomm=self.dftcomm, crystal=crystal, kpts=self.kpts,
            grho=self.grho, gwfn=self.gwfn, numbnd=self.numbnd,
            is_spin=self.is_spin, is_noncolin=self.is_noncolin,
            rho_start=rho_start, wfn_init=self.wfn_init, verbose=False,
            **self.scf_kwargs,
        )[:4]
        if self.reuse_wfn:
            self.wfn_init = WfnInit(self.wfn)

        forces = force(dftcomm=self.dftcomm, numbnd=self.numbnd, wavefun=self.wfn,
                       crystal=crystal, gspc=self.gwfn, rho=self.rho,
                       gamma_only=False, remove_torque=self.remove_torque,
                       verbosity=self.force_verbosity)[0]
        self.ncalls += 1
        return float(self.en.total), np.asarray(forces)
