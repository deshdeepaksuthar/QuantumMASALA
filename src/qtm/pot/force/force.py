from typing import Optional, Sequence
import numpy as np

from qtm.crystal import Crystal
from qtm.gspace import GSpace
from qtm.containers.field import FieldGType
from qtm.config import NDArray
from qtm.pot.force import force_ewald, force_nonloc, force_local
from qtm.dft import DFTCommMod
from qtm.pseudo import NonlocGenerator
from qtm.logger import qtmlogger

@qtmlogger.time("force:force")
def force(dftcomm: DFTCommMod,
        numbnd: int,
        wavefun: tuple,
        crystal: Crystal,
        gspc: GSpace,
        rho: FieldGType,
        del_v_hxc: Optional[FieldGType | None]=None,
        gamma_only: bool=False,
        remove_torque: bool=False,
        verbosity: bool=False,
        v_ion: Optional[Sequence[FieldGType | NDArray]]=None,
        l_nloc: Optional[Sequence[NonlocGenerator]]=None) -> tuple[NDArray, float]:
    """Total force on each atom, shape (numatoms, 3), in Hartree atomic units
    (Hartree/Bohr), and its norm.

    ``v_ion`` (per-species local potential without structure factor) and
    ``l_nloc`` (per-species ``NonlocGenerator``) are optional precomputed
    inputs passed to ``force_local`` and ``force_nonloc``; ``None`` (default)
    computes them there.
    """
    ewald_force = force_ewald(dftcomm=dftcomm, crystal=crystal, gspc=gspc,
                              gamma_only=gamma_only)
    local_force = force_local(dftcomm=dftcomm, crystal=crystal, gspc=gspc, rho=rho,
                              gamma_only=gamma_only, v_ion=v_ion)
    nonlocal_force = force_nonloc(dftcomm=dftcomm, numbnd=numbnd, wavefun=wavefun,
                                  crystal=crystal, l_nloc=l_nloc)
    ## SCF correction (force_scf, using del_v_hxc) is not yet enabled; kept at zero.
    scf_force = np.zeros_like(ewald_force)

    if verbosity and dftcomm.image_comm.rank == 0:
        print("Ewald forces are", ewald_force)
        print("Local forces are", local_force)
        print("Non-Local forces are", nonlocal_force)
        print("SCF forces are", scf_force)

    ## Total force, symmetrized and made to sum to zero
    force_total = ewald_force + local_force + nonlocal_force + scf_force
    force_total = crystal.symm.symmetrize_vec(force_total)
    force_total -= np.mean(force_total, axis=0)

    if remove_torque:
        ## Make the total torque about the centre of mass zero
        coords = np.concatenate([sp.r_cart for sp in crystal.l_atoms], axis=1).T
        mass = np.repeat([sp.mass for sp in crystal.l_atoms],
                         [sp.numatoms for sp in crystal.l_atoms])
        del_R = coords - mass @ coords / np.sum(mass)
        torque = np.mean(np.cross(del_R, force_total), axis=0)
        force_total -= np.cross(torque, del_R) / np.sum(del_R**2, axis=1)[:, None]

    force_total_norm = np.sqrt(np.sum(force_total**2))
    return force_total, force_total_norm
