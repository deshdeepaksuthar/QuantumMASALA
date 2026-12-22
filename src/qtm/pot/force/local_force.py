# TODO: Maybe change from some numpy arrays to Gspace buffers
import numpy as np

from qtm.crystal import Crystal
from qtm.gspace import GSpace
from qtm.containers.field import FieldGType
from qtm.constants import RYDBERG
from qtm.dft import DFTCommMod
from qtm.pseudo import loc_generate_pot_rhocore
from qtm.containers import FieldGType, FieldRType, get_FieldG

###### The energy scale is in RYDbergs, all the potentials are half that of Quantum Espresso.
def force_local(dftcomm: DFTCommMod,
                crystal: Crystal,
                gspc: GSpace, # redundant as rho is provided
                rho: FieldGType,
                gamma_only: bool=False):

    #Setting up characteristics of the crystal
    l_atoms = crystal.l_atoms
    numatoms = [sp.numatoms for sp in l_atoms]
    tot_num = np.sum(numatoms)
    num_typ = len(l_atoms)
    labels = np.repeat([np.arange(num_typ)], [sp.numatoms for sp in l_atoms])
    coords_cart_all = np.concatenate([sp.r_cart for sp in l_atoms], axis=1)

    idxsort = gspc.idxsort
    numg = gspc.size_g
    cart_g = gspc.g_cart[:, idxsort]

    if cart_g.ndim == 3:
        cart_g = cart_g.reshape(cart_g.shape[0], cart_g.shape[-1])
    gtau = coords_cart_all.T @ cart_g
    omega = gspc.reallat_cellvol

    l_v_ion = []
    for sp in crystal.l_atoms:
        v_ion_sp, rho_core_sp = loc_generate_pot_rhocore(sp, gspc, multiply_sf=False)
        l_v_ion.append(v_ion_sp)

    rho_tot = rho._data.sum(axis=0)
    rho = rho_tot[rho.gspc.idxsort] / np.prod(rho.gspc.grid_shape)

    v_loc = np.zeros((tot_num, numg))
    for isp in range(num_typ):
        v_loc[labels == isp] = np.real(l_v_ion[isp].data)
    v_loc = v_loc[:,idxsort]
    fact = 2 if gamma_only else 1
    vrho = np.multiply(v_loc, (np.imag(np.exp(1j*gtau)*rho)/RYDBERG))
    l_force = np.real(vrho@cart_g.T*omega*fact)

    if l_force.ndim==3:
        l_force = l_force[0]
    if dftcomm.pwgrp_intra!=None:
        l_force = dftcomm.pwgrp_intra.allreduce(l_force)
    return l_force
