import numpy as np

from qtm.crystal import Crystal
from qtm.gspace import GSpace
from qtm.containers.field import FieldGType
from qtm.constants import RYDBERG
from qtm.dft import DFTCommMod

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

    #setting up G space characteristics
    idxsort = gspc.idxsort
    numg = gspc.size_g
    cart_g = gspc.g_cart[:, idxsort]
    if cart_g.ndim == 3:
        cart_g = cart_g.reshape(cart_g.shape[0], cart_g.shape[-1])
    gtau = coords_cart_all.T @ cart_g
    omega = gspc.reallat_cellvol


    # XXX manually compute v_loc
    grho = gspc
    gwfn = grho
    from qtm.pot import hartree, xc, ewald
    from qtm.pseudo import loc_generate_pot_rhocore
    from qtm.containers import FieldGType, FieldRType, get_FieldG
    FieldG_rho: FieldGType = get_FieldG(grho)
    v_ion, rho_core = FieldG_rho.zeros(()), FieldG_rho.zeros(1)

    v_hart, e_hartree = hartree.compute(rho)
    l_v_ion = []

    g_cryst = grho.g_cryst
    FieldG: type[FieldGType] = get_FieldG(grho)

    for sp in crystal.l_atoms:
        struct_fac = FieldG(np.zeros(g_cryst.shape[1], dtype=np.complex128))
        for i in range(sp.r_cryst.shape[1]):
            struct_fac += np.exp(-2j * np.pi * (sp.r_cryst[:, i] @ g_cryst))
        v_ion_sp, rho_core_sp = loc_generate_pot_rhocore(sp, grho)
        v_ion += v_ion_sp
        print(np.shape(struct_fac.data))
        print(np.shape(v_ion_sp.data))
        assert(False)
        l_v_ion.append(v_ion_sp*struct_fac*np.prod(grho.grid_shape))
        rho_core += rho_core_sp
    v_ion = v_ion.to_r()
    libxc_func = xc.get_libxc_func(crystal)
    print(libxc_func)
    v_xc, e_xc = xc.compute(rho, rho_core, *libxc_func)
    v_loc = v_ion + v_hart + v_xc
    v_loc /= np.prod(gwfn.grid_shape)
    print(v_loc.shape)
    # XXX end compute v_loc
    vloc = v_loc


    rho = rho._data[0, rho.gspc.idxsort]/np.prod(rho.gspc.grid_shape)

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
