from typing import Sequence

import numpy as np

from qtm.crystal import Crystal
from qtm.config import NDArray
from qtm.dft import DFTCommMod
from qtm.mpi import scatter_slice
from qtm.pseudo import NonlocGenerator
from qtm.logger import qtmlogger


@qtmlogger.time("force:nonlocal")
def force_nonloc(dftcomm: DFTCommMod,
                 numbnd: int,
                 wavefun: tuple,
                 crystal: Crystal,
                 l_nloc: Sequence[NonlocGenerator] | None = None,
                 ) -> NDArray:
    """Nonlocal pseudopotential force, shape (numatoms, 3), in Hartree/Bohr.

    ``l_nloc``, if given, is one ``NonlocGenerator`` per species of
    ``crystal.l_atoms`` (e.g. the ones built for the SCF), used instead of
    building them here. ``None`` (default) builds them.
    """
    assert isinstance(numbnd, int)
    l_atoms = crystal.l_atoms
    tot_atom = sum(sp.numatoms for sp in l_atoms)

    ## Band parallelization only without G-space parallelization
    if dftcomm.pwgrp_intra is None:
        with dftcomm.kgrp_intra as comm:
            band_slice = scatter_slice(numbnd, comm.size, comm.rank)
    else:
        band_slice = np.arange(numbnd)

    ## The generators depend only on the species and the wavefunction G-space
    ## (shared by all k-points), so they are built once.
    if l_nloc is None:
        gwfn = wavefun[0][0].gkspc.gwfn
        l_nloc = [NonlocGenerator(sp, gwfn) for sp in l_atoms]
    elif len(l_nloc) != len(l_atoms):
        raise ValueError(f"'l_nloc' must have one entry per species: got {len(l_nloc)}, "
                         f"expected {len(l_atoms)}")

    force_nl = np.zeros((tot_atom, 3))
    for wfn in wavefun:
        for k_wfn in wfn:
            gkspace = k_wfn.gkspc
            evc = k_wfn.evc_gk[band_slice].data.T          # (ngk, nbnd)
            occ = k_wfn.occ[band_slice]

            ## conj((k+G)_x psi(k+G)) for x = 0, 1, 2: shape (3, ngk, nbnd), same for all species
            conj_gk_evc = np.conj(gkspace.gk_cart[:, :, None] * evc[None, :, :])

            atom_start = 0
            for sp, nloc in zip(l_atoms, l_nloc):
                nat = sp.numatoms
                vkb, dij = nloc.gen_vkb_dij(gkspace)[:2]
                vkb = vkb.data                                # (nat * nproj, ngk)
                nproj = vkb.shape[0] // nat

                ## <beta|(k+G)|psi>: shape (nat * nproj, nbnd, 3), as three BLAS matmuls
                GbetaPsi = np.stack([vkb @ conj_gk_evc[x] for x in range(3)], axis=-1)
                GbetaPsi = dftcomm.image_comm.allreduce(GbetaPsi)

                ## sum_j D_ij <beta_j|psi> f_n, with each atom's own (nproj x nproj) block of D
                dij_atoms = np.stack([dij[a*nproj:(a+1)*nproj, a*nproj:(a+1)*nproj].T
                                      for a in range(nat)])
                betaPsi = (np.conj(vkb) @ (evc * occ)).reshape(nat, nproj, -1)
                betaPsi = dftcomm.image_comm.allreduce(dij_atoms @ betaPsi)
                betaPsi = betaPsi.reshape(nat * nproj, -1)

                ## Sum over projectors and bands of each atom
                V_NL_Psi = (GbetaPsi * betaPsi[:, :, None]).reshape(nat, -1, 3).sum(axis=1)
                force_nl[atom_start:atom_start + nat] -= 2 * k_wfn.k_weight * np.imag(V_NL_Psi)
                atom_start += nat

    force_nl = dftcomm.image_comm.allreduce(force_nl)
    force_nl /= dftcomm.image_comm.size
    return force_nl
