from typing import Sequence

import numpy as np
from scipy.special import erf

from qtm.crystal import Crystal
from qtm.crystal.basis_atoms import BasisAtoms
from qtm.gspace import GSpace
from qtm.containers.field import FieldGType
from qtm.dft import DFTCommMod
from qtm.pseudo.loc import _sph2pw, _simpson_old
from qtm.logger import qtmlogger



def _vloc_g(sp: BasisAtoms, gspc: GSpace) -> np.ndarray:
    """Local pseudopotential of species ``sp`` on the G-vectors of ``gspc``,
    without structure factor: the same values as the ``v_ion`` returned by
    ``loc_generate_pot_rhocore(sp, gspc, multiply_sf=False)``.

    The force needs neither the core charge nor the structure factor that
    routine also builds, and v(G) depends only on |G|: the radial integral is
    done once per shell of equal |G| instead of once per G-vector.
    """
    upfdata = sp.ppdata
    valence = upfdata.z_valence
    r = np.asarray(upfdata.r)
    r_ab = np.asarray(upfdata.r_ab)
    vloc = np.asarray(upfdata.vloc)

    g_norm2 = np.asarray(gspc.g_norm2)
    # G-vectors in one shell differ only by rounding error in |G|^2
    g2_shell, shell_of_g = np.unique(np.round(g_norm2, 10), return_inverse=True)
    g_shell = np.sqrt(g2_shell)

    f_times_r2 = ((vloc * r + valence * erf(r)) * r).reshape(1, -1)
    v_shell = np.real(_sph2pw(r, r_ab, f_times_r2, g_shell)[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        v_shell -= valence * np.exp(-g2_shell / 4) / g2_shell
    v_g = v_shell[shell_of_g.reshape(-1)]
    if gspc.has_g0:
        v_g[0] = _simpson_old(r * (r * vloc + valence), r_ab)
    return v_g * (4 * np.pi / gspc.reallat_cellvol)


@qtmlogger.time("force:local")
def force_local(dftcomm: DFTCommMod,
                crystal: Crystal,
                gspc: GSpace, # redundant as rho is provided
                rho: FieldGType,
                gamma_only: bool=False,
                atom_chunk: int=64,
                v_ion: Sequence[FieldGType | np.ndarray] | None=None):
    """Local pseudopotential force, shape (numatoms, 3), in Hartree/Bohr:
    F_a = omega * sum_G G v_s(G) Im(exp(i G.tau_a) rho(G)).

    ``atom_chunk`` atoms are processed at a time, which bounds the memory of
    the (atoms x G-vectors) phase array.

    ``v_ion``, if given, is the local potential of each species of
    ``crystal.l_atoms`` on ``gspc``, without structure factor, i.e.
    ``[loc_generate_pot_rhocore(sp, gspc, multiply_sf=False)[0] for sp in crystal.l_atoms]``.
    It is used instead of computing the potentials here. ``None`` (default)
    computes them.
    """
    l_atoms = crystal.l_atoms
    if v_ion is not None and len(v_ion) != len(l_atoms):
        raise ValueError(f"'v_ion' must have one entry per species: got {len(v_ion)}, "
                         f"expected {len(l_atoms)}")

    idxsort = gspc.idxsort
    cart_g = gspc.g_cart[:, idxsort]
    if cart_g.ndim == 3:
        cart_g = cart_g.reshape(cart_g.shape[0], cart_g.shape[-1])
    fact = 2 if gamma_only else 1

    ## Total (spin-summed) density, in the same G order as cart_g
    rho_g = rho._data.sum(axis=0)[rho.gspc.idxsort].reshape(-1) / np.prod(rho.gspc.grid_shape)

    l_force = np.zeros((sum(sp.numatoms for sp in l_atoms), 3))
    atom_start = 0
    for isp, sp in enumerate(l_atoms):
        if v_ion is None:
            v_sp = _vloc_g(sp, gspc)
        else:
            v_sp = np.real(np.asarray(getattr(v_ion[isp], "data", v_ion[isp]))).reshape(-1)
        v_rho = v_sp[idxsort] * rho_g
        r_cart = np.asarray(sp.r_cart)
        for start in range(0, sp.numatoms, atom_chunk):
            stop = min(start + atom_chunk, sp.numatoms)
            gtau = r_cart[:, start:stop].T @ cart_g
            l_force[atom_start + start:atom_start + stop] = np.imag(np.exp(1j * gtau) * v_rho) @ cart_g.T
        atom_start += sp.numatoms
    l_force *= gspc.reallat_cellvol * fact

    if dftcomm.pwgrp_intra is not None:
        l_force = dftcomm.pwgrp_intra.allreduce(l_force)
    return l_force
