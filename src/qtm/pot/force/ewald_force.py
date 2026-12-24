from scipy.special import erfc
import numpy as np
from qtm.crystal import Crystal
from qtm.gspace import GSpace
from qtm.constants import PI
from qtm.dft import DFTCommMod
from qtm.pot.ewald_rvecs import transgen
from qtm.logger import qtmlogger

EWALD_ERR_THR = 1e-6  # TODO: In quantum masala ewald energy code it is set to 1e-7


@qtmlogger.time('force:ewald')
def force_ewald(
        dftcomm: DFTCommMod,
        crystal: Crystal,
        gspc: GSpace,
        gamma_only: bool = False) -> np.ndarray:
    r"""Ewald (ion-ion) force on each atom, shape (numatoms, 3), in Hartree/Bohr.

    The sum is split with a Gaussian of width set by ``alpha`` (``eta = sqrt(alpha)``)
    into a reciprocal-space part,

    $$F^L_i = \frac{4\pi}{\Omega} Z_i \sum_{G\neq 0} G \frac{e^{-G^2/4\alpha}}{G^2}
              \,\mathrm{Im}\big(e^{iG\cdot\tau_i} \sum_j Z_j e^{-iG\cdot\tau_j}\big),$$

    and a real-space part over neighbours within ``rmax``,

    $$F^S_i = -\sum_{j,L}' Z_i Z_j \Big(\frac{\mathrm{erfc}(\eta r)}{r}
              + \frac{2\eta}{\sqrt{\pi}} e^{-\eta^2 r^2}\Big) \frac{\vec r}{r^2},
              \quad \vec r = L - (\tau_i - \tau_j).$$
    """
    l_atoms = crystal.l_atoms
    reallat = crystal.reallat
    alat = reallat.alat
    latvec = np.array(reallat.axes_alat)
    valence_all = np.repeat([sp.ppdata.valence for sp in l_atoms], [sp.numatoms for sp in l_atoms])
    coords_cart_all = np.concatenate([sp.r_cart for sp in l_atoms], axis=1)
    tot_atom = coords_cart_all.shape[1]

    ## Largest alpha (in steps of 0.1 from 2.8) whose error bound is below the threshold
    alpha = 2.8
    while 2 * np.sum(valence_all)**2 * np.sqrt(alpha / PI) * erfc(np.sqrt(gspc.ecut / 2 / alpha)) > EWALD_ERR_THR:
        alpha -= 0.1
        if alpha < 0:
            raise ValueError("'alpha' cannot be set for ewald energy calculation; estimated error too large")
    eta = np.sqrt(alpha)

    ## ----- Reciprocal-space part -----
    g_cart = np.asarray(gspc.g_cart)
    use_g = np.linalg.norm(g_cart, axis=0) > 1e-5
    fact = 4 if gamma_only else 2
    ## G and -G contribute equally to the force. On a full (serial) G-sphere,
    ## keep one G of each pair and double its weight, as is done for gamma_only.
    if not gamma_only and dftcomm.pwgrp_intra is None:
        m1, m2, m3 = np.asarray(gspc.g_cryst)
        half = (m3 > 0) | ((m3 == 0) & (m2 > 0)) | ((m3 == 0) & (m2 == 0) & (m1 > 0))
        if 2 * np.count_nonzero(half) == np.count_nonzero(use_g):
            use_g = half
            fact *= 2
    g_cart = g_cart[:, use_g]
    gg = np.sum(g_cart**2, axis=0)

    ## Phases exp(i G.tau_a), computed in chunks of atoms to bound memory; kept
    ## for the second pass if they fit in 1 GiB, otherwise recomputed.
    atom_chunk = max(1, 2**28 // (16 * max(g_cart.shape[1], 1)))
    chunks = [slice(i, min(i + atom_chunk, tot_atom)) for i in range(0, tot_atom, atom_chunk)]
    keep = 16 * tot_atom * g_cart.shape[1] <= 2**30

    def phases(sl):
        return np.exp(1j * (coords_cart_all[:, sl].T @ g_cart))

    ## Conjugate structure factor sum_j Z_j exp(i G.tau_j), times the Gaussian factor
    str_fac = np.zeros(g_cart.shape[1], dtype=np.complex128)
    kept = []
    for sl in chunks:
        ph = phases(sl)
        str_fac += valence_all[sl] @ ph
        if keep:
            kept.append(ph)
    str_fac *= np.exp(-gg / 4 / alpha) / gg

    F_L = np.zeros((3, tot_atom))
    for ichunk, sl in enumerate(chunks):
        ph = kept[ichunk] if keep else phases(sl)
        F_L[:, sl] = g_cart @ np.imag(ph * np.conj(str_fac)).T
    del kept
    F_L *= valence_all * fact * 2 * PI / reallat.cellvol
    if dftcomm.pwgrp_intra is not None:
        F_L = dftcomm.pwgrp_intra.allreduce(F_L)

    ## ----- Real-space part -----
    rmax = 5 / eta / alat
    trans = transgen(latvec=latvec, rmax=rmax)

    ## Pair separations tau_1 - tau_2 wrapped into the cell, cartesian in alat units: (3, N, N)
    frac = np.array(gspc.recilat.axes_tpiba) @ (coords_cart_all / alat)
    dfrac = frac[:, :, None] - frac[:, None, :]
    dfrac -= np.round(dfrac)
    dtau0 = np.tensordot(latvec, dfrac, axes=([0], [0]))

    ## One atom1 at a time, vectorized over atom2 and lattice vectors
    F_S = np.zeros((3, tot_atom))
    for atom1 in range(tot_atom):
        r = trans[None, :, :] - dtau0[:, atom1, :].T[:, None, :]   # (N, ntrans, 3)
        r_norm = np.linalg.norm(r, axis=2)
        mask = (r_norm < rmax) & (r_norm**2 > 1e-5)
        atom2 = np.nonzero(mask)[0]
        rr = r_norm[mask] * alat
        pair = valence_all[atom1] * valence_all[atom2] * (
            erfc(eta * rr) / rr + 2 * eta / np.sqrt(PI) * np.exp(-eta**2 * rr**2)) / rr**2
        F_S[:, atom1] = -pair @ (r[mask] * alat)

    return (F_S + F_L).T
