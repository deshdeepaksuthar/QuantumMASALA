import numpy as np

from pylibxc import LibXCFunctional
import pylibxc.flags as xc_flags

from qtm.crystal import Crystal
from qtm.containers import FieldGType
from qtm.pseudo import loc_generate_pot_rhocore
from qtm.pot import xc
from qtm.pot.xc import set_threshold, _get_sigma
from qtm.pot.utils import fieldg_grad
from qtm.config import NDArray, CUPY_INSTALLED
from qtm.dft import DFTCommMod


def stress_xc(dftcomm: DFTCommMod,
              crystal: Crystal,
              rho: FieldGType,
              ) -> NDArray:
    """Exchange-correlation stress tensor, shape (3, 3), in Hartree/Bohr^3.

    The LibXC functional is read from the pseudopotentials of ``crystal``.
    """
    gspc = rho.gspc
    omega = crystal.reallat.cellvol

    ## Core charge density for the non-linear core correction
    rho_core = type(rho).zeros(1)
    for sp in crystal.l_atoms:
        _, rho_core_sp = loc_generate_pot_rhocore(sp, gspc)
        rho_core += rho_core_sp

    libxc_func = xc.get_libxc_func(crystal)

    ## XC potential and energy
    v_xc, en_xc = xc.compute(rho, rho_core, *libxc_func)

    ## Gradient-correction (GGA) contribution:
    ## sum_r v_sigma(r) grad(rho)(r) (x) grad(rho)(r)   (only spin channel 0)
    numspin = rho.shape[0]
    l_xcfunc = set_threshold([LibXCFunctional(name, numspin) for name in libxc_func])
    GGA_stress = np.zeros((3, 3))
    l_gga = [xcfunc for xcfunc in l_xcfunc
             if xcfunc.get_family() in [xc_flags.XC_FAMILY_GGA, xc_flags.XC_FAMILY_MGGA]]
    if l_gga:
        rhoaux = rho + (1.0 / numspin) * rho_core
        xc_inp = {"rho": np.copy(np.abs(rho.to_r().data).T, "C"),
                  "sigma": np.copy(_get_sigma(rhoaux).data.T, "C")}
        if CUPY_INSTALLED:
            import cupy as cp
            for key, val in xc_inp.items():
                xc_inp[key] = val.get() if isinstance(val, cp.ndarray) else val
        grad_rho_r_T = fieldg_grad(rho).to_r()[0]._data.T
        grad_rho_tensor = np.einsum("ij, ik->ijk", grad_rho_r_T, grad_rho_r_T)
        for xcfunc in l_gga:
            vsigma = np.asarray(xcfunc.compute(xc_inp)["vsigma"], like=gspc.g_cryst)
            vsigma = vsigma.T.reshape((-1, gspc.size_r))[0]
            GGA_stress = GGA_stress + np.sum(grad_rho_tensor * vsigma.reshape(-1, 1, 1), axis=0)

    rho_r = rho.to_r()
    size_r = gspc.size_r
    if dftcomm.pwgrp_intra is not None:
        GGA_stress = dftcomm.pwgrp_intra.allreduce(GGA_stress)
        rho_r = gspc.allgather_r(rho_r._data)
        v_xc = gspc.allgather_r(v_xc._data)
        size_r = gspc.gspc_glob.size_r
    diag_xc_r = np.real(np.sum(v_xc*np.conj(rho_r))*gspc.reallat_dv)
    diag_xc = (diag_xc_r-en_xc)
    stress_xc = np.eye(3)*diag_xc
    stress_xc /= omega
    # d|grad rho|^2/d(strain) = 2 grad rho (x) grad rho; size_r turns the grid sum into a cell average
    stress_xc += 2*np.real(GGA_stress)/size_r
    return stress_xc
