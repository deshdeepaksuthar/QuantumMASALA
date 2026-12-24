import numpy as np

from qtm.crystal import Crystal
from qtm.gspace import GSpace
from qtm.containers.field import FieldGType
from qtm.config import NDArray
from qtm.dft import DFTCommMod


from . import stress_ewald, stress_l, stress_kinetic, stress_hartree, stress_nl, stress_xc
from qtm.constants import HA_KBAR, RYDBERG_HART

#Ewald input, crystal, GSpace, gamma_only(optional)
#Hartree input rho, gspace, gamma_only(optional)
#kinetic input crystal, wfn_k_group
# local inputs, crystal, gspc, rho, gamma_only
# xc inputs crystal, gspc, rho
#non local inputs wavefun, crysal


def stress(dftcomm: DFTCommMod,
            crystal: Crystal,
           rho: FieldGType,
           numbnd: int,
           wfn_k_group: tuple,
           gamma_only: bool=False,
           verbose: bool=False,
           unit: str = 'Ha/bohr**3'
           )->NDArray:
    """Total stress tensor (3, 3) and pressure (trace/3).

    Computed in Hartree/Bohr^3; ``unit`` selects the returned units:
    'Ha/bohr**3' (default), 'Ry/bohr**3' or 'kbar'."""
    if unit not in ('Ha/bohr**3', 'Ry/bohr**3', 'kbar'):
        raise ValueError("unit should be one of 'Ha/bohr**3', 'Ry/bohr**3' or 'kbar'")

    ##summation of all the stresses

    ewald_stress = stress_ewald(dftcomm=dftcomm,
                              crystal=crystal,
                              gspc=rho.gspc,
                              gamma_only=gamma_only)

    local_stress = stress_l(dftcomm=dftcomm,
                          crystal=crystal,
                          rho=rho,
                          gamma_only=gamma_only)

    kinetic_stress = stress_kinetic(dftcomm=dftcomm,
                                  numbnd=numbnd,
                                  crystal=crystal,
                                  wfn_k_group=wfn_k_group)

    hartree_stress = stress_hartree(dftcomm=dftcomm,
                                  rho=rho,
                                  )

    nonlocal_stree = stress_nl(dftcomm=dftcomm,
                            crystal=crystal,
                            numbnd=numbnd,
                            wavefun=wfn_k_group,)

    xc_stress= stress_xc(dftcomm=dftcomm,
                         crystal=crystal,
                         rho=rho)

    stress_total_unsym=ewald_stress+local_stress+kinetic_stress+hartree_stress+nonlocal_stree+xc_stress

    stress_total=crystal.symm.symmetrize_matrix(stress_total_unsym)

    with dftcomm.image_comm as comm:
        if comm.rank==0 and verbose:
            print("stress ewald", ewald_stress)
            print("local stress", local_stress)
            print("kinetic stress", kinetic_stress)
            print("har stress", hartree_stress)
            print("non local stress", nonlocal_stree)
            print("xc stress", xc_stress)
            print("stress before symmetrization", stress_total_unsym)
            print("stress after symmetrization", stress_total)

    if unit == 'Ry/bohr**3':
        stress_total = stress_total/RYDBERG_HART
    elif unit == 'kbar':
        stress_total = stress_total*HA_KBAR
    total_presure=np.trace(stress_total)/3
    return stress_total, total_presure
