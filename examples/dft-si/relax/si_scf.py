import numpy as np
from qtm.constants import RYDBERG
from qtm.lattice import RealLattice
from qtm.crystal import BasisAtoms, Crystal
from qtm.pseudo import UPFv2Data
from qtm.kpts import gen_monkhorst_pack_grid
from qtm.gspace import GSpace
from qtm.mpi import QTMComm
from qtm.dft import DFTCommMod, scf

from qtm.io_utils.dft_printers import print_eigenvalues, print_scf_status, silent_printer

from qtm.logger import qtmlogger
from qtm.relax import relax

# qtmconfig.fft_backend = "mkl_fft"

from qtm.config import MPI4PY_INSTALLED
if MPI4PY_INSTALLED:
    from mpi4py.MPI import COMM_WORLD
else:
    COMM_WORLD = None

comm_world = QTMComm(COMM_WORLD)

# Only k-pt parallelization:
dftcomm = DFTCommMod(comm_world, comm_world.size, 1)
# Only band parallelization:
# dftcomm = DFTCommMod(comm_world, 1, 1)

# Lattice
reallat = RealLattice.from_alat(
    alat=10.2, a1=[-0.5, 0.0, 0.5], a2=[0.0, 0.5, 0.5], a3=[-0.5, 0.5, 0.0]  # Bohr
)

# Atom Basis
si_oncv = UPFv2Data.from_file("../Si_ONCV_PBE-1.2.upf")
si_atoms = BasisAtoms(
    "si",
    si_oncv,
    28.086,
    reallat,
    np.array([[0.875, 0.875, 0.875], [0.120, 0.125, 0.125]]).T,
    # np.array([[0.875, 0.875, 0.875], [0.125, 0.125, 0.125]]).T,
)

crystal = Crystal(reallat, [si_atoms])  # Represents the crystal


# Generating k-points from a Monkhorst Pack grid (reduced to the crystal's IBZ)
mpgrid_shape = (4, 4, 4)
mpgrid_shift = (True, True, True)
kpts = gen_monkhorst_pack_grid(crystal, mpgrid_shape, mpgrid_shift)

# -----Setting up G-Space of calculation-----
ecut_wfn = 25 * RYDBERG
ecut_rho = 4 * ecut_wfn
grho = GSpace(crystal.recilat, ecut_rho)
gwfn = grho

numbnd = crystal.numel // 2 + 2  # Ensure adequate # of bands if system is not an insulator
conv_thr = 1e-8 * RYDBERG
diago_thr_init = 1e-2 * RYDBERG


tot_num = np.sum([sp.numatoms for sp in crystal.l_atoms])
constraint=np.ones(tot_num)
smear_typ = 'gauss'
e_temp = 1E-2 * RYDBERG
out = relax(dftcomm=dftcomm,
            constraint=constraint,
            crystal=crystal,
            kgrid=mpgrid_shape,
            kshift=mpgrid_shift ,
            ecut_wfn=ecut_wfn,
            numbnd=numbnd,
            is_spin=False,
            is_noncolin=False,
            use_symm=True,
            symm_rho=True,
            rho_start=None,
            occ_typ='smear',
            mix_beta=0.7,
            conv_thr=conv_thr, diago_thr_init=diago_thr_init,
            iter_printer=silent_printer)
            # iter_printer=print_scf_status)

cryst_final, en_final=out

print("cryst_final", [sp.r_alat for sp in cryst_final.l_atoms])
