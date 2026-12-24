"""Fixed-cell relaxation of bulk Si with one atom displaced from its
equilibrium site, using the same ion_dynamics call as the MD examples.

Swap the driver to try the others: FIRE(), SteepestDescent(), or by name,
ion_dynamics(..., driver="fire", driver_kwargs=dict(fmax=1e-4)).
"""
import numpy as np
from qtm.constants import RYDBERG
from qtm.lattice import RealLattice
from qtm.crystal import BasisAtoms, Crystal
from qtm.pseudo import UPFv2Data
from qtm.kpts import gen_monkhorst_pack_grid
from qtm.gspace import GSpace
from qtm.mpi import QTMComm
from qtm.dft import DFTCommMod
from qtm.MD import ion_dynamics, BFGS, FIRE

from qtm.config import MPI4PY_INSTALLED
if MPI4PY_INSTALLED:
    from mpi4py.MPI import COMM_WORLD
else:
    COMM_WORLD = None

comm_world = QTMComm(COMM_WORLD)
dftcomm = DFTCommMod(comm_world, comm_world.size, 1)

reallat = RealLattice.from_alat(
    alat=10.2, a1=[-0.5, 0.0, 0.5], a2=[0.0, 0.5, 0.5], a3=[-0.5, 0.5, 0.0]  # Bohr
)
si_oncv = UPFv2Data.from_file("Si_ONCV_PBE-1.2.upf")
si_atoms = BasisAtoms(
    "si", si_oncv, 28.086, reallat,
    np.array([[0.875, 0.875, 0.875], [0.10, 0.125, 0.125]]).T,  # equilibrium: 0.125
)
crystal = Crystal(reallat, [si_atoms])

kpts = gen_monkhorst_pack_grid(crystal, (2, 2, 2), (False, False, False))
ecut_wfn = 25 * RYDBERG
grho = GSpace(crystal.recilat, 4 * ecut_wfn)
gwfn = grho
numbnd = crystal.numel // 2

res = ion_dynamics(dftcomm, crystal, FIRE(fmax=5e-6), 50,
                   kpts, grho, gwfn, numbnd,
                   is_spin=False, is_noncolin=False,
                   occ_typ='fixed', conv_thr=1e-10 * RYDBERG)

if comm_world.rank == 0:
    print("converged:", res.converged, "in", res.nsteps, "steps,",
          res.extra["scf_calls"], "SCF runs")
    print("final crystal coords:\n", res.crystal.l_atoms[0].r_cryst.T,
          "\n  ideal: [0.875 0.875 0.875], [0.125 0.125 0.125]")
    print("final energy (Ha):", res.energy_pot[-1])
    print("final forces (Ha/Bohr):\n", res.forces[-1])
