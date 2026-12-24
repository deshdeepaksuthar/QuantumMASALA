import matplotlib.pyplot as plt
import numpy as np
from qtm.constants import RYDBERG, t_HART
from qtm.lattice import RealLattice
from qtm.crystal import BasisAtoms, Crystal
from qtm.pseudo import UPFv2Data
from qtm.kpts import gen_monkhorst_pack_grid
from qtm.gspace import GSpace
from qtm.mpi import QTMComm
from qtm.dft import DFTCommMod, scf

from qtm.io_utils.dft_printers import print_eigenvalues, print_scf_status, silent_printer

from qtm.logger import qtmlogger
from qtm.MD import ion_dynamics, VelocityVerlet, Andersen
from qtm.utils import msd as get_msd, vacf as get_vacf, rdf
from qtm.utils import RDist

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
si_oncv = UPFv2Data.from_file("Si_ONCV_PBE-1.2.upf")
si_atoms = BasisAtoms(
    "si",
    si_oncv,
    28.086,
    reallat,
    np.array([[0.875, 0.875, 0.875], [0.125, 0.125, 0.125]]).T,
)

crystal = Crystal(reallat, [si_atoms])  # Represents the crystal


# Generating k-points from a Monkhorst Pack grid (reduced to the crystal's IBZ)
mpgrid_shape = (1, 1, 1)
mpgrid_shift = (True, True, True)
kpts = gen_monkhorst_pack_grid(crystal, mpgrid_shape, mpgrid_shift)

# -----Setting up G-Space of calculation-----
ecut_wfn = 25 * RYDBERG
ecut_rho = 4 * ecut_wfn
grho = GSpace(crystal.recilat, ecut_rho)
gwfn = grho

numbnd = crystal.numel // 2  # Ensure adequate # of bands if system is not an insulator
conv_thr = 1e-8 * RYDBERG
diago_thr_init = 1e-2 * RYDBERG

steps = 500
dt = 30  # Hartree atomic time units (~0.0242 fs)
max_t = steps*dt
T_init = 300
e_temp = 1e-2
nu = 0.5

rmax = np.array([0.5, 0.5, 0.5])

vel_init = None
from time import perf_counter

initial_time=perf_counter()
res = ion_dynamics(dftcomm, crystal, Andersen(dt=dt, temperature=T_init, nu=nu),
                  steps, kpts, grho, gwfn, numbnd,
                  is_spin=False, is_noncolin=False, vel_init=vel_init,
                  occ_typ='fixed',
)
coords, vel = res.coords[-1], res.vel[-1]
time_MD, temperature = res.time, res.temperature
ke, pe, energy = res.energy_kin, res.energy_pot, res.energy_tot
msd = get_msd(res.coords)
# print(out)
datadir = "dat-andersen"
with open(f"{datadir}/andersen_{nu}.txt", "w") as f:
    f.write("\nThe temperature is\n")
    f.write(str(temperature))
    f.write("\nThe energy is\n")
    f.write(str(energy))

final_time=perf_counter()
print("The time taken is", final_time-initial_time)
print("Approx time per iteration", (final_time-initial_time)/steps)
time_MD = time_MD * t_HART * 1e12  # time_MD is in Hartree atomic time units; convert to ps

##PLotting the Temperature
plt.plot(time_MD, temperature)
plt.xlabel('Time (ps)')
plt.ylabel('Temperature')
plt.title('Temperature vs Time')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig(f'{datadir}/Temperature_vs_Time_{nu}.png')

##Plotting the Energy
##new plot
plt.figure()
plt.plot(time_MD, energy)
plt.plot(time_MD, ke)
plt.plot(time_MD, pe)
plt.xlabel('Time (ps)')
plt.ylabel('Energy')
plt.title('Energy vs Time')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig(f'{datadir}/Energy_vs_Time_{nu}.png')

##Plotting the MSD
plt.figure()
plt.plot(time_MD, msd)
plt.xlabel('Time (ps)')
plt.ylabel('MSD')
plt.title('Mean Square Displacement vs Time')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig(f'{datadir}/MSD_vs_Time_big_{nu}.png')


##Saving as txt files
np.savetxt(f"{datadir}/time_big_{nu}.txt", time_MD)
np.savetxt(f"{datadir}/temperature_big_{nu}.txt", temperature)
np.savetxt(f"{datadir}/energy_big_{nu}.txt", energy)
np.savetxt(f"{datadir}/msd_big_{nu}.txt", msd)

tot_atom=coords.shape[0]
with open(f"{datadir}/final_output_{nu}.txt", "w") as f:
    f.write(f"Final coordinates:\n")
    for i in range(tot_atom):
         f.write(f"Atom {i+1}: {coords[i]}\n")
    f.write(f"Final velocities:\n")
    for i in range(tot_atom):
        f.write(f"Atom {i+1}: {vel[i]}\n")


print("SCF Routine has exited")
print(qtmlogger)
