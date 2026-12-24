import numpy as np
import matplotlib.pyplot as plt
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
dt = 10  # Hartree atomic time units (~0.0242 fs)
max_t = steps*dt
T_init = 300
e_temp = 1e-2
nu = 0.5

rmax = np.array([0.5, 0.5, 0.5])

vel_init = None
from time import perf_counter

initial_time=perf_counter()
res = ion_dynamics(dftcomm, crystal, VelocityVerlet(dt=dt, temperature=T_init),
                  steps, kpts, grho, gwfn, numbnd,
                  is_spin=False, is_noncolin=False, vel_init=vel_init,
                  occ_typ='fixed',
)
coords, vel = res.coords[-1], res.vel[-1]
time_MD, temperature, energy = res.time, res.temperature, res.energy_tot
msd, vacf = get_msd(res.coords), get_vacf(res.vel)
RDF_data = rdf(crystal, res.coords, rmax, 1000)
# print(out)
print("done")
time_MD = time_MD * t_HART * 1e12  # time_MD is in Hartree atomic time units; convert to ps

r, g_r=RDist(crystal, coords, rmax, 1000)
plt.figure()
plt.plot(r, g_r)
plt.xlabel('Distance (Bohr)')
plt.ylabel('g(r)')
plt.title('Radial Distribution Function')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig('RDF_final.png')
# -----Running SCF calculation-----


final_time=perf_counter()
print("The time taken is", final_time-initial_time)
print("Approx time per iteration", (final_time-initial_time)/steps)

##PLotting the Temperature
plt.plot(time_MD, temperature)
plt.xlabel('Time (ps)')
plt.ylabel('Temperature')
plt.title('Temperature vs Time')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig('Temperature_vs_Time_big.png')

##Plotting the Energy
##new plot
plt.figure()
plt.plot(time_MD, energy)
plt.xlabel('Time (ps)')
plt.ylabel('Energy')
plt.title('Total Energy vs Time')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig('Energy_vs_Time_big.png')

##Plotting the MSD
plt.figure()
plt.plot(time_MD, msd)
plt.xlabel('Time (ps)')
plt.ylabel('MSD')
plt.title('Mean Square Displacement vs Time')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig('MSD_vs_Time_big.png')

##Plotting the VACF
plt.figure()
plt.plot(time_MD, vacf)
plt.xlabel('Time (ps)')
plt.ylabel('VACF')
plt.title('Velocity Autocorrelation Function vs Time')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig('VACF_vs_Time_big.png')


##Plotting the RDF
r_in, RDF_mean, RDF_std=RDF_data
plt.figure()
plt.fill_between(r_in, RDF_mean - RDF_std, RDF_mean + RDF_std, alpha=0.2, label='Error Range')
plt.xlabel('Distance (Bohr)')
plt.ylabel('g(r)')
plt.title('Radial Distribution Function with Error Bars')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig('RDF_with_error_bars_big.png')


##Saving as txt files
np.savetxt(f"time_big_nve.txt", time_MD)
np.savetxt(f"temperature_big_nve.txt", temperature)
np.savetxt(f"energy_big_nve.txt", energy)
tot_atom=coords.shape[0]
np.savetxt(f"msd_big_nve.txt", msd)
np.savetxt(f"vacf_big_nve.txt", vacf)
with open(f"final_output_nve.txt", "w") as f:
    f.write(f"Final coordinates:\n")
    for i in range(tot_atom):
         f.write(f"Atom {i+1}: {coords[i]}\n")
    f.write(f"Final velocities:\n")
    for i in range(tot_atom):
        f.write(f"Atom {i+1}: {vel[i]}\n")

print("SCF Routine has exited")
print(qtmlogger)
