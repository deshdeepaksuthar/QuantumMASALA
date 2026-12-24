import numpy as np
import matplotlib.pyplot as plt
import time
"""
This example file demonstrates the usage of G-space parallelization in QuantumMASALA.

The code performs a self-consistent field (SCF) calculation for a silicon supercell.

The main steps of the code are as follows:
1. Import necessary modules and libraries.
2. Set up the communication world for parallelization.
3. Define the lattice and atom basis for the crystal.
4. Generate the supercell based on the specified size.
5. Generate k-points using a Monkhorst Pack grid.
6. Set up the G-Space for the calculation.
7. Perform the SCF calculation using the specified parameters.
8. Print the SCF convergence status and results.

Example usage:
python si_scf_supercell.py <supercell_size>

Parameters:
- supercell_size: The size of the supercell in each dimension.

Output:
- SCF convergence status and results.

"""
from qtm.constants import RYDBERG, t_HART
from qtm.lattice import RealLattice
from qtm.crystal import BasisAtoms, Crystal
from qtm.mpi.gspace import DistGSpace
from qtm.pseudo import UPFv2Data
from qtm.kpts import gen_monkhorst_pack_grid
from qtm.gspace import GSpace
from qtm.mpi import QTMComm
from qtm.dft import DFTCommMod, scf
from qtm.pot.force import force, force_ewald, force_local, force_nonloc
from qtm.MD import ion_dynamics, VelocityVerlet, Andersen
from qtm.utils import msd as get_msd, vacf as get_vacf, rdf
from qtm.utils import RDist

from qtm.io_utils.dft_printers import print_scf_status

import argparse

from qtm.config import qtmconfig
from qtm.logger import qtmlogger

# qtmconfig.fft_backend = "pyfftw"
qtmconfig.set_gpu(False)

from qtm.config import MPI4PY_INSTALLED
if MPI4PY_INSTALLED:
    from mpi4py.MPI import COMM_WORLD
else:
    COMM_WORLD = None

comm_world = QTMComm(COMM_WORLD)
# Only G-space parallelization
# K-point and/or band parallelization along with G-space parallelization is currently broken.
dftcomm = DFTCommMod(comm_world, 1, comm_world.size)

parser = argparse.ArgumentParser()
parser.add_argument("supercell_size", help="Side length of the supercell", type=int)

args = parser.parse_args()
supercell_size = args.supercell_size

alat=10.2612
# Lattice
reallat = RealLattice.from_alat(
    alat, a1=[1, 0, 0], a2=[0, 1, 0], a3=[0, 0, 1]  # Bohr
)

# Atom Basis
si_oncv = UPFv2Data.from_file("Si_ONCV_PBE-1.2.upf")

si_atoms = BasisAtoms.from_alat(
    "si",
    si_oncv,
    28.086,
    reallat,
    np.array([[0,0,0],[0.5, 0.5, 0],[0, 0.5, 0.5],[0.5, 0, 0.5], [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75], [0.75, 0.75, 0.25]]),
)

crystal_unit = Crystal(reallat, [si_atoms])
crystal_supercell=crystal_unit.gen_supercell([supercell_size] * 3)
r_alat_supercell=crystal_supercell.l_atoms[0].r_alat.T
r_cart_supercell=crystal_supercell.l_atoms[0].r_cart.T

if dftcomm.image_comm.rank==0:
    print("the original coordinates are\n", r_alat_supercell, "\n")
    print("the original coordinates in cartesian are\n", r_cart_supercell, "\n")

crystal=crystal_supercell  # Represents the crystal

# Generating k-points from a Monkhorst Pack grid (reduced to the crystal's IBZ)
mpgrid_shape = (1, 1, 1)
mpgrid_shift = (False, False, False)
kpts = gen_monkhorst_pack_grid(crystal, mpgrid_shape, mpgrid_shift)

# -----Setting up G-Space of calculation-----
ecut_wfn = 25 * RYDBERG
ecut_rho = 4 *ecut_wfn
grho_serial = GSpace(crystal.recilat, ecut_rho)

# If G-space parallelization is not required, use the serial G-space object
if dftcomm.n_pwgrp == dftcomm.image_comm.size:
    grho = grho_serial
else:
    grho = DistGSpace(comm_world, grho_serial)
gwfn = grho

numbnd = int(1.2*(crystal.numel // 2)) # Ensure adequate # of bands if system is not an insulator
conv_thr = 1E-8 * RYDBERG
diago_thr_init = 1E-4 * RYDBERG

##Smearing
steps=50
dt=30
mixing_beta=0.3
max_t=steps*dt
T_init=300
smear_typ='gauss'
e_temp=1E-2 * RYDBERG
occ_typ='smear'
vel_init = None  # random velocities, rescaled by the MD driver to T_init


smear_print=1 if smear_typ=='gauss' else 0
occ_print=1 if occ_typ=='smear' else 0

if dftcomm.image_comm.rank==0: 
    print("nstep=", steps)
    print("\ndt=", dt)
    print("\necutwfc=", ecut_wfn)
    print("\nocc_typ=", occ_print)
    print("\nsmear_typ=", smear_print)
    print("\ne_temp=", e_temp)
    print("\nconv_thr=", conv_thr)
    print("\ndiago_thr_init=", diago_thr_init)
    print("\nmixing_beta=", mixing_beta)
    print("\nnumbnd=", numbnd)
    print("\ninitialtemp=", T_init)

rmax=np.array([0.5, 0.5, 0.5])
r, g_r=RDist(crystal, r_cart_supercell, rmax, 1000)
plt.figure()
plt.plot(r, g_r)
plt.xlabel('Distance (Bohr)')
plt.ylabel('g(r)')
plt.title('Radial Distribution Function')
plt.legend(f"each time step represents {dt} atomic units")
plt.savefig('RDF_initial.png')
# -----Running SCF calculation-----

from time import perf_counter

initial_time=perf_counter()

res = ion_dynamics(dftcomm, crystal, VelocityVerlet(dt=dt, temperature=T_init),
                  steps, kpts, grho, gwfn, numbnd,
                  is_spin=False, is_noncolin=False, vel_init=vel_init,
                  symm_rho=False,
                  rho_start=None,
                  occ_typ='smear',
                  smear_typ='gauss',
                  e_temp=1E-2 * RYDBERG,
                  conv_thr=conv_thr,
                  diago_thr_init=diago_thr_init,
                  iter_printer=print_scf_status,
)
coords, vel = res.coords[-1], res.vel[-1]
time_MD, temperature, energy = res.time, res.temperature, res.energy_tot
msd, vacf = get_msd(res.coords), get_vacf(res.vel)
RDF_data = rdf(crystal, res.coords, rmax, 1000)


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