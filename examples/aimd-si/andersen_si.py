import numpy as np
import matplotlib.pyplot as plt
import time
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
parser.add_argument("nu", help="strength of the thermostat")

args = parser.parse_args()
supercell_size = args.supercell_size
nu=args.nu
nu=float(nu)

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

if dftcomm.image_comm.rank==0: print("the original coordinates are\n", r_alat_supercell, "\n")

crystal=crystal_supercell  # Represents the crystal

# Generating k-points from a Monkhorst Pack grid (reduced to the crystal's IBZ)
mpgrid_shape = (1, 1, 1)
mpgrid_shift = (False, False, False)
kpts = gen_monkhorst_pack_grid(crystal, mpgrid_shape, mpgrid_shift)

# -----Setting up G-Space of calculation-----
ecut_wfn = 15 * RYDBERG
ecut_rho = 4 *ecut_wfn
grho_serial = GSpace(crystal.recilat, ecut_rho)

# If G-space parallelization is not required, use the serial G-space object
if dftcomm.n_pwgrp == dftcomm.image_comm.size:
    grho = grho_serial
else:
    grho = DistGSpace(comm_world, grho_serial)
gwfn = grho

numbnd = max(int(1.2*(crystal.numel // 2)),8)
# Ensure adequate # of bands if system is not an insulator
conv_thr = 1E-8 * RYDBERG
diago_thr_init = 1E-4 * RYDBERG

##Smearing

steps=2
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

# rmax=np.array([0.5, 0.5, 0.5])
# r, g_r=RDist(crystal, r_cart_supercell, rmax, 1000)
# plt.figure()
# plt.plot(r, g_r)
# plt.xlabel('Distance (Bohr)')
# plt.ylabel('g(r)')
# plt.title('Radial Distribution Function')
# plt.legend(f"each time step represents {dt} atomic units")
# plt.savefig('RDF_initial.png')
# -----Running SCF calculation-----

from time import perf_counter

initial_time=perf_counter()

res = ion_dynamics(dftcomm, crystal, Andersen(dt=dt, temperature=T_init, nu=nu),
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
time_MD, temperature = res.time, res.temperature
ke, pe, energy = res.energy_kin, res.energy_pot, res.energy_tot
msd = get_msd(res.coords)

# with open(f"andersen_{nu}.txt", "w") as f:
#     f.write("\nThe temperature is\n")
#     f.write(str(temperature))
#     f.write("\nThe energy is\n")
#     f.write(str(energy))

final_time=perf_counter()
print("The time taken is", final_time-initial_time)
print("Approx time per iteration", (final_time-initial_time)/steps)
time_MD = time_MD * t_HART * 1e12  # time_MD is in Hartree atomic time units; convert to ps

##PLotting the Temperature
# plt.plot(time_MD, temperature)
# plt.xlabel('Time (ps)')
# plt.ylabel('Temperature')
# plt.title('Temperature vs Time')
# plt.legend(f"each time step represents {dt} atomic units")
# plt.savefig(f'Temperature_vs_Time_{nu}.png')
#
# ##Plotting the Energy
# ##new plot
# plt.figure()
# plt.plot(time_MD, energy)
# plt.plot(time_MD, ke)
# plt.plot(time_MD, pe)
# plt.xlabel('Time (ps)')
# plt.ylabel('Energy')
# plt.title('Energy vs Time')
# plt.legend(f"each time step represents {dt} atomic units")
# plt.savefig(f'Energy_vs_Time_{nu}.png')
#
# ##Plotting the MSD
# plt.figure()
# plt.plot(time_MD, msd)
# plt.xlabel('Time (ps)')
# plt.ylabel('MSD')
# plt.title('Mean Square Displacement vs Time')
# plt.legend(f"each time step represents {dt} atomic units")
# plt.savefig(f'MSD_vs_Time_big_{nu}.png')
#
#
# ##Saving as txt files
# np.savetxt(f"time_big_{nu}.txt", time_MD)
# np.savetxt(f"temperature_big_{nu}.txt", temperature)
# np.savetxt(f"energy_big_{nu}.txt", energy)
# np.savetxt(f"msd_big_{nu}.txt", msd)

# tot_atom=coords.shape[0]
# with open(f"final_output_{nu}.txt", "w") as f:
#     f.write(f"Final coordinates:\n")
#     for i in range(tot_atom):
#          f.write(f"Atom {i+1}: {coords[i]}\n")
#     f.write(f"Final velocities:\n")
#     for i in range(tot_atom):
#         f.write(f"Atom {i+1}: {vel[i]}\n")
#

print("SCF Routine has exited")
print(qtmlogger)
