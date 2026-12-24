import numpy as np

from qtm.mpi.gspace import DistGSpace


def print_forces(crystal, forces):
    """Print forces (Hartree/Bohr, shape (numatoms, 3)) as pw.x does, in Ry/Bohr."""
    from qtm.constants import RYDBERG_HART

    forces = forces / RYDBERG_HART
    print()
    print("     Forces acting on atoms (cartesian axes, Ry/au):")
    print()
    iat = 0
    for ityp, atom_type in enumerate(crystal.l_atoms):
        for _ in range(atom_type.numatoms):
            fx, fy, fz = forces[iat]
            print(
                f"     atom {iat + 1:4d} type {ityp + 1:2d}   force = "
                f"{fx:14.8f}{fy:14.8f}{fz:14.8f}"
            )
            iat += 1
    print()
    print(f"     Total force = {np.sqrt(np.sum(forces**2)):12.6f}")
    print()


def print_positions(pwin, crystal, coords):
    """Print an ATOMIC_POSITIONS card as pw.x does: atoms in input order and in
    the units of the input card. ``coords`` is (numatoms, 3) Cartesian Bohr in
    crystal order."""
    from qtm.constants import ANGSTROM
    from qtm.interfaces.qe.parse_inp import crystal_to_input_order

    units = pwin.atomic_positions[0] or "alat"
    x = np.empty_like(coords)
    x[crystal_to_input_order(pwin)] = coords
    if units == "crystal":
        x = crystal.reallat.cart2cryst(x, axis=1)
    elif units == "alat":
        x = x / crystal.reallat.alat
    elif units == "angstrom":
        x = x / ANGSTROM
    labels = [row[0] for row in pwin.atomic_positions[1]]
    print(f"ATOMIC_POSITIONS ({units})")
    for label, (a, b, c) in zip(labels, x):
        print(f"{label:<4s}{a:20.10f}{b:20.10f}{c:20.10f}")


def make_ion_driver(pwin):
    """The qtm.MD driver for a 'relax' or 'md' run, from &CONTROL and &IONS."""
    from qtm.constants import RYDBERG
    from qtm.MD import BFGS, FIRE, Andersen, Beeman, VelocityVerlet

    control, ions = pwin.control, pwin.ions
    if control.calculation == "relax":
        # forc_conv_thr is in Ry/Bohr and etot_conv_thr in Ry; RYDBERG converts to Hartree
        kwargs = dict(fmax=control.forc_conv_thr * RYDBERG,
                      etol=control.etot_conv_thr * RYDBERG,
                      maxstep=ions.trust_radius_max)
        return {"bfgs": BFGS, "fire": FIRE}[ions.ion_dynamics](**kwargs)

    dt = 2 * control.dt  # Rydberg atomic time unit -> Hartree atomic time unit
    temp = 0.0 if ions.ion_temperature == "not_controlled" else ions.tempw
    if ions.ion_temperature == "andersen":
        if ions.ion_dynamics != "verlet":
            raise ValueError("ion_temperature='andersen' requires ion_dynamics='verlet'")
        # as in pw.x: each atom is thermalised with probability 1/nraise per step
        return Andersen(dt=dt, temperature=temp, nu=1 / (ions.nraise * dt))
    return {"verlet": VelocityVerlet, "beeman": Beeman}[ions.ion_dynamics](
        dt=dt, temperature=temp)


if __name__ == "__main__":
    import sys
    from pprint import pprint

    # from qtm import qtmconfig
    # qtmconfig.fft_backend = 'mkl_fft'
    # qtmconfig.fft_backend = "pyfftw"
    from qtm.config import MPI4PY_INSTALLED
    from qtm.constants import ELECTRONVOLT, RYDBERG, RYDBERG_HART
    from qtm.dft import DFTCommMod, scf
    from qtm.gspace import GSpace
    from qtm.interfaces.qe.read_inp import PWscfIn
    from qtm.io_utils.dft_printers import print_scf_status
    from qtm.logger import qtmlogger
    from qtm.mpi import QTMComm

    if MPI4PY_INSTALLED:
        from mpi4py.MPI import COMM_WORLD
    else:
        COMM_WORLD = None
    comm_world = QTMComm(COMM_WORLD)

    filename = None

    if len(sys.argv) > 1:
        filename = sys.argv[1]

    # FIXME: only he root process should fetch the arguments and broadcast them to other processes.

    def fetch_arg(argstr):
        arg = None
        if argstr in sys.argv:
            index_argstr = sys.argv.index(argstr)
            if len(sys.argv) > index_argstr + 1:
                # if sys.argv[index_argstr+1].isnumeric():
                arg = sys.argv[index_argstr + 1]
        return arg

    def fetch_arg_long_short_default(
        longname, shortname, default_value, typecasting_func=int
    ):
        if fetch_arg("-" + shortname) != None:
            argval = typecasting_func(fetch_arg("-" + shortname))
        elif fetch_arg("-" + longname) != None:
            argval = typecasting_func(fetch_arg("-" + longname))
        else:
            if comm_world.rank == 0:
                print(
                    "arg not found:", longname, "; using default value:", default_value
                )
            argval = default_value

        if comm_world.rank == 0:
            print(f"{longname}: {argval}")
        return argval

    filename = fetch_arg_long_short_default("in", "in", filename, typecasting_func=str)

    npools = fetch_arg_long_short_default("npools", "nk", 1)

    ntaskgroups = fetch_arg_long_short_default("ntg", "nt", 1)

    nbandgroups = fetch_arg_long_short_default("nband", "nb", 1)

    # print(filename)
    pwscfin = PWscfIn.from_file(filename)
    # if comm_world.rank==0:
    #     pprint(pwscfin)

    from qtm.interfaces.qe.parse_inp import parse_inp

    pwin, crystal, kpts = parse_inp(pwscfin)

    # n_pw = comm_world.size
    pwgrp_size = comm_world.size // npools // nbandgroups
    if comm_world.rank == 0:
        print("Parallelization info:")
        print(f"npools: {npools}")
        print(f"ntaskgroups: {ntaskgroups}")
        print(f"nbandgroups: {nbandgroups}")
        print(f"pwgrp_size: {pwgrp_size}")
    dftcomm = DFTCommMod(comm_world, npools, pwgrp_size)
    print(dftcomm)
    print()

    # -----Setting up G-Space of calculation-----
    ecut_wfn = pwin.system.ecutwfc * RYDBERG
    ecut_rho = pwin.system.ecutrho * RYDBERG
    # parse_inp() handles ecutrho=None case appropriately.

    grho_serial = GSpace(crystal.recilat, ecut_rho)
    # print(dftcomm.image_comm.size, dftcomm.n_pwgrp)
    if dftcomm.n_pwgrp == dftcomm.image_comm.size:
        grho = grho_serial
    else:
        grho = DistGSpace(comm_world, grho_serial)
    gwfn = grho

    # -----Spin-polarized (collinear) calculation-----
    is_spin, is_noncolin = (pwin.system.nspin == 2), pwin.system.noncolin
    # Starting with asymmetric spin distribution else convergence may yield only
    # non-magnetized states
    mag_start = pwin.system.starting_magnetization
    mag_start = list(mag_start.values())
    numbnd = (
        pwin.system.nbnd
    )  # Ensure adequate # of bands if system is not an insulator
    mix_beta = pwin.electrons.mixing_beta

    occ = pwin.system.occupations
    if occ == "smearing":
        occ = "smear"

    smear_typ = pwin.system.smearing
    e_temp = pwin.system.degauss * RYDBERG

    conv_thr = pwin.electrons.conv_thr * RYDBERG
    diago_thr_init = pwin.electrons.diago_thr_init * RYDBERG

    comm_world.barrier()

    scf_kwargs = dict(
        rho_start=mag_start,
        occ_typ=occ,
        smear_typ=smear_typ,
        mix_beta=mix_beta,
        e_temp=e_temp,
        conv_thr=conv_thr,
        diago_thr_init=diago_thr_init,
        symm_rho=True,
    )

    if pwin.control.calculation in ("relax", "md"):
        from qtm.constants import t_HART
        from qtm.MD import ion_dynamics
        from qtm.interfaces.qe.parse_inp import fixed_components

        driver = make_ion_driver(pwin)
        nstep = pwin.control.nstep if pwin.control.nstep is not None else 50
        is_md = pwin.control.calculation == "md"
        if pwin.control.verbosity == "high":
            scf_kwargs["iter_printer"] = print_scf_status

        ry = 1 / RYDBERG_HART  # Hartree -> Rydberg
        prev = {}

        def report_md(state):
            # Same layout and meaning as pw.x: iteration n prints the energy,
            # forces and kinetic energy at time (n-1)*dt, then the positions
            # reached at time n*dt.
            if comm_world.rank != 0:
                return
            if state.step > 0:
                print()
                print(f"!    total energy              = {prev['epot'] * ry:17.8f} Ry")
                if pwin.control.tprnfor:
                    print_forces(crystal, prev["forces"])
                print()
                print(f"     Entering Dynamics:    iteration = {state.step:5d}")
                print(f"                           time      = "
                      f"{state.time * t_HART * 1e12:8.4f} pico-seconds")
                print()
                print_positions(pwin, crystal, state.coords)
                print()
                print()
                print(f"     kinetic energy (Ekin) = {prev['ekin'] * ry:20.8f} Ry")
                print(f"     temperature           = {prev['temp']:20.8f} K ")
                print()
                print(f"     Ekin + Etot (const)   = {(prev['epot'] + prev['ekin']) * ry:20.8f} Ry")
                sys.stdout.flush()
            prev.update(epot=state.energy, forces=state.forces.copy(),
                        ekin=state.kinetic_energy, temp=state.temperature)

        def report_relax(state):
            if comm_world.rank != 0:
                return
            print()
            if state.step > 0:
                print_positions(pwin, crystal, state.coords)
                print()
            print(f"!    total energy              = {state.energy * ry:17.8f} Ry")
            print_forces(crystal, state.forces)
            sys.stdout.flush()

        report = report_md if is_md else report_relax

        res = ion_dynamics(
            dftcomm, crystal, driver, nstep, kpts, grho, gwfn, numbnd,
            is_spin, is_noncolin, fixed_atoms=fixed_components(pwin),
            verbose=False, callback=report, **scf_kwargs,
        )

        if comm_world.rank == 0:
            print()
            if is_md:
                print(f"     The maximum number of steps has been reached.")
                print()
                print(f"     End of molecular dynamics calculation")
            else:
                status = "converged" if res.converged else "NOT converged"
                print(f"     {type(driver).__name__} {status} in {res.nsteps} ionic steps "
                      f"and {res.extra['scf_calls']} scf cycles")
                print(f"     Final energy             = {res.energy_pot[-1] * ry:18.10f} Ry")
            print()
            print("Begin final coordinates")
            print()
            print_positions(pwin, crystal, res.coords[-1])
            print("End final coordinates")
            print()
            print(qtmlogger)
        sys.exit(0)

    out = scf(
        dftcomm,
        crystal,
        kpts,
        grho,
        gwfn,
        numbnd,
        is_spin,
        is_noncolin,
        iter_printer=print_scf_status,
        **scf_kwargs,
    )

    scf_converged, rho, l_wfn_kgrp, en = out

    # Print Data for delta benchmark
    if comm_world.rank == 0:
        print(
            "     number of atoms/cell      =",
            sum([atom_type.numatoms for atom_type in crystal.l_atoms]),
        )
        print("     unit-cell volume          =", crystal.reallat.cellvol)
        print("!    total energy              =", en.total / RYDBERG_HART)
        print("!    hwf energy                =", en.hwf / RYDBERG_HART)

        print("SCF Routine has exited")
        if scf_converged:
            print("SCF has converged")
        else:
            print("SCF has NOT converged")

    # -----Forces (enabled by 'tprnfor', as in QE)-----
    if pwin.control.tprnfor:
        from qtm.pot.force import force

        # force() returns Hartree/Bohr; print_forces converts to Ry/Bohr as printed by QE
        force_total = force(
            dftcomm=dftcomm,
            numbnd=numbnd,
            wavefun=l_wfn_kgrp,
            crystal=crystal,
            gspc=gwfn,
            rho=rho,
            gamma_only=False,
            verbosity=pwin.control.verbosity == "high",
        )[0]

        if comm_world.rank == 0:
            print_forces(crystal, force_total)

    if comm_world.rank == 0:
        print(qtmlogger)
