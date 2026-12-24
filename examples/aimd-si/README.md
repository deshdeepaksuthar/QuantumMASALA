# Ab initio MD of silicon

## Same input for pw.x and QuantumMASALA

`si8_nve.in` and `si8_andersen.in` are ordinary Quantum ESPRESSO inputs. Both
`pw.x` and QuantumMASALA (`src/qtm/interfaces/qe/pw.py`) run them and print
their MD in the same layout, so their outputs can be compared directly.

| input | what it runs | how to compare |
|---|---|---|
| `si8_nve.in` | NVE, 8-atom cubic Si, atoms displaced and starting at rest | step by step (deterministic) |
| `si8_andersen.in` | NVT, Andersen thermostat at 300 K | averages only (random velocities) |

```bash
export PW_X=/path/to/q-e/bin/pw.x   # default: pw.x on PATH
export PYTHON=python                # a Python with qtm installed
./run_md.sh si8_nve.in              # runs both, writes si8_nve.qe.out and si8_nve.qtm.out, compares
./run_md.sh si8_nve.in qtm          # only QuantumMASALA (or: qe)
NP=4 ./run_md.sh si8_nve.in         # under mpirun -np 4
python compare_md.py si8_nve.qe.out si8_nve.qtm.out --plot nve.png
```

Supported in `&IONS` for `calculation='md'`: `ion_dynamics` = `'verlet'`
(`'beeman'` in QuantumMASALA only), `ion_temperature` = `'not_controlled'`,
`'initial'` or `'andersen'` (with `tempw`, `nraise`); `if_pos` flags in
`ATOMIC_POSITIONS` fix atoms. Units are those of pw.x (`dt` in Rydberg atomic
time, energies in Ry).

Reference (serial, one thread): for `si8_nve.in`, 50 steps, the two codes agree
to 3e-5 Bohr in positions, 0.06 K in temperature and 1.5e-5 Ry in potential
energy; both conserve the total energy to about 0.5 meV.

## Python scripts

The other scripts (`si_nve.py`, `si_andersen_md.py`, ...) call
`qtm.MD.ion_dynamics` directly, with a driver such as `VelocityVerlet`,
`Andersen` or `BFGS`; `si_relax.py` is a relaxation with the same call.
