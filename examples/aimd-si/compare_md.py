"""Compare MD runs of pw.x and QuantumMASALA (qtm/interfaces/qe/pw.py) on the
same input. Both print the same pw.x layout, so one parser reads either.

    python compare_md.py si8_nve.qe.out si8_nve.qtm.out [--plot md_compare.png]

Iteration n of a pw.x MD run reports the energies and temperature at time
(n-1)*dt and the positions reached at time n*dt; the table follows that.
"""
import argparse
import re

import numpy as np

RY_TO_EV = 13.605693122994
FS_PER_PS = 1000.0


def parse_md(fname):
    """Per MD iteration: time (fs), Epot, Ekin, Ekin+Etot (Ry), T (K), positions."""
    rows, positions = [], []
    epot = None
    with open(fname) as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("!") and "total energy" in line:
            epot = float(line.split("=")[1].split()[0])
        elif "Entering Dynamics" in line:
            time = float(lines[i + 1].split("=")[1].split()[0]) * FS_PER_PS
            row = {"time": time, "epot": epot}
            j = i + 2
            while "Ekin + Etot (const)" not in lines[j]:
                if lines[j].startswith("ATOMIC_POSITIONS"):
                    k, pos = j + 1, []
                    while k < len(lines) and len(lines[k].split()) >= 4:
                        pos.append([float(v) for v in lines[k].split()[1:4]])
                        k += 1
                    positions.append(pos)
                    j = k
                    continue
                if "kinetic energy (Ekin)" in lines[j]:
                    row["ekin"] = float(lines[j].split("=")[1].split()[0])
                elif re.match(r"\s*temperature\s*=", lines[j]):
                    row["temp"] = float(lines[j].split("=")[1].split()[0])
                j += 1
            row["econst"] = float(lines[j].split("=")[1].split()[0])
            rows.append(row)
            i = j
        i += 1
    if not rows:
        raise SystemExit(f"{fname}: no MD iterations found")
    data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    data["pos"] = np.array(positions)
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("qe_out")
    ap.add_argument("qtm_out")
    ap.add_argument("--plot", metavar="PNG", help="save energy/temperature plots")
    args = ap.parse_args()

    qe, qtm = parse_md(args.qe_out), parse_md(args.qtm_out)
    n = min(len(qe["time"]), len(qtm["time"]))
    qe, qtm = ({k: v[:n] for k, v in d.items()} for d in (qe, qtm))

    print(f"{'iter':>4} {'t (fs)':>7} | {'Etot QE (Ry)':>15} {'Etot qtm (Ry)':>15} | "
          f"{'T QE (K)':>9} {'T qtm (K)':>9} | {'max |dx| (input units)':>22}")
    for i in range(n):
        dx = np.abs(qe["pos"][i] - qtm["pos"][i]).max()
        print(f"{i + 1:4d} {qe['time'][i]:7.2f} | {qe['econst'][i]:15.8f} {qtm['econst'][i]:15.8f} | "
              f"{qe['temp'][i]:9.2f} {qtm['temp'][i]:9.2f} | {dx:22.2e}")

    def drift(d):
        return (d["econst"].max() - d["econst"].min()) * RY_TO_EV * 1000

    print()
    print(f"{'':28s}{'pw.x':>14s}{'QuantumMASALA':>16s}")
    print(f"{'conserved energy drift':28s}{drift(qe):11.3f} meV{drift(qtm):13.3f} meV")
    print(f"{'mean temperature':28s}{qe['temp'].mean():12.2f} K{qtm['temp'].mean():14.2f} K")
    print(f"{'mean potential energy':28s}{qe['epot'].mean():11.6f} Ry{qtm['epot'].mean():13.6f} Ry")
    print()
    print(f"max |Epot QE - Epot qtm|     = {np.abs(qe['epot'] - qtm['epot']).max():.2e} Ry")
    print(f"max |T QE - T qtm|           = {np.abs(qe['temp'] - qtm['temp']).max():.2e} K")
    print(f"max |positions QE - qtm|     = {np.abs(qe['pos'] - qtm['pos']).max():.2e} (input units)")
    print("(step-by-step differences are meaningful only for deterministic runs,\n"
          " e.g. ion_temperature='not_controlled'; with a thermostat compare averages)")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 1, sharex=True, figsize=(7, 8))
        for d, label in ((qe, "pw.x"), (qtm, "QuantumMASALA")):
            ax[0].plot(d["time"], d["econst"], label=label)
            ax[1].plot(d["time"], d["epot"], label=label)
            ax[2].plot(d["time"], d["temp"], label=label)
        ax[0].set_ylabel("Ekin + Epot (Ry)")
        ax[1].set_ylabel("Epot (Ry)")
        ax[2].set_ylabel("T (K)")
        ax[2].set_xlabel("time (fs)")
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=120)
        print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
