#!/usr/bin/env bash
# Run one Quantum ESPRESSO input with pw.x and/or QuantumMASALA, then compare.
#
#   ./run_md.sh si8_nve.in            # both codes, then compare_md.py
#   ./run_md.sh si8_nve.in qe         # pw.x only        -> si8_nve.qe.out
#   ./run_md.sh si8_nve.in qtm        # QuantumMASALA    -> si8_nve.qtm.out
#
# Environment:
#   PW_X     pw.x executable                       (default: pw.x on PATH)
#   PYTHON   Python with qtm installed             (default: python)
#   NP       MPI processes; >1 runs under $MPIRUN  (default: 1)
#   MPIRUN   MPI launcher                          (default: mpirun)
set -euo pipefail

inp=${1:?usage: $0 input.in [qe|qtm|both]}
which=${2:-both}
name=$(basename "${inp%.in}")
here=$(cd "$(dirname "$0")" && pwd)
pw_py="$here/../../src/qtm/interfaces/qe/pw.py"

PW_X=${PW_X:-pw.x}
PYTHON=${PYTHON:-python}
NP=${NP:-1}
MPIRUN=${MPIRUN:-mpirun}
launch=()
[ "$NP" -gt 1 ] && launch=("$MPIRUN" -np "$NP")

run() {  # run <label> <output> <command...>
    local label=$1 out=$2; shift 2
    echo "running $label -> $out"
    local t0=$SECONDS
    ${launch[@]+"${launch[@]}"} "$@" > "$out" 2>&1 || { echo "$label failed, see $out"; exit 1; }
    echo "  done in $((SECONDS - t0)) s"
}

case $which in
    qe|both)  run "pw.x"          "$name.qe.out"  "$PW_X" -in "$inp" ;;&
    qtm|both) run "QuantumMASALA" "$name.qtm.out" "$PYTHON" "$pw_py" "$inp" ;;&
    qe|qtm|both) ;;
    *) echo "second argument must be qe, qtm or both"; exit 1 ;;
esac

if [ "$which" = both ]; then
    "$PYTHON" "$here/compare_md.py" "$name.qe.out" "$name.qtm.out"
fi
