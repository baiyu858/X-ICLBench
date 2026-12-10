#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ $# -ne 1 ]]; then
    echo "Usage: $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
mkdir -- "$1"
output="$(cd -- "$1" && pwd -P)"
export WUJI_CONTACT_OUTPUT="$output"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="$output/.matplotlib"
python_bin="${WUJI_OFFLINE_PYTHON:-python}"

"$python_bin" -B "$root/mesh_contact_audit.py"
"$python_bin" -B "$root/check_ik_gradient.py"
"$python_bin" -B "$root/solve_contact_ik.py"
"$python_bin" -B "$root/check_contact_force_qp.py"
"$python_bin" -B "$root/slide_contact_ik.py"
"$python_bin" -B "$root/mesh_self_audit.py" \
    "$output/contact_ik/A_thumb.json" "$output/contact_ik/B_thumb_index.json" \
    "$output/slide_contact_ik.json"
"$python_bin" -B "$root/check_object_mesh_overlap.py"
"$python_bin" -B "$root/plot_contacts.py"
