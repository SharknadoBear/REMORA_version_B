#!/usr/bin/env bash
# Run in an empty directory. Pass the path to remora_exec, then optional MPI launcher arguments.
set -euo pipefail
if (( $# < 1 )); then
    echo "Usage: bash run_analytic.sh /path/to/remora_exec [launcher and flags]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
tests=$(cd "$here/../.." && pwd)
exe=$(realpath "$1")
shift
[[ -x "$exe" ]]
mkdir full compact
for setting in full compact; do
    (
        cd "$setting"
        {
            cat "$tests/test_files/DogboneAnalytic_MLmask_rr2/DogboneAnalytic_MLmask_rr2.i"
            echo
            cat "$tests/test_files/DogboneAnalytic_ML_nc_history/DogboneAnalytic_ML_nc_history_additions.i"
            echo
            echo "remora.plot_int = 25"
            if [[ "$setting" == compact ]]; then
                echo "remora.netcdf_compact_nest = true"
            fi
        } > inputs
        "$@" "$exe" inputs > model.log 2>&1 || { tail -30 model.log; exit 1; }
    )
done
python3 "$tests/check_compact_nest.py" full/dogbone_ml_his_d02.nc compact/dogbone_ml_his_d02.nc
