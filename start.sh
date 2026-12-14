#!/usr/bin/env bash
# Starts one worker in its current allocation and adds the final independent review.
set -Eeuo pipefail
umask 077
cd "$(dirname "$0")"
rank=${CLARITY_RANK:-}
[[ $rank =~ ^[01]$ ]] || { echo "Set CLARITY_RANK to 0 or 1 in each allocation."; exit 2; }
if [[ ${1:-} == --worker ]]; then
    bash launch.sh run
    if ((rank==0)); then
        flavor=${TORCH_FLAVOR:-cu126}
        if [[ ${DEVICE:-cuda} == cpu ]]; then flavor=cpu; fi
        py=${USE_PYTHON:-"$PWD/.venv-$flavor/bin/python"}
        export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONNOUSERSITE=1
        run=$(cat latest.txt)
        "$py" -u review/collect.py "$run" --root "${PROJECT_ROOT:-$(dirname "$PWD")}"
    fi
else
    bash launch.sh check
    log="$PWD/worker-$rank.log"
    nohup bash "$PWD/start.sh" --worker </dev/null >> "$log" 2>&1 &
    echo "Worker started under PID $!. See $log"
fi
