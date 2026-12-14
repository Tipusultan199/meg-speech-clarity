#!/usr/bin/env bash
# Run once in each currently allocated JupyterLab terminal.
set -Eeuo pipefail
umask 077
HERE=$(cd "$(dirname "$0")" && pwd -P)
ROOT=${PROJECT_ROOT:-$(dirname "$HERE")}
cd "$HERE"
DATA_DIR=${DATA_DIR:-"$ROOT"}
WEIGHTS_DIR=${WEIGHTS_DIR:-"$ROOT/weights"}
MODE=${1:-run}
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
case "$MODE" in
   check) python3 folders.py "$DATA_DIR" >/dev/null; exit 0;;
   status)
      for n in worker-0 worker-1; do
         echo "---- $n ----"
         if [[ -e "$HERE/$n.log" ]]; then tail -6 "$HERE/$n.log"; fi
      done
      if [[ -f latest.txt ]]; then
        path=$(cat latest.txt)
        echo "$path"
        printf 'Listener files (expected 37)  '
        find "$path/features" -name 'R*.npz' -type f | wc -l
        printf 'Fold files (expected 29)  '
        find "$path/analysis" -name '*.csv' -path '*/folds/*' -type f | wc -l
        if [[ -f "$path/Results.zip" ]]; then echo "Results available in $path/Results.zip"; fi
      fi
      exit 0;;
   run|start) ;;
   *) echo 'Usage: bash launch.sh [check|start|run|status]'; exit 2;;
esac
INVENTORY_ID=$(python3 folders.py "$DATA_DIR")
export INVENTORY_ID
HOST=$(hostname -s)
rank=${CLARITY_RANK:-}
[[ $rank =~ ^[01]$ ]] || { echo "Set CLARITY_RANK to 0 or 1 in each allocation."; exit 2; }
label=worker-$rank
if [[ $MODE == start ]]; then
    nohup bash "$HERE/launch.sh" run >> "$HERE/$label.log" 2>&1 </dev/null &
    echo "$label launched as PID $! in this allocation. See $HERE/$label.log"
    exit 0
fi
exec 9>"$HERE/.$label.lock"
flock -n 9 || { echo "$label already active. No second worker started."; exit 4; }
peer=$((1-rank))
DEVICE=${DEVICE:-cuda}
case $DEVICE in
  cuda) FLAVOR=${TORCH_FLAVOR:-cu126};;
  cpu) FLAVOR=cpu;;
  *) exit 2;;
esac
export DEVICE FLAVOR WEIGHTS_DIR DATA_DIR
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HOME="$HERE/.hf" MPLCONFIGDIR="$HERE/.mpl-$rank"
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
echo "===== $HOST assigned worker $rank, job ${SLURM_JOB_ID:-local}, $(date -Is) ====="
PY=${USE_PYTHON:-"$HERE/.venv-$FLAVOR/bin/python"}
[[ -x "$PY" ]] || { echo "Set USE_PYTHON to a prepared Python 3.12 interpreter."; exit 2; }
REV=$(cat *.py launch.sh requirements-lock.txt inputs/* tests/*.py vendor/universal_brain/*.py <(echo "$INVENTORY_ID") | sha256sum | cut -c1-16)
OUT="$ROOT/runs/duo-$REV-$FLAVOR"
mkdir -p "$OUT/features" "$OUT/analysis" "$WEIGHTS_DIR"
echo "Output $OUT"
if [[ -f "$OUT/Results.zip" ]]; then
    unzip -tqq "$OUT/Results.zip"
    echo "Verified existing archive $OUT/Results.zip"
    exit 0
fi
# Each pair of running shells establishes a fresh generation, even on a restart.
# Only completed, checked listener arrays and prediction CSVs survive a new generation.
token=$(python3 -c 'import uuid;print(uuid.uuid4().hex)')
publish() {
    printf '%s\n' "$1" > "$2.$token.new"
    mv -f "$2.$token.new" "$2"
}
publish "$token" "$OUT/hello-$rank"
deadline=$((SECONDS+${JOIN_SECONDS:-3600}))
echo "Waiting for second terminal on shared storage"
while :; do
    other=$(cat "$OUT/hello-$peer" 2>/dev/null || true)
    if [[ -n "$other" ]]; then
        if [[ "$(cat "$OUT/ack-$rank" 2>/dev/null || true)" != "$other-$token" ]]; then
            publish "$other-$token" "$OUT/ack-$rank"
        fi
        if [[ "$(cat "$OUT/ack-$peer" 2>/dev/null || true)" == "$token-$other" ]]; then break; fi
    fi
    if ((SECONDS>=deadline)); then echo "No matching second worker. Check both logs, software and folder scans."; exit 3; fi
    sleep 3
done
if ((rank==0)); then pair="$token-$other"; else pair="$other-$token"; fi
SYNC="$OUT/sync/$pair"
mkdir -p "$SYNC"
on_exit() {
    rc=$?
    if ((rc)); then echo "Stopped on $HOST, exit $rc, $(date -Is)"; publish "$rc" "$SYNC/failed-$rank"; fi
}
trap on_exit EXIT
signal_ready() { publish "$HOST" "$SYNC/$1"; }
wait_stage() {
    echo "Waiting for $1 at $(date -Is)"
    local end=$((SECONDS+${WAIT_SECONDS:-169200}))
    while [[ ! -s "$SYNC/$1" ]]; do
        if [[ -s "$SYNC/failed-$peer" || "$(cat "$OUT/hello-$peer")" != "$other" ]]; then
            echo "Peer stopped or restarted. Inspect both logs and restart the pair."; exit 5
        fi
        if ((SECONDS>=end)); then echo "Timeout waiting for $1"; exit 6; fi
        sleep 5
    done
}
if ((rank==0)); then
    publish "$OUT" "$HERE/latest.txt"
    "$PY" -u fetch.py "$WEIGHTS_DIR"
    signal_ready prepared
else
    wait_stage prepared
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -u - "$OUT" "$rank" <<'PY'
import os,sys,socket,torch
from pathlib import Path
from study import write_json,check
device=os.environ["DEVICE"]
if device=="cuda":
    check(torch.cuda.is_available(),"No visible CUDA GPU. Use an allocated GPU session.")
    check(float((torch.ones(2,device=device)@torch.ones(2,device=device)).item())==2.0,"device test")
info=dict(rank=int(sys.argv[2]),host=socket.gethostname(),job=os.getenv("SLURM_JOB_ID"),
          cpus=os.getenv('SLURM_CPUS_ON_NODE'),memory_mb=os.getenv('SLURM_MEM_PER_NODE'),
          gpu=torch.cuda.get_device_name(0) if device=="cuda" else "cpu",
          torch=str(torch.__version__),python=sys.version,inventory=os.environ['INVENTORY_ID'])
print(info,flush=True)
write_json(Path(sys.argv[1])/f"node_{sys.argv[2]}.json",info)
PY
features="$OUT/features"
meg=("$PY" -u meg.py "$DATA_DIR" "$WEIGHTS_DIR" "$features" --device "$DEVICE")
if ((rank==0));then
    "$PY" -m pytest -q tests | tee "$OUT/tests.txt"
    encfile="$OUT/encoder_test.json"
else
    encfile="$OUT/encoder_test_1.json"
fi
"$PY" -u verify_weights.py "$WEIGHTS_DIR" "$encfile" --device "$DEVICE"
# Accept a separately completed first-pass audit only for this exact manifest and code.
audit="$HERE/checks/$(cat folders.py meg.py study.py inputs/paired.csv requirements-lock.txt <(echo "$INVENTORY_ID") | sha256sum | cut -c1-16)"
if [[ -s "$audit/audit_$rank.json" && ! -e "$features/audit_$rank.json" ]]; then
    echo "Importing verified preflight from $audit"
    cp "$audit/audit_$rank.json" "$features/audit_$rank.tmp"
    mv "$features/audit_$rank.tmp" "$features/audit_$rank.json"
else
    "${meg[@]}" --preflight --rank "$rank"
fi
signal_ready "audit-$rank"
if ((rank==0)); then
    wait_stage audit-1
    cmp "$OUT/encoder_test.json" "$OUT/encoder_test_1.json"
    "${meg[@]}" --merge audit
    signal_ready audit-ok
else
    wait_stage audit-ok
fi
"${meg[@]}" --rank "$rank"
signal_ready "features-$rank"
if ((rank==0)); then
    wait_stage features-1
    "${meg[@]}" --merge features
    signal_ready features-ok
else
    wait_stage features-ok
fi
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
"$PY" -u evaluate.py "$features" "$OUT/analysis" --device "$DEVICE" --rank "$rank"
signal_ready "folds-$rank"
if ((rank==0)); then
    wait_stage folds-1
    "$PY" -u baseline.py --out "$OUT/observed"
    "$PY" -u evaluate.py "$features" "$OUT/analysis" --device "$DEVICE" --merge-only
    test "$(python3 folders.py "$DATA_DIR")" = "$INVENTORY_ID"
    "$PY" -u finish.py "$OUT"
    echo "Finished $(date -Is). Open $OUT/analysis/ANSWERS.md and $OUT/Results.zip"
else
    echo "Worker 1 completed. Worker 0 will validate all predictions and generate the combined report."
fi
