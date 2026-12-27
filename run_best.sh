#!/usr/bin/env bash
# Train one XMimic preset with fixed updates (and evaluate LAFAN1 presets afterwards):
#   bash run_best.sh PRESET LOG_DIR [SEED] [train.py options]
#
# Presets: lafan1 | lafan4 | bones1 | bones4 (defined in train.py, FORMS).
# Multi-GPU presets (*4) use the first four visible GPUs of CUDA_VISIBLE_DEVICES (default 0,1,2,3).
# Source tools/fast_env.sh first to prepare the NablaEngine training environment (sets PY_TRAIN).
# Use a fresh LOG_DIR for each run. clock.jsonl records elapsed time from process launch to each save.
set -euo pipefail

preset=${1:?expected a preset (lafan1, lafan4, bones1, bones4)}
run=${2:?expected a new log directory}
shift 2
seed=0
if [[ $# -gt 0 && $1 != --* ]]; then
    seed=$1
    shift
fi
case "$preset" in
    bones1) updates=1150 ;;
    bones4) updates=1800 ;;
    lafan1|lafan4) updates=600 ;;
    *) echo "run_best.sh: unknown preset $preset (lafan1, lafan4, bones1, bones4)" >&2; exit 2 ;;
esac
for arg in "$@"; do
    case "${arg%%=*}" in
        --form|--layout|--log_dir|--seed|--iterations|--max_minutes)
            echo "run_best.sh: $arg is set by the preset or positional arguments; call train.py directly to change the schedule." >&2
            exit 2 ;;
    esac
done
if [[ $# -gt 0 && $1 != --* ]]; then
    echo "run_best.sh: expected a train.py option after the seed, got $1" >&2
    exit 2
fi
if [[ -e "$run" ]]; then
    echo "run_best.sh: $run already exists; give a new log directory." >&2
    exit 2
fi
[[ "$run" == /* ]] || run="$PWD/$run"
cd "$(dirname "$0")"

cards=${CUDA_VISIBLE_DEVICES-0,1,2,3}
case "$preset" in
    *1) cards=${cards%%,*} ;;
    *4)
        IFS=, read -ra ids <<< "$cards"
        if (( ${#ids[@]} < 4 )); then
            echo "run_best.sh: $preset needs four visible GPUs" >&2
            exit 2
        fi
        cards=$(IFS=,; echo "${ids[*]:0:4}") ;;
esac
export CUDA_VISIBLE_DEVICES="$cards"
py=${PY_TRAIN:-python}
if [[ ! -f native/bin/libxmk.so || ! -f native/bin/libxmdev.so ]]; then
    bash native/build_xmk.sh "$("$py" -c "import sys; print(sys.prefix)")"
fi
"$py" tools/time_bones.py "$run" --form "$preset" --seed "$seed" \
    --iterations "$updates" --max_minutes 0 "$@"

case "$preset" in
    lafan*)
        export CUDA_VISIBLE_DEVICES="${cards%%,*}"
        python -m xmimic.evaluate "$run" --reps 4 --group 24 ;;
    bones*)
        echo "Training finished. Evaluate in Newton per BONES.md (tools/eval_bones.py)." ;;
esac
