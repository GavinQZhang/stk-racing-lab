#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
root="${1:-runs/experiment}"
mkdir -p "$root"
seeds=$(python -c 'import json; print(*json.load(open("configs/ddqn.json"))["seeds"])')
for horizon in ${2:-1 5}; do
    case "$horizon" in
        1) suffix="" ;;
        5) suffix="5" ;;
        *) echo "Use horizon 1 or 5" >&2; exit 2 ;;
    esac
    for method in full masked; do
        for seed in $seeds; do
            dir="$root/$method$suffix-$seed"
            if [[ -e "$dir" ]]; then echo "Preserving $dir. Use a new output root." >&2; exit 1; fi
        done
    done
    pids=()
    for method in full masked; do
        options=(--n-step "$horizon")
        if [[ "$method" == masked ]]; then options+=(--masked); fi
        for seed in $seeds; do
            dir="$root/$method$suffix-$seed"
            python -u -m scripts.train --seed "$seed" --out "$dir" "${options[@]}" > "$dir.log" 2>&1 &
            pids+=("$!")
            echo "Started $dir (PID $!)"
        done
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if [[ "$status" -ne 0 ]]; then exit "$status"; fi
done
