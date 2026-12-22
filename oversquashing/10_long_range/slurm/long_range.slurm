#!/usr/bin/env bash
#SBATCH --job-name=long_range
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-599%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversquashing/10_long_range/configs/long_range.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<1200; i+=600 )); do
    out="runs/long_range/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    python3 -B oversquashing/10_long_range/scripts/run_longrange_bottleneck_v2.py "${args[@]}" --device cuda
    touch "$out/DONE"
done
