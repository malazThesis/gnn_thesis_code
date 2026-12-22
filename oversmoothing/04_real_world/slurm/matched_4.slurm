#!/usr/bin/env bash
#SBATCH --job-name=matched_4
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-959%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversmoothing/04_real_world/configs/matched_4.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<960; i+=960 )); do
    out="runs/matched_4/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    python3 -B oversmoothing/04_real_world/scripts/run_realworld.py "${args[@]}" --epochs 800 --data-root pyg-data
    touch "$out/DONE"
done
