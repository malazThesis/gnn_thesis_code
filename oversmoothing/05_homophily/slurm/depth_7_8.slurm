#!/usr/bin/env bash
#SBATCH --job-name=depth_7_8
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-599%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversmoothing/05_homophily/configs/depth_7_8.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<600; i+=600 )); do
    out="runs/depth_7_8/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    python3 -B scripts/run_csbm.py "${args[@]}" --epochs 2400 --device cuda
    touch "$out/DONE"
done
