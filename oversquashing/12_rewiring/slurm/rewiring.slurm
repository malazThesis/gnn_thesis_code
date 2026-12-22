#!/usr/bin/env bash
#SBATCH --job-name=rewiring
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-419%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversquashing/12_rewiring/configs/rewiring.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<420; i+=420 )); do
    out="runs/rewiring/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    python3 -B oversquashing/12_rewiring/scripts/run_realworld_oversquashing_v1.py "${args[@]}" --epochs 2400 --device cuda
    touch "$out/DONE"
done
