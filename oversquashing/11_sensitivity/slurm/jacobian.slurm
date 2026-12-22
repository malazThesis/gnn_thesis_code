#!/usr/bin/env bash
#SBATCH --job-name=jacobian
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-239%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversquashing/11_sensitivity/configs/jacobian.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<240; i+=240 )); do
    out="runs/jacobian/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    python3 -B oversquashing/11_sensitivity/scripts/run_longrange_bottleneck_jacobian_v1.py "${args[@]}" --device cuda
    touch "$out/DONE"
done
