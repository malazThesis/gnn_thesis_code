#!/usr/bin/env bash
#SBATCH --job-name=matched_4_metrics
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-159%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversmoothing/04_real_world/configs/matched_4_metrics.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<160; i+=160 )); do
    out="runs/matched_4_metrics/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    python3 -B oversmoothing/04_real_world/scripts/run_realworld.py "${args[@]}" --epochs 800 --data-root pyg-data \
      --track-oversmoothing --oversmoothing-epochs 0,1,10,25,50,100,200,400,600,800 \
      --oversmoothing-max-nodes 2048 --oversmoothing-max-edges 200000
    touch "$out/DONE"
done
