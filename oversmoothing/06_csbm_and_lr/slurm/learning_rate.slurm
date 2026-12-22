#!/usr/bin/env bash
#SBATCH --job-name=learning_rate
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-299%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversmoothing/06_csbm_and_lr/configs/learning_rate.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<300; i+=300 )); do
    out="runs/learning_rate/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    python3 -B scripts/run_csbm.py "${args[@]}" --epochs 2400 --device cuda \
      --track-oversmoothing --oversmoothing-epochs 0,1,2,4,8,16,32,50,100,150,200,300,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400 \
      --oversmoothing-max-nodes 2048 --oversmoothing-max-edges 100000
    touch "$out/DONE"
done
