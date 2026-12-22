#!/usr/bin/env bash
#SBATCH --job-name=csbm_transition
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-119%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversmoothing/06_csbm_and_lr/configs/csbm_transition.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<120; i+=120 )); do
    out="runs/csbm_transition/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    python3 -B scripts/run_csbm.py "${args[@]}" --epochs 200 --device cuda \
      --track-oversmoothing --oversmoothing-epochs 1,2,4,8,16,32,50,100,150,200 \
      --oversmoothing-max-nodes 1024 --oversmoothing-max-edges 100000
    touch "$out/DONE"
done
