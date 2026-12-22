#!/usr/bin/env bash
#SBATCH --job-name=pairnorm_ablation
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-299%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversmoothing/07_pairnorm_ablation/configs/pairnorm_ablation.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<300; i+=300 )); do
    out="runs/pairnorm_ablation/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    mode=$(awk -F, -v line="$((i+2))" 'NR==line {print $NF; exit}' "$grid")
    case "$mode" in
      reference)
        python3 -B scripts/run_csbm.py "${args[@]}" --epochs 2400 --device cuda \
          --track-oversmoothing --oversmoothing-epochs 2400 \
          --oversmoothing-max-nodes 2048 --oversmoothing-max-edges 100000
        ;;
      ablation)
        python3 -B scripts/run_csbm.py "${args[@]}" --epochs 2400 --device cuda \
          --track-oversmoothing --oversmoothing-epochs 0,2400 \
          --oversmoothing-max-nodes 2048 --oversmoothing-max-edges 100000
        ;;
      csbm)
        python3 -B scripts/run_csbm.py "${args[@]}" --epochs 200 --device cuda \
          --track-oversmoothing --oversmoothing-epochs 1,2,4,8,16,32,50,100,150,200 \
          --oversmoothing-max-nodes 1024 --oversmoothing-max-edges 100000
        ;;
      *) echo "Unknown mode: $mode" >&2; exit 1 ;;
    esac
    touch "$out/DONE"
done
