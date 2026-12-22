#!/usr/bin/env bash
#SBATCH --job-name=screening_15
#SBATCH --partition=log_gpu_24gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-932%2

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/scripts"
grid="oversmoothing/04_real_world/configs/screening_15.csv"

# Separate output per configuration. Large grids use several rows per array task.
for (( i=SLURM_ARRAY_TASK_ID; i<11196; i+=933 )); do
    out="runs/screening_15/$i"
    if [[ -f "$out/DONE" ]]; then continue; fi
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    args=(--grid "$grid" --task-id "$i" --out-dir "$out")
    mode=$(awk -F, -v line="$((i+2))" 'NR==line {print $NF; exit}' "$grid")
    case "$mode" in
      standard)
        python3 -B oversmoothing/04_real_world/scripts/run_realworld.py "${args[@]}" --epochs 200 --data-root pyg-data
        ;;
      legacy)
        python3 -B oversmoothing/04_real_world/scripts/legacy/run_realworld.py "${args[@]}" --epochs 200 --data-root pyg-data
        ;;
      *) echo "Unknown mode: $mode" >&2; exit 1 ;;
    esac
    touch "$out/DONE"
done
