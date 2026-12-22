#!/usr/bin/env bash
# Run from a CPU allocation with the training environment active.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/scripts:$PWD/oversmoothing/04_real_world/scripts"
mkdir -p runs pyg-data
case "${1:-}" in
  natural)
    python3 -B - <<'PY'
from run_realworld import load_dataset_any
for name in ['Cora','CiteSeer','PubMed','Roman-empire','Amazon-Photo','Amazon-Computers','Coauthor-CS','Coauthor-Physics','Actor','Chameleon','Squirrel','Cornell','Texas','Wisconsin','Amazon-Ratings']:
    print(name,flush=True)
    load_dataset_any(name,'pyg-data',0)
PY
    ;;
  homophily)
    if [[ -e realworld_data/homophily_controlled ]]; then echo "Use a fresh input directory" >&2; exit 1; fi
    for name in PubMed Roman-empire; do
      for h in 0.1 0.5 0.9; do
        for seed in 1 2 3 4 5; do
          python3 -B oversmoothing/05_homophily/scripts/make_realworld_homophily_graphs.py --dataset "$name" --target "$h" --seed "$seed" --max-proposals 20000000
        done
      done
    done
    ;;
  rewire)
    if compgen -G "realworld_data/oversquashing_rewiring_*" >/dev/null; then echo "Use a fresh input directory" >&2; exit 1; fi
    for pair in "0.005 budget005_v1" "0.01 rewiring_v3" "0.02 budget020_v1"; do
        read -r fraction tag <<< "$pair"
        if [[ "$tag" == rewiring_v3 ]]; then tag=v3; fi
        python3 -B oversquashing/12_rewiring/scripts/make_realworld_oversquashing_rewiring_v3.py \
          --natural-root pyg-data --controlled-root realworld_data/homophily_controlled \
          --out-root "realworld_data/oversquashing_rewiring_$tag" --budget-fraction "$fraction"
    done
    ;;
  csbm)
    for tag in 025 050; do
      out="synthetic_data/csbm_lowlabel_fs$tag"
      if [[ -e "$out" ]]; then echo "Already exists: $out" >&2; exit 1; fi
    done
    for tag in 025 050; do
      python3 -B oversmoothing/06_csbm_and_lr/scripts/generate_csbm_homophily.py \
        --out-dir "synthetic_data/csbm_lowlabel_fs$tag" \
        --feature-signal "0.${tag:1}" --num-nodes 2000 --feature-dim 64 \
        --average-degree 20 --graph-seeds 1,2,3,4,5 --homophily-values 0.1,0.5,0.9 \
        --num-splits 10 --train-ratio 0.05 --val-ratio 0.10
    done
    ;;
  *) echo "Use bash prepare.sh natural | homophily | rewire | csbm" >&2; exit 2 ;;
esac
