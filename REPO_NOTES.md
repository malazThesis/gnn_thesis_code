# Running the experiments

**Inside each chapter**

- `configs/` — One CSV per experiment. Each row sets the parameters for one run.
- `slurm/` — Submit the matching job with `sbatch`. For example, `screening_15.slurm` reads `screening_15.csv`.
- `scripts/` — Chapter code. Run `results.py` after training to turn completed runs into tables.
- `tables/` — Reference CSVs from the thesis. Compare them with your results in `runs/tables/`.

**Shared code in the top-level `scripts/` folder**

- `prepare.sh` downloads datasets or calls the graph generators below.
- `dataset_loader_realworld_extra.py` loads additional real-world datasets and selects data splits.
- `run_csbm.py` trains the models for Chapters 05–07 on prepared graphs.
- `analysis_metrics/oversmoothing.py` measures representation changes, including Dirichlet energy and effective rank.
- `results_io.py` checks run summaries against the configurations and writes CSVs.

**Oversmoothing · `oversmoothing/`**

- `04_real_world/` — `run_realworld.py` trains the standard screening models and runs the matched comparisons.
- `04_real_world/scripts/legacy/` — The earlier `run_realworld.py` and its own `dataset_loader_realworld_extra.py` are required for 2,196 screening runs on Cora, CiteSeer, PubMed, Amazon-Photo and Roman-Empire. The Slurm job selects them automatically when `mode=legacy`. Keep both files. No separate job is needed.
- `05_homophily/` — `make_realworld_homophily_graphs.py` adjusts homophily on PubMed and Roman-Empire.
- `06_csbm_and_lr/` — `generate_csbm_homophily.py` creates synthetic graphs. The learning-rate jobs use Chapter 05 graphs.
- `07_pairnorm_ablation/` — The job uses the shared trainer to compare centering, scaling and full PairNorm with the baseline.

**Oversquashing · `oversquashing/`**

- `10_long_range/` — `run_longrange_bottleneck_v2.py` varies distance and bottleneck width.
- `11_sensitivity/` — `run_longrange_bottleneck_jacobian_v1.py` measures sensitivity using finite differences and Jacobians.
- `12_rewiring/` — `make_realworld_oversquashing_rewiring_v3.py` builds graph variants. `run_realworld_oversquashing_v1.py` trains models on them.

**Generated locally**

- `pyg-data/`, `realworld_data/` and `synthetic_data/` store downloaded, modified and synthetic graphs, respectively.
- `runs/<job>/<row>/` contains one run's outputs and a `DONE` marker after successful training. Row numbering starts at zero.


## 1. Set up the environment

- Start in the repository root, where `README.md` and `scripts/` are located. Use a shared filesystem visible to the compute nodes.
- Use Bash, Slurm, Python 3.10+ and an NVIDIA GPU for training. Activate the same Python environment before preparing data, submitting jobs and calculating results.
- The original environment used PyTorch 2.11.0+cu128, PyTorch Geometric 2.7.0, NumPy 2.2.6, SciPy 1.15.3 and pandas. The pandas version was not recorded. The PyG extensions were pyg_lib 0.6.0, torch_scatter 2.1.2 and torch_sparse 0.6.18, built for PyTorch 2.11 and CUDA 12.8.
- Jobs request one GPU, eight CPUs and 32 GB RAM each. Change `#SBATCH --partition=log_gpu_24gb` in the selected job files if your cluster uses another partition. Each array allows two concurrent tasks.

Activate the original environment if available, or substitute your own path. Run the CUDA check on a GPU node. The last value should be `True`.

```bash
source ~/venvs/gnn-thesis-gpu/bin/activate
python3 -m pip check
python3 -c 'import torch, torch_geometric, numpy, scipy, pandas; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

## 2. Choose one chapter

Open one section below. The root `scripts/` folder holds shared code. Each chapter pairs a Slurm file with a CSV of the same name in `configs/`. Leave the row order unchanged so each run keeps its model, split and seed.
Run the preparation commands **once**, in order, on a CPU allocation. Stop if a command fails. Skip steps already completed in this checkout. Only submit jobs after preparation succeeds.

- `natural` downloads 15 datasets to `pyg-data/`. Use a node with internet access or a populated cache.
- `homophily` creates controlled PubMed and Roman-Empire graphs. `rewire` creates the edge-addition variants. Both use `realworld_data/`.
- `csbm` creates synthetic graphs in `synthetic_data/`. For a fully independent rerun, use a fresh checkout.

04 · Real-world screening and matched comparisons

Table 2 uses the configuration with the highest mean validation accuracy in each block. Table 4 combines the matched accuracy and representation runs.

Prepare inputs

```bash
bash scripts/prepare.sh natural
```

Submit jobs

```bash
chapter=oversmoothing/04_real_world
sbatch "$chapter/slurm/screening_15.slurm"
sbatch "$chapter/slurm/matched_4.slurm"
sbatch "$chapter/slurm/matched_4_metrics.slurm"
```

05 · Controlled homophily

In the supplied code, `depth_2_4_8` provides the eight-layer results for Table 6 and the data for Figures 10 and 11. Table 6 subtracts the two accuracies after rounding each to two decimals. The separate `depth_7_8` experiment produces `factorial_changes.csv`.

Prepare inputs

```bash
bash scripts/prepare.sh natural
bash scripts/prepare.sh homophily
```

Submit jobs

```bash
chapter=oversmoothing/05_homophily
sbatch "$chapter/slurm/depth_2_4_8.slurm"
sbatch "$chapter/slurm/depth_7_8.slurm"
```

06 · Synthetic graphs and learning rates

The learning-rate analysis reuses the 0.01 runs from Chapter 05. All 600 runs in that array must finish before Step 3. The script averages initializations within graphs, then compares learning rates by mean validation accuracy.

Prepare inputs

```bash
bash scripts/prepare.sh natural
bash scripts/prepare.sh homophily
bash scripts/prepare.sh csbm
```

If the Chapter 05 depth 7/8 job has not yet been submitted, submit it once after preparation.

```bash
sbatch oversmoothing/05_homophily/slurm/depth_7_8.slurm
```

Submit jobs

```bash
chapter=oversmoothing/06_csbm_and_lr
sbatch "$chapter/slurm/csbm.slurm"
sbatch "$chapter/slurm/csbm_transition.slurm"
sbatch "$chapter/slurm/learning_rate.slurm"
```

07 · PairNorm ablation

Table 9 compares four normalization variants. Only the prepared graphs from Chapters 05 and 06 are needed.

Prepare inputs

```bash
bash scripts/prepare.sh natural
bash scripts/prepare.sh homophily
bash scripts/prepare.sh csbm
```

Submit jobs

```bash
chapter=oversmoothing/07_pairnorm_ablation
sbatch "$chapter/slurm/pairnorm_ablation.slurm"
```

10 · Long-range bottlenecks

The job generates its own graphs. Table 11 reports baseline accuracy by distance and width. Table 12 compares four models on the difficult conditions.

Submit jobs

```bash
chapter=oversquashing/10_long_range
sbatch "$chapter/slurm/long_range.slurm"
```

11 · Source–target sensitivity

This job generates its own graphs and trains models independently of Chapter 10. Use its own accuracy values for Table 13. The script also prints Pearson and Spearman correlations.

Submit jobs

```bash
chapter=oversquashing/11_sensitivity
sbatch "$chapter/slurm/jacobian.slurm"
```

12 · Real-world rewiring

Table 15 compares targeted and random rewiring at 0.5%, 1% and 2% added edges. It averages three initializations per graph and pairs the five graph replicates by seed.

Prepare inputs

```bash
bash scripts/prepare.sh natural
bash scripts/prepare.sh homophily
bash scripts/prepare.sh rewire
```

Submit jobs

```bash
chapter=oversquashing/12_rewiring
sbatch "$chapter/slurm/rewiring.slurm"
```



## 3. Check completion and calculate the tables

Keep the same shell or set `chapter` again using the line from Step 2. Each row in `configs/` specifies one training run. One Slurm task can process several rows.

```bash
squeue -u "$USER"
for grid in "$chapter"/configs/*.csv; do
    name=$(basename "$grid" .csv)
    total=$(awk 'END {print NR-1}' "$grid")
    done_count=$(find "runs/$name" -type f -name DONE 2>/dev/null | wc -l)
    echo "$name  $done_count / $total"
done
```

When every count is complete, run the chapter's analysis. For Chapter 06, also check that `find runs/depth_7_8 -name DONE -type f | wc -l` returns 600.

```bash
python3 "$chapter/scripts/results.py"
```

After a successful analysis, compare each reference CSV with the newly calculated file of the same name.

```bash
for ref in "$chapter"/tables/*.csv; do
    diff -u "$ref" "runs/tables/$(basename "$ref")"
done
```

- No output means an exact match. A line starting with `-` comes from the reference, and `+` marks a new value. GPU and library differences can affect training. Compare the values at the precision reported in the thesis.
- `_pct` denotes percent and `_pp` denotes percentage points. Accuracy uses the test score at the best validation checkpoint. Some chapters also write supporting CSVs to `runs/tables/`.
- If a run is incomplete, inspect its Slurm log. After the array stops, move only the failed `runs/<job>/<row>` directory without a `DONE` file aside. Fix the cause and resubmit that job. The wrapper skips completed rows and refuses to overwrite partial ones.

---