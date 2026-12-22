# Oversmoothing and oversquashing in graph neural networks

This repository contains the training code, Slurm jobs and results for the thesis.

- **View results** — Open the numbered chapter folder and look in `tables/`.
- **Run an experiment** — Follow [REPO_NOTES.md](REPO_NOTES.md) for setup, job submission and evaluation.

## Oversmoothing

- **04 · Real-world graphs** — Screening on 15 datasets and matched comparisons on four. Tables 2 and 4.
- **05 · Homophily** — Depth effects on PubMed and Roman-Empire. Table 6 and depth changes.
- **06 · Synthetic graphs and learning rates** — cSBM depth experiments and learning-rate sensitivity on real graphs.
- **07 · PairNorm ablation** — Centering, scaling and full PairNorm compared with the baseline. Table 9.

## Oversquashing

- **10 · Long-range learning** — Effects of distance and bottleneck width. Tables 11 and 12.
- **11 · Sensitivity** — Finite differences and Jacobian measurements. Table 13.
- **12 · Rewiring** — Targeted and random edge additions on real graphs. Table 15.

## Reproducing the results

Each chapter contains job files in `slurm/`, training parameters in `configs/` and an evaluation script in `scripts/results.py`. New results go to `runs/tables/` in the repository root.


Worked example · Reproduce Tables 11 and 12

**1. Submit the Chapter 10 job**

Activate the environment described in REPO_NOTES.md. Run these commands from the repository root. This experiment generates its own graphs.

```bash
sbatch oversquashing/10_long_range/slurm/long_range.slurm
squeue -u "$USER"
```

**2. Check completion**

Each of the 600 array tasks trains two configurations. Wait until the job finishes and the count reaches 1,200.

```bash
find runs/long_range -name DONE -type f | wc -l
```

**3. Calculate both tables and compare them with the reference files**

```bash
python3 oversquashing/10_long_range/scripts/results.py &&
for file in table11.csv table12.csv; do
    diff -u "oversquashing/10_long_range/tables/$file" "runs/tables/$file"
done
```

An empty diff means the files match exactly. GPU and library versions can affect training results.

Table 12 covers distances of at least 6 and widths of at most 2. For each model, the script averages three initializations per graph and condition, then reports the mean and sample standard deviation across 30 averages.

Reference accuracy is 58.59% for GraphSAGE, 97.56% with PairNorm and 100.00% with rewiring.



Training runs by chapter

- 04 · Real-world graphs — 12,316
- 05 · Homophily — 780
- 06 · Synthetic graphs and learning rates — 600
- 07 · PairNorm ablation — 300
- 10 · Long-range learning — 1,200
- 11 · Sensitivity — 240
- 12 · Rewiring — 420

The 15,856 runs include all training configurations across the seven chapters. Chapter 06 also reuses the depth 7/8 results from Chapter 05 for the learning rate of 0.01.


