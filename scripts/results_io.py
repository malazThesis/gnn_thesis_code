"""Read the training outputs and write new result tables under runs/tables."""
import csv
import itertools
from statistics import mean
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {p.stem: p for kind in ("oversmoothing", "oversquashing")
           for p in (ROOT / kind).glob("*/configs/*.csv")}


def read(test):
    with CONFIGS[test].open(newline="") as grid:
        for i, row in enumerate(csv.DictReader(grid)):
            folder = ROOT / "runs" / test / str(i)
            if not (folder / "DONE").is_file():
                raise FileNotFoundError(f"Incomplete run: {folder}")
            summary, = folder.glob("*_summary.json")
            result = json.loads(summary.read_text())
            for key in ("dataset", "model", "num_layers", "hidden_channels", "seed",
                        "split_idx", "distance", "bottleneck_width", "init_seed",
                        "replicate_seed", "graph_seed", "data_path", "variant"):
                # Older Planetoid summaries omit the default split.
                if key == "split_idx" and row.get("search") == "both":
                    result.setdefault(key, 0)
                if key in row and str(result[key]) != row[key]:
                    raise ValueError(f"{key} mismatch in {folder}")
            if "lr" in row and float(row["lr"]) != result.get("lr", result.get("learning_rate")):
                raise ValueError(f"Learning rate mismatch in {folder}")
            acc = result.get("best_test_acc_at_best_val", result.get("best_test_accuracy_at_best_val"))
            yield row, result, acc, folder


def write(name, rows, header=None):
    if header is None:
        header = HEADERS[name]
    dest = ROOT / "runs" / "tables" / (name + ".csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(dest)


HEADERS = {
    'table02': ['dataset', 'block', 'model', 'depth', 'hidden', 'accuracy_pct', 'sd_pct'],
    'table04': ['dataset', 'lr', 'gs_loss_pp', 'pn_loss_pp', 'interaction_pp', 'holm_p', 'dz', 'nde_ratio', 'rank_ratio'],
    'table06': ['dataset', 'h', 'gs_pct', 'pn_pct', 'gain_pp', 'gs_nde', 'pn_nde', 'gs_rank', 'pn_rank'],
    'table09': ['dataset', 'variant', 'lr', 'accuracy_pct', 'sd_pct', 'nde', 'nde_sd', 'rank', 'rank_sd'],
    'table11': ['d', 'B1_pct', 'B2_pct', 'B4_pct', 'B8_pct'],
    'table12': ['variant', 'accuracy_pct', 'sd_pct', 'specificity', 'specificity_sd'],
    'table13': ['d', 'B', 'variant', 'accuracy_pct', 'fd', 'signal_jac', 'full_jac'],
    'table15': ['dataset', 'model', 'budget_pct', 'mean_pp', 'lo_pp', 'hi_pp', 'positive', 'negative', 'p'],
    'figure07': ['dataset', 'selected_p1', 'selected_p2', 'matched_p1', 'matched_p2'],
    'figure10': ['dataset', 'h', 'model', 'depth', 'mean', 'std', 'count'],
    'figure11': ['regime', 'dataset', 'h', 'model', 'depth', 'epoch', 'n', 'nde_mean', 'nde_std', 'rank_ratio_mean', 'rank_ratio_std'],
}

GS='GraphSAGE'
PN='GraphSAGEPairNorm'
MODELS={GS:'GS',PN:'PN',GS+'Rewired':'RW',PN+'Rewired':'PN+RW'}
DATA=('PubMed','Roman-Empire')
LEVELS=('0.1','0.5','0.9')
DSETS={'pubmed':'PubMed','roman_empire':'Roman-Empire','Roman-empire':'Roman-Empire'}
stats_keys=('normalized_dirichlet_energy','effective_rank','effective_rank_ratio')


def only(items):
    item,=items
    return item


def require(test,what):
    if not test: raise ValueError(what)


def hidden(out,epoch,model=None):
    metrics=out if out.is_file() else only(out.glob('*_oversmoothing.csv'))
    with metrics.open() as f:
        rows=[x for x in csv.DictReader(f) if int(x['epoch'])==epoch and int(x['embedding_dim'])==128]
    if model is not None:
        layer='pns.6' if model==PN else 'convs.6'
        x=only(y for y in rows if y['layer_name']==layer)
    else:
        last=max(int(x['layer_index']) for x in rows)
        x=only(y for y in rows if int(y['layer_index'])==last)
    return tuple(float(x[k]) for k in stats_keys)


def gh(c):
    p=c['data_path']
    ds='cSBM' if 'csbm' in p else ('PubMed' if 'pubmed' in p else 'Roman-Empire')
    return ds,'0.'+re.search('_h0([159])_',p)[1],int(re.search('seed([0-9]+).pt$',p)[1])


def flip(a):
    observed=abs(mean(a))
    return sum(abs(mean(x*y for x,y in zip(a,s)))>=observed-1e-15
               for s in itertools.product([-1,1],repeat=len(a)))/2**len(a)


def specificity(s,kind=''):
    keys=(['matched_influence_mean','distractor_influence_mean'] if not kind else
          ['jacobian_'+label+'_'+kind+'_mean' for label in ('matched','distractor')])
    a,b=(s[k] for k in keys)
    require(a+b>0,(keys,a,b))
    return a/(a+b)
