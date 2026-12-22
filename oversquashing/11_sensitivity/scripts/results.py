"""Summarize completed Slurm jobs for this chapter."""
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from results_io import MODELS, read, require, specificity, write

def jac():
    rows=defaultdict(list)
    for c,s,a,out in read('jacobian'):
        key=c['distance'],c['bottleneck_width'],MODELS[c['model']]
        rows[key].append((a*100,specificity(s),specificity(s,'signal'),specificity(s,'fro')))
    require(len(rows)==16 and all(len(v)==15 for v in rows.values()),'Jacobian grid')
    data=[[*k,*map(mean,zip(*v))] for k,v in sorted(rows.items())]
    write('table13',data)
    from scipy.stats import pearsonr,spearmanr
    x,y=zip(*[r[4:6] for r in data])
    print('Pearson', pearsonr(x,y)[0], 'Spearman', spearmanr(x,y)[0])


if __name__ == "__main__":
    jac()
