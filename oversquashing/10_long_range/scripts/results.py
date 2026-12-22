"""Summarize completed Slurm jobs for this chapter."""
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from results_io import MODELS, read, require, specificity, write

def long():
    cells=defaultdict(list); hard=defaultdict(list)
    for c,s,a,out in read('long_range'):
        d,b=int(c['distance']),int(c['bottleneck_width'])
        m=MODELS[c['model']]
        cells[d,b,m].append(a*100)
        if d>=6 and b<=2: hard[m,int(c['graph_seed']),d,b].append((a*100,specificity(s)))
    require(len(cells)==80 and all(len(v)==15 for v in cells.values()),'long grid')
    require(len(hard)==120 and all(len(v)==3 for v in hard.values()),'hard grid')
    write('table11',[[d,*[mean(cells[d,b,'GS']) for b in (1,2,4,8)]] for d in (2,4,6,8,10)])
    # Table 12 uses 30 graph-condition averages per model, each over three initializations.
    rows = []
    for model in MODELS.values():
        cells = [[mean(x) for x in zip(*values)] for key, values in hard.items() if key[0] == model]
        rows.append([model, *[f(x) for x in zip(*cells) for f in (mean, stdev)]])
    write('table12', rows)


if __name__ == "__main__":
    long()
