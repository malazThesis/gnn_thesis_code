"""Summarize completed Slurm jobs for this chapter."""
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from results_io import GS, PN, gh, hidden, read, require, write

def ablation():
    x=defaultdict(list)
    labels={GS:'Baseline',PN:'Full PairNorm','GraphSAGECenterNorm':'Center only','GraphSAGEScaleNorm':'Scale only'}
    for c,s,a,out in read('pairnorm_ablation'):
        d,h,g=gh(c)
        nde,rank,_=hidden(out,s['epochs'])
        x[d,labels[c['model']],float(c['lr'])].append([a*100,nde,rank])
    require(len(x)==12 and all(len(v)==25 for v in x.values()),'ablation grid')
    write('table09',[[*k,*[f(vals) for vals in zip(*v) for f in (mean,stdev)]] for k,v in sorted(x.items())])


if __name__ == "__main__":
    ablation()
