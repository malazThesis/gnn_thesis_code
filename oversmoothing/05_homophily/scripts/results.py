"""Summarize completed Slurm jobs for this chapter."""
import sys
from pathlib import Path
from collections import defaultdict
from decimal import Decimal
from statistics import mean, stdev
import itertools

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from results_io import DATA, GS, LEVELS, PN, gh, hidden, read, require, write

def low():
    acc=defaultdict(list); ts=defaultdict(list); endpoint=defaultdict(list)
    for c,s,a,out in read('depth_2_4_8'):
        d,h,g=gh(c);m=c['model'];l=int(c['num_layers'])
        require(g==int(c['seed'])==s['graph_seed'],out)
        acc[d,h,m,l].append(100*a)
        if l!=8: continue
        endpoint[d,h,m].append(hidden(out,2400))
        if (d,h) not in [('PubMed','0.1'),('Roman-Empire','0.9')]: continue
        for e in map(int,'0,1,2,4,8,16,32,50,100,150,200,300,400,600,800,1000,1200,1400,1600,1800,2000,2200,2400'.split(',')):
            ts[d,h,m,e].append(hidden(out,e))
    write('figure10',[[*k,mean(x),stdev(x),len(x)] for k,x in sorted(acc.items())])
    write('figure11',[['lowlabel',d,h,m,8,e,len(xs),*[f([x[i] for x in xs]) for i in (0,2) for f in (mean,stdev)]]
                       for (d,h,m,e),xs in sorted(ts.items())])
    rows=[]
    for d,h in itertools.product(DATA,LEVELS):
        a,b=[Decimal(format(mean(acc[d,h,m,8]),'.2f')) for m in (GS,PN)]
        rows.append([d,h,a,b,b-a,*[mean(x[i] for x in endpoint[d,h,m]) for i in (0,1) for m in (GS,PN)]])
    write('table06',rows)

def factorial():
    x=defaultdict(list)
    for c,s,a,out in read('depth_7_8'):
        d,h,g=gh(c)
        x[d,h,c['model'],int(c['num_layers']),g].append(100*a)
    rows=[]
    for d,h,m in itertools.product(DATA,LEVELS,[GS,PN]):
        lo,hi=[[mean(x[d,h,m,l,g]) for g in range(1,6)] for l in [7,8]]
        rows.append([d,h,m,mean(lo),mean(hi),mean(hi)-mean(lo)])
    write('factorial_changes',rows,['dataset','h','model','l7_pct','l8_pct','l8_minus_l7_pp'])


if __name__ == "__main__":
    low()
    factorial()
