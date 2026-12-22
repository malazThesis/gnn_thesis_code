"""Summarize completed Slurm jobs for this chapter."""
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
import itertools
import math

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from results_io import DATA, DSETS, MODELS, flip, only, read, require, write

def rewire():
    values=defaultdict(list); conductance=defaultdict(set)
    for c,s,a,out in read('rewiring'):
        d,m,v=DSETS[c['dataset']],MODELS[c['model']],c['variant']
        budget='0' if v=='original' else str(float(c.get('budget_fraction','.01'))*100)
        rep=int(c['replicate_seed'])
        values[d,m,v,budget,rep].append(a)
        conductance[d,v,budget,rep].add(s['fixed_cut_conductance'])
    require(len(values)==140 and all(len(q)==3 for q in values.values()),'rewiring grid')
    require(len(conductance)==70 and all(len(q)==1 for q in conductance.values()),'graph identity')
    acc=defaultdict(dict); phi=defaultdict(list)
    for (d,m,v,b,g),a in values.items(): acc[d,m,v,b][g]=mean(a)
    for (d,v,b,g),s in conductance.items(): phi[d,v,b].append(only(s))
    write('conductance_detail',[[*k,mean(x),stdev(x)] for k,x in sorted(phi.items())],
          ['dataset','variant','budget_pct','mean','sd'])
    write('rewiring_detail',[[*k,mean(x.values())*100,stdev(x.values())*100] for k,x in sorted(acc.items())],
          ['dataset','model','variant','budget_pct','accuracy_pct','sd_pct'])
    rows=[]
    for d,m,b in itertools.product(DATA,['GS','PN'],['0.5','1.0','2.0']):
        a=acc[d,m,'targeted',b]; r=acc[d,m,'random',b]
        require(a.keys()==r.keys() and len(a)==5,(d,m,b))
        delta=[a[g]-r[g] for g in sorted(a)]
        center=mean(delta); radius=2.7764451051977987*stdev(delta)/math.sqrt(5)
        rows.append([d,m,b,center*100,(center-radius)*100,(center+radius)*100,
                    sum(v>0 for v in delta),sum(v<0 for v in delta),flip(delta)])
    write('table15',rows)


if __name__ == "__main__":
    rewire()
