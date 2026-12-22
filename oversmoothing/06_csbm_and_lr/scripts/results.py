"""Summarize completed Slurm jobs for this chapter."""
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev
import itertools

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from results_io import DATA, GS, PN, gh, read, require, write

def csbm():
    x=defaultdict(list)
    for c,s,a,out in read('csbm'):
        d,h,g=gh(c)
        key=('0.25' if 'fs025' in c['data_path'] else '0.50',h,'GS' if c['model']==GS else 'GS+PN',int(c['num_layers']))
        x[key].append(100*a)
    write('csbm_depth',[[*k,mean(v),stdev(v)] for k,v in sorted(x.items())],['feature_signal','h','model','depth','accuracy_pct','sd_pct'])

def transition():
    x=defaultdict(list)
    for c,s,a,out in read('csbm_transition'):
        key=('0.25' if 'fs025' in c['data_path'] else '0.50','GS' if c['model']==GS else 'GS+PN',int(c['num_layers']))
        x[key].append(100*a)
    require(len(x)==24 and all(len(v)==5 for v in x.values()),'cSBM transition')
    write('transition_depth',[[*k,mean(v),stdev(v)] for k,v in sorted(x.items())],['feature_signal','model','depth','accuracy_pct','sd_pct'])

def lr():
    x=defaultdict(list); val=defaultdict(list)
    for k in ['depth_7_8','learning_rate']:
        for c,s,a,out in read(k):
            d,h,g=gh(c)
            if h!='0.1' or c['num_layers']!='8':continue
            key=(d,c['model'],float(c['lr']),g)
            x[key].append(100*a); val[key].append(s['best_val_acc'])
    require(len(x)==80 and all(len(v)==5 for v in x.values()),'lr grid')
    details=[]
    for d,m in itertools.product(DATA,[GS,PN]):
        by_lr={}
        for rate in [.001,.003,.01,.03]:
            u=[mean(x[d,m,rate,g]) for g in range(1,6)]
            by_lr[rate]=mean(mean(val[d,m,rate,g]) for g in range(1,6))
            details.append([d,m,rate,mean(u),stdev(u),by_lr[rate]])
        print(d,m,'best validation LR',max(by_lr,key=by_lr.get))
    write('lr_details',details,['dataset','model','lr','mean_pct','sd_pct','val_fraction'])


if __name__ == "__main__":
    csbm()
    transition()
    lr()
