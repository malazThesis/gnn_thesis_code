"""Summarize completed Slurm jobs for this chapter."""
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from results_io import DSETS, GS, PN, flip, hidden, read, require, write

def holm(ps):
    result={}; last=0
    for i,k in enumerate(sorted(ps,key=ps.get)):
        last=max(last,min(1,(len(ps)-i)*ps[k]))
        result[k]=last
    return result

def screen():
    groups=defaultdict(list)
    for c,s,a,out in read('screening_15'):
        d=DSETS.get(c['dataset'],c['dataset'])
        phase = c['phase']
        m = c['model']
        blocks = [c['search']]
        if c['search']=='both':
            blocks = ['full'] if 'PairNorm' in m else ['baselines','full']
        for block in blocks:
            key=(d,'phase'+phase+'_'+block,int(c['num_layers']),int(c['hidden_channels']),m)
            groups[key].append((s['best_val_acc'],a))
    choices=defaultdict(list)
    for (d,b,l,h,m),runs in groups.items():
        val,test=zip(*runs)
        # Treat numerical noise below 1e-14 as a validation tie before applying the thesis rule.
        choices[d,b].append((-round(mean(val),14),l,h,m,mean(test)*100,100*stdev(test) if len(test)>1 else ''))
    rows=[]
    for (d,b),candidates in sorted(choices.items()):
        _,l,h,m,a,sd=min(candidates)
        rows.append([d,b,m.replace('PairNorm','+PN'),l,h,a,sd])
    require(len(rows)==60,'screening blocks')
    write('table02',rows)
    tests={(d,k):v for d,k,m,l,h,v,sd in rows}
    effects=defaultdict(list)
    details=[]
    for (d,block,l,h,m),runs in sorted(groups.items()):
        if not block.endswith('_full') or not m.endswith('PairNorm'): continue
        base=m.removesuffix('PairNorm')
        baseline=groups[d,block,l,h,base]
        require(len(baseline)==len(runs)>0,(d,block,m,l,h))
        without=100*mean(a for _,a in baseline)
        with_pn=100*mean(a for _,a in runs)
        effects[d,block].append(with_pn-without)
        details.append([d,block,l,h,base,without,with_pn,with_pn-without])
    write('paired_screen',details,['dataset','block','depth','hidden','model','baseline_pct','pn_pct','delta_pp'])
    fig7=[]
    for d in sorted({k[0] for k in tests}):
        a,b,c,e=[tests[d,k] for k in ('phase1_baselines','phase1_full','phase2_baselines','phase2_full')]
        fig7.append([d,b-a,e-c,mean(effects[d,'phase1_full']),mean(effects[d,'phase2_full'])])
    write('figure07',fig7)

def matched():
    scores=defaultdict(dict); metrics=defaultdict(list); selected={}
    for c,s,a,out in read('matched_4_metrics'):
        d=DSETS.get(c['dataset'],c['dataset'])
        selected[d]=float(c['lr'])
        if c['num_layers']=='8': metrics[d,c['model']].append(hidden(out,800,c['model']))
    for c,s,a,out in read('matched_4'):
        d=DSETS.get(c['dataset'],c['dataset'])
        if float(c['lr'])!=selected[d]:continue
        scores[d,c['model'],int(c['num_layers'])][c['seed'],c['split_idx']]=a
    rows=[]
    for d,lr in selected.items():
        require(all(len(metrics[d,m])==10 for m in (GS,PN)),d)
        pairs=sorted(scores[d,GS,4])
        require(len(pairs)==10,d)
        gs,pn=[[scores[d,m,8][p]-scores[d,m,4][p] for p in pairs] for m in (GS,PN)]
        diff=[y-x for x,y in zip(gs,pn)]
        p=holm(dict(enumerate(map(flip,[gs,pn,diff]))))[2]
        # Holm adjustment across three contrasts within this dataset.
        ratios=[mean(v[i] for v in metrics[d,PN])/mean(v[i] for v in metrics[d,GS]) for i in [0,2]]
        rows.append([d,lr,-100*mean(gs),-100*mean(pn),100*mean(diff),p,mean(diff)/stdev(diff),*ratios])
    write('table04',rows)


if __name__ == "__main__":
    screen()
    matched()
