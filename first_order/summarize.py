"""Aggregate only completed measured runs; retain seed and checkpoint variation."""
import argparse
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('runs',nargs='+')
p.add_argument('--output',default='first_order/results')
a=p.parse_args()
out=Path(a.output)
out.mkdir(parents=True,exist_ok=True)
valid=[]
for r in map(Path,a.runs):
    if (r/'status.json').exists() and json.loads((r/'status.json').read_text())['status']=='complete' and (r/'gradients.csv').exists():
        valid.append(r)
if not valid:
    raise SystemExit('No completed measured runs')
frames={}
for name in ['gradients','runtime','optimization']:
    frames[name]=pd.concat([pd.read_csv(r/f'{name}.csv').assign(run=str(r)) for r in valid],ignore_index=True)
    frames[name].to_csv(out/f'{name}.csv',index=False)
g,t,l=(frames[x] for x in ['gradients','runtime','optimization'])
# Report per-seed means first, so checkpoints do not masquerade as independent seeds.
seed=g.groupby(['seed','k'])[['cosine','relative_l2','norm_ratio']].mean().reset_index()
seed.to_csv(out/'per_seed_fidelity.csv',index=False)
fidelity=seed.groupby('k').agg(cosine=('cosine','mean'),cosine_std=('cosine','std'),relative_l2=('relative_l2','mean'),relative_l2_std=('relative_l2','std'),n_seeds=('seed','nunique'))
fidelity.to_csv(out/'fidelity_summary.csv')
rows=[]
for (k,method),measurements in t.groupby(['k','method']):
    f=fidelity.loc[k]
    loss=l[(l.k==k)&(l.method==method)].sort_values('step').groupby(['run','seed']).tail(1).loss.mean()
    initial=l[(l.k==k)&(l.method==method)&(l.step==0)].loss.mean()
    rows.append(dict(K=k,Method=method,Cosine=f['cosine'] if method=='fo' else None,
                     Cosine_std=f.cosine_std if method=='fo' else None,
                     Relative_L2=f.relative_l2 if method=='fo' else None,
                     Relative_L2_std=f.relative_l2_std if method=='fo' else None,
                     Initial_loss=initial,Final_loss=loss,Runtime_s=measurements.seconds.mean(),
                     Peak_memory_GiB=measurements.peak_allocated_gib.mean()))
summary=pd.DataFrame(rows)
summary.to_csv(out/'summary.csv',index=False)
def cell(v):
    if pd.isna(v):
        return 'N/A'
    return format(v,'.9g') if isinstance(v,(float,int)) else str(v)
table = ['| '+' | '.join(summary.columns)+' |', '| '+' | '.join(['---']*len(summary.columns))+' |']
table += ['| '+' | '.join(cell(v) for v in row)+' |' for row in summary.itertuples(index=False,name=None)]
(out/'summary.md').write_text('\n'.join(table)+'\n')
ratios=[]
for k,group in summary.groupby('K'):
    x=group.set_index('Method')
    ratios.append(dict(k=k,runtime_speedup=x.loc['exact','Runtime_s']/x.loc['fo','Runtime_s'],
                       memory_reduction=1-x.loc['fo','Peak_memory_GiB']/x.loc['exact','Peak_memory_GiB']))
pd.DataFrame(ratios).to_csv(out/'speedup.csv',index=False)
plt.errorbar(fidelity.index,fidelity.cosine,yerr=fidelity.cosine_std.fillna(0),marker='o',capsize=4)
plt.xlabel('Inner realignment steps K');plt.ylabel('Gradient cosine similarity')
plt.gca().ticklabel_format(axis='y',style='plain',useOffset=False)
plt.xticks(fidelity.index);plt.tight_layout();plt.savefig(out/'cosine_vs_k.png',dpi=180);plt.savefig(out/'cosine_vs_k.pdf');plt.close()
fig,axes=plt.subplots(2,len(sorted(l.k.unique())),figsize=(5*len(l.k.unique()),7),squeeze=False)
for col,k in enumerate(sorted(l.k.unique())):
    ax=axes[0,col]
    for method in ['fo','exact']:
        subset=l[(l.k==k)&(l.method==method)].copy()
        z=subset.groupby('step').loss.agg(['mean','std'])
        ax.plot(z.index,z['mean'],label=method,linestyle='--' if method=='exact' else '-')
        ax.fill_between(z.index,z['mean']-z['std'].fillna(0),z['mean']+z['std'].fillna(0),alpha=.15)
        subset['delta']=subset.loss-subset.groupby(['run','seed']).loss.transform('first')
        d=subset.groupby('step').delta.agg(['mean','std'])
        axes[1,col].plot(d.index,d['mean'],label=method,linestyle='--' if method=='exact' else '-')
        axes[1,col].fill_between(d.index,d['mean']-d['std'].fillna(0),d['mean']+d['std'].fillna(0),alpha=.15)
    ax.set(title=f'K={k}',xlabel='Outer iteration',ylabel='Post-realignment adversarial CE')
    ax.legend()
    axes[1,col].set(xlabel='Outer iteration',ylabel='CE change from initial value')
    axes[1,col].legend()
fig.tight_layout();fig.savefig(out/'optimization.png',dpi=180);fig.savefig(out/'optimization.pdf')
print((out/'summary.md').read_text())
