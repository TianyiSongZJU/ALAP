#!/usr/bin/env python3
"""Aggregate the standard-FO initial-checkpoint pilot, separately from main study."""
import argparse
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--root',default='first_order/followup_runs')
p.add_argument('--output',default='first_order/followup_results')
a=p.parse_args()
root=Path(a.root);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
runs=[root/f'seed_{seed}' for seed in [42,123,3407]]
for r in runs:
    assert json.loads((r/'status.json').read_text())['status']=='complete'
frames={}
for name in ['runtime','fidelity','implementation_agreement']:
    x=pd.concat([pd.read_csv(r/f'{name}.csv') for r in runs],ignore_index=True)
    x.to_csv(out/f'{name}.csv',index=False)
    frames[name]=x
x=frames['runtime']
assert len(x)==81
summary=x.groupby(['k','method']).agg(seconds=('seconds','mean'),peak_gib=('peak_allocated_gib','mean'),baseline_gib=('baseline_gib','mean')).reset_index()
summary.to_csv(out/'summary.csv',index=False)
rows=[]
for k,z in summary.groupby('k'):
    z=z.set_index('method')
    s,m,e=(z.loc[v] for v in ['fo_standard','fo_matched','exact'])
    rows.append(dict(k=k,standard_fo_seconds=s.seconds,matched_fo_seconds=m.seconds,exact_seconds=e.seconds,
                standard_fo_peak_gib=s.peak_gib,matched_fo_peak_gib=m.peak_gib,exact_peak_gib=e.peak_gib,
                speedup_vs_exact=e.seconds/s.seconds,memory_reduction_vs_exact=1-s.peak_gib/e.peak_gib,
                speedup_vs_matched_fo=m.seconds/s.seconds,memory_reduction_vs_matched_fo=1-s.peak_gib/m.peak_gib))
comparison=pd.DataFrame(rows)
comparison.to_csv(out/'comparison.csv',index=False)
table=['| '+' | '.join(comparison.columns)+' |','| '+' | '.join(['---']*len(comparison.columns))+' |']
for row in comparison.itertuples(index=False,name=None):
    table.append('| '+' | '.join(format(v,'.7g') for v in row)+' |')
(out/'comparison.md').write_text('\n'.join(table)+'\n')
for name in ['learning_rate_diagnostic','block_diagnostic']:
    pd.read_csv(runs[0]/f'{name}.csv').to_csv(out/f'{name}.csv',index=False)
d=pd.read_csv(out/'learning_rate_diagnostic.csv')
assert len(d)==8 and d.adjoint_relative_l2.max()<1e-4
assert (d[d.inner_lr==0].relative_l2<1e-5).all()
fig,axes=plt.subplots(1,2,figsize=(10,4))
for k,z in d.groupby('k'):
    axes[0].plot(z.inner_lr,z.cosine,marker='o',label=f'K={k}')
    axes[1].plot(z.inner_lr,z.relative_l2*100,marker='o',label=f'K={k}')
for ax in axes:
    ax.set_xscale('symlog',linthresh=2e-5)
    ax.set_xlabel('Inner SGD learning rate');ax.legend()
axes[0].set_ylabel('Gradient cosine similarity');axes[0].ticklabel_format(axis='y',useOffset=False)
axes[1].set_ylabel('Relative L2 error (%)')
fig.tight_layout();fig.savefig(out/'learning_rate_diagnostic.png',dpi=180);fig.savefig(out/'learning_rate_diagnostic.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4))
methods=['fo_standard','fo_matched','exact']
for j,method in enumerate(methods):
    z=summary[summary.method==method].sort_values('k')
    positions=list(range(len(z)))
    axes[0].bar([v+(j-1)*.25 for v in positions],z.seconds,width=.25,label=method)
    axes[1].bar([v+(j-1)*.25 for v in positions],z.peak_gib,width=.25,label=method)
for ax in axes:
    ax.set_xticks(range(3),[2,4,8]);ax.set_xlabel('Inner steps K');ax.legend(fontsize=8)
axes[0].set_ylabel('Gradient-computation time (s)');axes[1].set_ylabel('Peak allocated GPU memory (GiB)')
fig.tight_layout();fig.savefig(out/'resources.png',dpi=180);fig.savefig(out/'resources.pdf')
(out/'audit.json').write_text(json.dumps(dict(status='passed',timed_gradients=len(x),lr_diagnostics=len(d),
                     max_adjoint_relative_l2=float(d.adjoint_relative_l2.max()),
                     scope='three seeds; initial checkpoint; three timed repeats; no new outer optimization'),indent=2))
print((out/'comparison.md').read_text())
