"""Check completeness, finite measurements and matching data in final run artifacts."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--root',default='first_order/runs')
a=p.parse_args()
root=Path(a.root)
counts=dict(gradient_pairs=0,gradient_benchmarks=0,objective_evaluations=0)
for seed in [42,123,3407]:
    hashes=[]
    for k in [2,4,8]:
        path=root/f'seed_{seed}_k_{k}_measured'
        config=json.loads((path/'config.json').read_text())
        assert json.loads((path/'status.json').read_text())['status']=='complete'
        assert config['visible_devices']=='1'
        assert config['precision']=='float32' and config['seq_len']==512
        assert config['checkpoint'] and config['steps']==20
        assert config['lora_rank']==8 and config['lora_alpha']==32
        hashes.append(config['batch_sha256'])
        correctness=json.loads((path/f'correctness_k_{k}.json').read_text())
        assert correctness['theta_k_max_abs_difference']==0
        assert all(x['passed'] for x in correctness['finite_differences'])
        g=pd.read_csv(path/'gradients.csv')
        t=pd.read_csv(path/'runtime.csv')
        l=pd.read_csv(path/'optimization.csv')
        assert len(g)==10 and len(t)==20 and len(l)==42
        assert set(g.step)=={0,5,10,15,20}
        assert g.theta_k_max_abs_difference.eq(0).all()
        assert set(g.origin)=={'fo','exact'}
        for _,z in l.groupby('method'):
            assert list(z.step)==list(range(21))
        for frame in [g,t,l]:
            assert np.isfinite(frame.select_dtypes('number').to_numpy()).all()
        assert (t.peak_allocated_gib<24).all()
        counts['gradient_pairs']+=len(g)
        counts['gradient_benchmarks']+=len(t)
        counts['objective_evaluations']+=len(l)
    assert len(set(hashes))==1, 'Each seed must share batches across K'
print(json.dumps(dict(status='passed',**counts),indent=2))
