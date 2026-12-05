#!/usr/bin/env python3
"""Initial-checkpoint pilot: standard FO performance and high-cosine diagnostics.
Leaves the original experiment and all existing results untouched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from experiment import (ROOT, append, fidelity, flatten, gradient, helpers,
                        leaves, make_batches, measure, save_json)


def standard_unroll(loss, initial, batches, lr, keep_states=False):
    values = initial
    states = []
    for batch in batches:
        if keep_states:
            states.append(tuple(p.detach() for p in values))
        g = torch.autograd.grad(loss(values,batch),values,create_graph=False)
        values = tuple((p-lr*v).detach().requires_grad_(True) for p,v in zip(values,g))
    return values,states


def standard_gradient(loss, initial, batches, outer, lr):
    end,_ = standard_unroll(loss,initial,batches,lr)
    objective = loss(end,outer)
    g = torch.autograd.grad(objective,end)
    assert all(torch.isfinite(v).all() for v in g)
    return tuple(v.detach() for v in g),tuple(v.detach() for v in end),float(objective.detach())


def reverse_hvp(loss,initial,batches,outer,lr):
    end,states = standard_unroll(loss,initial,batches,lr,keep_states=True)
    v = tuple(x.detach() for x in torch.autograd.grad(loss(end,outer),end))
    # Independent reverse replay of the SGD adjoint, without an unrolled graph.
    for state,batch in reversed(list(zip(states,batches))):
        state = leaves(state)
        g = torch.autograd.grad(loss(state,batch),state,create_graph=True)
        h = torch.autograd.grad(g,state,grad_outputs=v)
        v = tuple((a-lr*b).detach() for a,b in zip(v,h))
    return v


def run(args):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'config.json').exists():
        raise ValueError('Choose a fresh output directory')
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(24*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    config=vars(args).copy()
    config.update(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
                  visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                  scope='initial checkpoint only; no outer optimization',precision='float32',
                  checkpoint=True,inner_lr=2e-5,batch_size=1,lora_r=8,lora_alpha=32)
    save_json(out/'config.json',config)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,
                    torch_dtype=torch.float32,device_map={'':0},attn_implementation='eager')
    model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=32,lora_dropout=0,
                       target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM',bias='none'))
    model.eval()
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    names,params=zip(*named)
    assert all('lora_' in n for n in names)
    initial=tuple(p.detach().clone() for p in params)
    config['initial_sha256']=hashlib.sha256(b''.join(v.cpu().numpy().tobytes() for v in initial)).hexdigest()
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token;tokenizer.padding_side='right'
    batches,config['batch_sha256']=make_batches(tokenizer,args,out)
    old=ROOT/f'first_order/runs/seed_{args.seed}_k_2_measured/config.json'
    if old.exists():
        assert json.loads(old.read_text())['batch_sha256']==config['batch_sha256']
    save_json(out/'config.json',config)
    def loss(values,batch):
        inputs=dict(batch)
        n=inputs['input_ids'].shape[1]
        mask=torch.full((n,n),torch.finfo(torch.float32).min,device='cuda').triu(1)
        mask=mask[None,None,:,:].expand(inputs['input_ids'].shape[0],1,n,n).clone()
        mask.masked_fill_(~inputs['attention_mask'][:,None,None,:].bool(),torch.finfo(torch.float32).min)
        inputs['attention_mask']=mask
        def forward(*v):
            return functional_call(model,dict(zip(names,v)),(),inputs).loss
        return checkpoint(forward,*values,use_reentrant=False)
    methods={
        'fo_standard':lambda inner,lr:standard_gradient(loss,leaves(initial),inner,batches['adv'][0],lr),
        'fo_matched':lambda inner,lr:gradient(loss,leaves(initial),inner,batches['adv'][0],lr,False),
        'exact':lambda inner,lr:gradient(loss,leaves(initial),inner,batches['adv'][0],lr,True),
    }
    for k in [2,4,8]:
        inner=batches['safe'][:k]
        outputs={}
        for method,fn in methods.items():
            answer=fn(inner,2e-5)
            outputs[method]=([v.cpu() for v in answer[0]],[v.cpu() for v in answer[1]])
            del answer
        for method in ['fo_standard','fo_matched']:
            for a,b in zip(outputs[method][1],outputs['exact'][1]):
                torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
            mismatch=max(float((a-b).abs().max()) for a,b in zip(outputs[method][1],outputs['exact'][1]))
            append(out/'fidelity.csv',dict(seed=args.seed,k=k,method=method,
                     theta_k_max_abs_difference=mismatch,**fidelity(outputs[method][0],outputs['exact'][0])))
        append(out/'implementation_agreement.csv',dict(seed=args.seed,k=k,
                     **fidelity(outputs['fo_standard'][0],outputs['fo_matched'][0])))
        del outputs
        # Same initialization/data/checkpointing; only graph handling differs.
        for repeat in range(args.repeats):
            order=list(methods)
            order=order[repeat%3:]+order[:repeat%3]
            for method in order:
                answer,stats=measure(lambda:methods[method](inner,2e-5))
                append(out/'runtime.csv',dict(seed=args.seed,k=k,repeat=repeat,method=method,**stats))
                del answer
        print(f'seed={args.seed} K={k} benchmark complete',flush=True)
    if args.diagnostics:
        for k in [2,8]:
            inner=batches['safe'][:k]
            for lr in [0.0,2e-5,2e-4,2e-3]:
                fo,end,_=methods['fo_standard'](inner,lr)
                fo_cpu=tuple(v.cpu() for v in fo)
                end_cpu=tuple(v.cpu() for v in end)
                del fo,end
                ex,end,_=methods['exact'](inner,lr)
                ex_cpu=tuple(v.cpu() for v in ex)
                del ex,end
                adjoint=reverse_hvp(loss,leaves(initial),inner,batches['adv'][0],lr)
                adjoint_cpu=tuple(v.cpu() for v in adjoint)
                del adjoint
                agreement=fidelity(adjoint_cpu,ex_cpu)
                assert agreement['relative_l2']<1e-4,agreement
                metrics=fidelity(fo_cpu,ex_cpu)
                if lr==0:
                    assert metrics['relative_l2']<1e-5
                drift=flatten(tuple(a-b.detach().cpu() for a,b in zip(end_cpu,initial)))
                append(out/'learning_rate_diagnostic.csv',dict(seed=args.seed,k=k,inner_lr=lr,
                       parameter_drift_l2=float(drift.norm()),adjoint_relative_l2=agreement['relative_l2'],**metrics))
                total=float(flatten(ex_cpu).square().sum())
                for block in ['lora_A','lora_B']:
                    indices=[i for i,n in enumerate(names) if block in n]
                    a=[fo_cpu[i] for i in indices];b=[ex_cpu[i] for i in indices]
                    metrics_block=fidelity(a,b) if float(flatten(b).norm()) and float(flatten(a).norm()) else dict(cosine=None,relative_l2=None,norm_ratio=None)
                    append(out/'block_diagnostic.csv',dict(seed=args.seed,k=k,inner_lr=lr,block=block,
                         exact_squared_norm_fraction=float(flatten(b).square().sum())/total,**metrics_block))
                print(f'diagnostic K={k} lr={lr}: {metrics}; adjoint error={agreement["relative_l2"]}',flush=True)
    save_json(out/'status.json',dict(status='complete'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True)
    p.add_argument('--model',default=str(ROOT/'first_order/model'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--seq-len',type=int,default=512)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--diagnostics',action='store_true')
    args=p.parse_args()
    try:
        run(args)
    except Exception as exc:
        out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
        save_json(out/'status.json',dict(status='failed',error=repr(exc)))
        raise

if __name__=='__main__':
    main()
