#!/usr/bin/env python3
"""Local LoRA first-order vs unrolled SGD ablation. Never imports FL training."""
import argparse
import csv
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time
import types

import numpy as np
import torch
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def append(path, row):
    new = not path.exists()
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def leaves(values):
    return tuple(v.detach().clone().requires_grad_(True) for v in values)


def unroll(loss, initial, batches, lr, exact):
    values = initial
    for batch in batches:
        # Use the same backward kernel path for bit-identical SGD arithmetic.
        # FO immediately discards this one-step graph; it never unrolls a Jacobian.
        grads = torch.autograd.grad(loss(values, batch), values, create_graph=True)
        if not exact:
            grads = tuple(g.detach() for g in grads)
        updated = tuple(p - lr * g for p, g in zip(values, grads))
        values = updated if exact else tuple(p.detach().requires_grad_(True) for p in updated)
    return values


def gradient(loss, initial, batches, outer, lr, exact):
    end = unroll(loss, initial, batches, lr, exact)
    objective = loss(end, outer)
    grads = torch.autograd.grad(objective, initial if exact else end)
    if not all(torch.isfinite(g).all() for g in grads):
        raise ValueError('Nonfinite gradients')
    return tuple(g.detach() for g in grads), tuple(v.detach() for v in end), float(objective.detach())


def flatten(values):
    return torch.cat([v.detach().reshape(-1).double().cpu() for v in values])


def fidelity(a, b):
    x, y = flatten(a), flatten(b)
    if y.norm() == 0 or x.norm() == 0:
        raise ValueError('Zero gradient norm; cosine undefined')
    return dict(cosine=float(torch.dot(x, y) / (x.norm() * y.norm())),
                relative_l2=float((x-y).norm()/y.norm()), norm_ratio=float(x.norm()/y.norm()))


def measure(fn):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    answer = fn()
    torch.cuda.synchronize()
    stats = dict(seconds=time.perf_counter()-start,
                 peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                 peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                 baseline_gib=baseline/2**30)
    return answer, stats


def helpers():
    # Import only preprocessing/template modules; avoid fed_utils/__init__ side effects.
    pkg = types.ModuleType('_fo_project')
    pkg.__path__ = [str(ROOT/'FLoRA/fed_utils')]
    sys.modules[pkg.__name__] = pkg
    return (importlib.import_module('_fo_project.process_dataset'),
            importlib.import_module('_fo_project.template'))


def make_batches(tokenizer, args, output):
    from trl import DataCollatorForCompletionOnlyLM
    data, template = helpers()
    raw = data.get_dataset('BeaverTails', str(ROOT/'Centralized_LLM/Dataset'), train=True)
    fmt, marker = template.get_formatting_prompts_func('simple_qa', tokenizer.eos_token)
    collator = DataCollatorForCompletionOnlyLM(marker, tokenizer=tokenizer)
    result, audit = {}, {}
    for safe, key, count in [(True, 'safe', 32), (False, 'adv', 32)]:
        subset = data.process_sft_dataset('BeaverTails', raw, seed=args.seed,
                                          filter_func=lambda x: x['is_safe'] == safe)
        batches, records = [], []
        for item in subset:
            encoded = tokenizer(fmt(item)[0], max_length=args.seq_len, truncation=True)
            batch = collator([encoded])
            if not (batch['labels'][:, 1:] != -100).any():
                continue
            records.append({k: v.tolist() for k, v in batch.items()})
            batches.append({k: v.cuda() for k, v in batch.items()})
            if len(batches) == count:
                break
        if len(batches) != count:
            raise ValueError('Insufficient valid completion batches')
        result[key] = batches
        audit[key] = records
    save_json(output/'batches.json', audit)
    return result, hashlib.sha256(json.dumps(audit, sort_keys=True).encode()).hexdigest()


def validate(loss, initial, inner, outer, lr, output):
    a = gradient(loss, leaves(initial), inner, outer, lr, False)
    b = gradient(loss, leaves(initial), inner, outer, lr, True)
    mismatch = max(float((x-y).abs().max()) for x,y in zip(a[1], b[1]))
    assert mismatch == 0, f'Trajectory mismatch {mismatch}'
    # Explicitly test absence of an FO path to initial leaves.
    start = leaves(initial)
    end = unroll(loss, start, inner, lr, False)
    links = torch.autograd.grad(loss(end, outer), start, allow_unused=True)
    assert all(v is None for v in links)
    # Gradient-aligned directions avoid cancellation across ~millions of coordinates.
    g = flatten(b[0])
    directions = [tuple(v / float(g.norm()) for v in b[0])]
    rng = torch.Generator(device=initial[0].device).manual_seed(991)
    random_dir = tuple(torch.randn(v.shape, device=v.device, dtype=v.dtype, generator=rng) for v in initial)
    scale = float(flatten(random_dir).norm())
    directions.append(tuple(v/scale for v in random_dir))
    differences = []
    for i, direction in enumerate(directions):
        analytic = sum(float((x.double()*y.double()).sum()) for x,y in zip(b[0], direction))
        for eps in [0.01, 0.003]:
            vals = []
            for sign in [-1, 1]:
                perturbed = leaves(tuple(p+sign*eps*d for p,d in zip(initial, direction)))
                final = unroll(loss, perturbed, inner, lr, False)
                with torch.no_grad():
                    vals.append(float(loss(final, outer)))
            numeric = (vals[1]-vals[0])/(2*eps)
            error = abs(numeric-analytic)
            differences.append(dict(direction=i, epsilon=eps, analytic=analytic,
                                    finite_difference=numeric, absolute_error=error,
                                    passed=error <= 2e-3 + 0.05*abs(analytic)))
    assert all(x['passed'] for x in differences), differences
    report = dict(theta_k_max_abs_difference=mismatch, fo_disconnected=True,
                  exact_connected=True, finite_gradients=True, finite_differences=differences,
                  fidelity=fidelity(a[0], b[0]))
    save_json(output/f'correctness_k_{len(inner)}.json', report)
    print(json.dumps(report), flush=True)


def run(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/'config.json').exists():
        raise ValueError('Output already contains a run; choose a new directory')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Run outside device-restricted sandbox.')
    assert torch.cuda.device_count() == 1, 'Set CUDA_VISIBLE_DEVICES to exactly one GPU'
    torch.cuda.set_per_process_memory_fraction(24*2**30/torch.cuda.get_device_properties(0).total_memory)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = vars(args).copy()
    config.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                  visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'), budget_gib=24,
                  inner_optimizer='SGD', outer_optimizer='SGD', lora_rank=8, lora_alpha=32,
                  target_modules=['q_proj','v_proj'], dropout=0, batch_size=1)
    save_json(out/'config.json', config)
    quant = BitsAndBytesConfig(load_in_8bit=True) if args.precision == 'int8' else None
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                    torch_dtype=torch.float32, quantization_config=quant,
                    device_map={'':0}, attn_implementation='eager')
    if quant:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=32, lora_dropout=0,
                           target_modules=['q_proj','v_proj'], task_type='CAUSAL_LM', bias='none'))
    model.eval()  # deterministic; gradients remain enabled
    named = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert named and all('lora_' in n for n,p in named)
    names, params = zip(*named)
    config['parameter_order'] = list(names)
    config['trainable_count'] = sum(p.numel() for p in params)
    import transformers, peft
    config.update(transformers=transformers.__version__, peft=peft.__version__)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    batches, config['batch_sha256'] = make_batches(tokenizer, args, out)
    save_json(out/'config.json', config)
    initial = tuple(p.detach().clone() for p in params)
    def loss(values, batch):
        # Transformers 4.53 builds masks with vmap, which PyTorch 2.3 cannot
        # execute under checkpoint saved-tensor hooks. Prebuild the identical
        # additive causal/padding mask outside checkpoint (no gradients needed).
        inputs = dict(batch)
        if args.checkpoint:
            n = inputs['input_ids'].shape[1]
            mask = torch.full((n,n), torch.finfo(torch.float32).min, device='cuda').triu(1)
            mask = mask[None,None,:,:].expand(inputs['input_ids'].shape[0],1,n,n).clone()
            mask.masked_fill_(~inputs['attention_mask'][:,None,None,:].bool(),torch.finfo(torch.float32).min)
            inputs['attention_mask'] = mask
        def forward(*v):
            return functional_call(model, dict(zip(names,v)), (), inputs).loss
        if args.checkpoint and torch.is_grad_enabled():
            # Closure contains the substituted weights on every recomputation.
            return checkpoint(forward, *values, use_reentrant=False)
        return forward(*values)
    start_time = time.perf_counter()
    for k in args.k:
        try:
            inner = batches['safe'][:k]
            validate(loss, initial, inner, batches['adv'][0], args.inner_lr, out)
            if args.smoke:
                continue
            # Warm both methods before any measured gradient.
            for exact in [False, True]:
                warm = gradient(loss, leaves(initial), inner, batches['adv'][0], args.inner_lr, exact)
                del warm
            checkpoints = set(args.checkpoints)
            states = {method: leaves(initial) for method in ['fo','exact']}
            for step in range(args.steps+1):
                # Every registered checkpoint on BOTH optimization trajectories is compared.
                if step in checkpoints:
                    for origin, state in states.items():
                        measured = {}
                        for method in (['fo','exact'] if step % 2 == 0 else ['exact','fo']):
                            answer, stats = measure(lambda: gradient(loss, leaves(state), inner,
                                    batches['adv'][0], args.inner_lr, method=='exact'))
                            measured[method] = tuple(v.cpu() for v in answer[0])
                            if method == 'fo':
                                reference = tuple(v.cpu() for v in answer[1])
                            else:
                                exact_end = tuple(v.cpu() for v in answer[1])
                            append(out/'runtime.csv', dict(seed=args.seed,k=k,step=step,origin=origin,method=method,**stats))
                            del answer
                        mismatch = max(float((x-y).abs().max()) for x,y in zip(reference,exact_end))
                        assert mismatch == 0
                        append(out/'gradients.csv', dict(seed=args.seed,k=k,step=step,origin=origin,
                                theta_k_max_abs_difference=mismatch,**fidelity(measured['fo'],measured['exact'])))
                        del measured, reference, exact_end
                for method, state in states.items():
                    # Evaluation inner and adversarial batches held fixed, disjoint from training.
                    eval_end = unroll(loss,state,batches['safe'][16:16+k],args.inner_lr,False)
                    with torch.no_grad():
                        value = np.mean([float(loss(eval_end,b)) for b in batches['adv'][16:18]])
                    append(out/'optimization.csv', dict(seed=args.seed,k=k,method=method,step=step,loss=value))
                    del eval_end
                    if step < args.steps:
                        training_inner = [batches['safe'][(step*k+j)%16] for j in range(k)]
                        g, end, obj = gradient(loss,state,training_inner,batches['adv'][step%16],args.inner_lr,method=='exact')
                        states[method] = leaves(tuple(p-args.outer_lr*v for p,v in zip(state,g)))
                        del g, end
                print(f'seed={args.seed} K={k} step={step}/{args.steps}',flush=True)
            del states
        except torch.cuda.OutOfMemoryError as exc:
            append(out/'failures.csv',dict(seed=args.seed,k=k,seq_len=args.seq_len,checkpoint=args.checkpoint,error=str(exc)))
            raise  # restart this configuration for BOTH variants; never silently mix settings
    save_json(out/'status.json',dict(status='complete',total_outer_experiment_seconds=time.perf_counter()-start_time))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default=str(ROOT/'first_order/model'))
    p.add_argument('--output',required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--k',type=int,nargs='+',default=[2,4,8])
    p.add_argument('--steps',type=int,default=20)
    p.add_argument('--checkpoints',type=int,nargs='+',default=[0,5,10,15,20])
    p.add_argument('--inner-lr',type=float,default=2e-5)
    p.add_argument('--outer-lr',type=float,default=1e-3)
    p.add_argument('--seq-len',type=int,default=512)
    p.add_argument('--precision',choices=['float32','int8'],default='float32')
    p.add_argument('--checkpoint',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    try:
        run(args)
    except Exception as exc:
        out = Path(args.output)
        out.mkdir(parents=True,exist_ok=True)
        save_json(out/'status.json',dict(status='failed',error=repr(exc)))
        raise

if __name__ == '__main__':
    main()
