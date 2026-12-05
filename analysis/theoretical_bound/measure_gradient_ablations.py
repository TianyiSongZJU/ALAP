#!/usr/bin/env python3
"""Matched-checkpoint diagnostics: per-sequence token means and unit DPO weight."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
from measure_gradient_gap import HERE, ROOT, comparison


def objectives(chosen, rejected, ref_chosen, ref_rejected, n_chosen, n_rejected, beta):
    """Token normalization is inside the sigmoid and also applies to the reference."""
    import torch.nn.functional as F
    seq_margin = (chosen-ref_chosen)-(rejected-ref_rejected)
    token_margin = (chosen-ref_chosen)/n_chosen-(rejected-ref_rejected)/n_rejected
    return {
        'sft_sequence': -chosen.mean(),
        'dpo_sequence': -F.logsigmoid(beta*seq_margin).mean(),
        'dpo_both_token_mean': -F.logsigmoid(beta*token_margin).mean(),
        # Constant reference terms do not affect gradients; include them for an explicit surrogate.
        'dpo_unit_weight': -seq_margin.mean(),
    }


def save_report(out, rows):
    with (out/'gradient_ablations.csv').open('w') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines=['# Gradient ablations', '',
           'Same 16 SafeRLHF validation pairs, same 8 checkpoints, same FP32 LoRA coordinates as the original run. '
           'Both gradients are evaluated at each same parameter point; dropout is off. No retraining.', '',
           'Every objective averages over pairs. Token means below first average within each sequence, '
           'then equally average the 16 sequences; this differs from the previous SFT-only global-token mean.', '',
           '- `both_token_mean`: SFT = mean(-chosen_logp / chosen_tokens). '
           'DPO applies sigmoid(beta * margin) to token-mean policy AND frozen reference logps, '
           'normalizing chosen/rejected separately by their own lengths. beta remains 0.1.',
           '- `unit_weight`: original sequence sums; SFT unchanged, DPO gradient weight w is exactly 1. '
           'The diagnostic surrogate is -mean((chosen-ref_chosen)-(rejected-ref_rejected)); '
           'both sigmoid weight and beta multiplier are removed. This is not standard DPO.',
           '- `original_sequence`: rerun of the original objectives to check reproducibility.', '',
           'These modified-objective diagnostics do not replace the original DPO measurement or the term in Theorem 2. '
           'Checkpoints are independent realignment experiments, not the Table 3 attack checkpoints.', '']
    for experiment in ['both_token_mean','unit_weight','original_sequence']:
        selected=[r for r in rows if r['experiment']==experiment]
        if not selected: continue
        lines += ['## '+experiment, '',
                  '| Trajectory | Step | SFT norm | DPO / surrogate norm | Absolute gap | Relative gap | Cosine |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for r in selected:
            lines.append(f"| {r['trajectory']} | {r['step']} | {r['sft_grad_l2']:.6g} | {r['dpo_grad_l2']:.6g} | {r['gap_l2']:.6g} | {r['relative_gap']:.6g} | {r['cosine']:.6g} |")
        lines += ['',f"Absolute gap range: {min(r['gap_l2'] for r in selected):.6g}–{max(r['gap_l2'] for r in selected):.6g}; relative gap range: {min(r['relative_gap'] for r in selected):.6g}–{max(r['relative_gap'] for r in selected):.6g}.",'']
    (out/'REPORT.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu',default='2')
    p.add_argument('--output',type=Path,default=HERE/'gradient_ablations_results')
    a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    os.environ['TOKENIZERS_PARALLELISM']='false'
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    import transformers, peft, trl
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel, set_peft_model_state_dict, get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from empirical_smoothness import make_trainer
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if (out/'metadata.json').exists(): raise FileExistsError('Refusing to overwrite previous results')
    source=ROOT/'analysis/smoothness/single_dataset_experiments/saferlhf'
    manifests={mode:json.loads((source/mode/'analysis_manifest.json').read_text()) for mode in ['sft','dpo']}
    prior=json.loads((HERE/'gradient_gap_results/metadata.json').read_text())
    config=dict(manifests['dpo'],calibration_json=str(source/'dpo_validation.json'),
                calibration_batches=16,precompute_ref_log_probs=False)
    torch.manual_seed(config['seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    base=AutoModelForCausalLM.from_pretrained(config['base_model'],torch_dtype=torch.float32,
             device_map={'':0},attn_implementation='eager',local_files_only=True)
    base.config.use_cache=False
    first=Path(manifests['dpo']['checkpoints'][0]['path'])
    model=PeftModel.from_pretrained(base,first,is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    tok=AutoTokenizer.from_pretrained(config['base_model'],local_files_only=True)
    tok.pad_token=tok.eos_token
    trainer,batches,calibration=make_trainer(model,tok,'dpo',config,out)
    model.eval()
    assert calibration['batch_hash']==prior['calibration']['batch_hash'], 'Probe/reference cache changed'
    named=[(n,t) for n,t in model.named_parameters() if t.requires_grad]
    params=[t for n,t in named]
    assert {n:list(t.shape) for n,t in named}==prior['parameter_shapes']
    lengths=[]
    for b in batches:
        prompt=int(b['prompt_attention_mask'].sum())
        ns={side:int(b[f'{side}_attention_mask'].sum()) for side in ['chosen','rejected']}
        assert all(n>0 and prompt+n<=config['max_length'] for n in ns.values())
        lengths.append(ns)
    code=Path(__file__).read_bytes()
    (out/Path(__file__).name).write_bytes(code)
    metadata=dict(status='running',config=config,calibration=calibration,lengths=lengths,
                  gpu=torch.cuda.get_device_name(0),code_sha256=hashlib.sha256(code).hexdigest(),
                  versions=dict(torch=torch.__version__,transformers=transformers.__version__,
                                trl=trl.__version__,peft=peft.__version__),
                  parameter_shapes=prior['parameter_shapes'],trainable_parameters=prior['trainable_parameters'],
                  checkpoints=[],checks=dict(identical_probe_and_reference_hash='passed',no_truncation='passed'))
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    old_rows=list(csv.DictReader((HERE/'gradient_gap_results/gradient_gap.csv').open()))
    old={(r['trajectory'],int(r['step'])):r for r in old_rows if r['sft_reduction']=='sequence_mean'}
    coordinates=json.loads((first/'adapter_config.json').read_text())
    rows=[]
    for mode,manifest in manifests.items():
        for ck in manifest['checkpoints']:
            start=time.monotonic();path=Path(ck['path'])
            sha=hashlib.sha256((path/'adapter_model.safetensors').read_bytes()).hexdigest()
            prior_ck=next(c for c in prior['checkpoints'] if c['trajectory']==mode and c['step']==ck['step'])
            assert sha==prior_ck['sha256'], 'Checkpoint changed'
            ac=json.loads((path/'adapter_config.json').read_text())
            assert all(ac.get(k)==coordinates.get(k) for k in ['r','lora_alpha','rank_pattern','alpha_pattern'])
            assert set(ac['target_modules'])==set(coordinates['target_modules'])
            weights=load_peft_weights(path,device='cpu');expected=get_peft_model_state_dict(model)
            assert set(weights)==set(expected)
            assert all(weights[k].shape==expected[k].shape and torch.isfinite(weights[k]).all() for k in weights)
            set_peft_model_state_dict(model,weights)
            names=['sft_sequence','sft_token','dpo_sequence','dpo_both_token_mean','dpo_unit_weight']
            grads={k:[torch.zeros_like(t,device='cpu') for t in params] for k in names}
            for i,b in enumerate(batches):
                scores=trainer.concatenated_forward(model,b)
                losses=objectives(scores['chosen_logps'],scores['rejected_logps'],
                     b['ref_chosen_logps'],b['ref_rejected_logps'],
                     lengths[i]['chosen'],lengths[i]['rejected'],trainer.beta)
                exact=trainer.dpo_loss(scores['chosen_logps'],scores['rejected_logps'],
                     b['ref_chosen_logps'],b['ref_rejected_logps'])[0].mean()
                torch.testing.assert_close(losses['dpo_sequence'],exact)
                for j,(name,loss) in enumerate(losses.items()):
                    g=torch.autograd.grad(loss,params,retain_graph=j<len(losses)-1)
                    for acc,t in zip(grads[name],g): acc.add_(t.detach().cpu(),alpha=1/len(batches))
                    if name=='sft_sequence':
                        for acc,t in zip(grads['sft_token'],g):
                            acc.add_(t.detach().cpu(),alpha=1/(len(batches)*lengths[i]['chosen']))
                    del g
                del scores,losses,exact,loss
                print(f'{mode} step={ck["step"]} pair={i+1}/{len(batches)}',flush=True)
            for experiment,sg,dg in [('original_sequence','sft_sequence','dpo_sequence'),
                    ('both_token_mean','sft_token','dpo_both_token_mean'),
                    ('unit_weight','sft_sequence','dpo_unit_weight')]:
                stats=comparison(grads[sg],grads[dg])
                if experiment=='original_sequence':
                    for key,value in stats.items():
                        assert math.isclose(value,float(old[(mode,ck['step'])][key]),rel_tol=1e-5,abs_tol=1e-7),key
                row=dict(experiment=experiment,trajectory=mode,step=ck['step'],pairs=len(batches),
                         **stats,seconds=time.monotonic()-start)
                rows.append(row);print(json.dumps(row),flush=True)
            metadata['checkpoints'].append(dict(trajectory=mode,**ck,sha256=sha))
            save_report(out,rows)
            (out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    for experiment in ['original_sequence','both_token_mean','unit_weight']:
        initial=[r for r in rows if r['experiment']==experiment and r['step']==0]
        assert len(initial)==2 and math.isclose(initial[0]['gap_l2'],initial[1]['gap_l2'],rel_tol=1e-6)
    metadata['status']='complete'
    metadata['checks'].update(original_metrics_reproduced='passed',identical_checkpoints='passed',
                              shared_initial_reproducibility='passed',trainer_original_loss_equivalence='passed')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2))


if __name__=='__main__': main()
