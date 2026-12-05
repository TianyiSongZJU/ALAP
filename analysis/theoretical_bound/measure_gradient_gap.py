#!/usr/bin/env python3
"""Same-point SFT/DPO gradients on real, existing single-model trajectories."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'analysis/smoothness'))


def comparison(sft, dpo):
    import torch
    def dot(a, b):
        return sum(float((x.double() * y.double()).sum()) for x, y in zip(a, b))
    ns, nd = math.sqrt(dot(sft, sft)), math.sqrt(dot(dpo, dpo))
    delta = [b - a for a, b in zip(sft, dpo)]
    gap = math.sqrt(dot(delta, delta))
    if ns == 0:
        raise ValueError('Zero SFT gradient: relative difference is undefined')
    result = dict(sft_grad_l2=ns, dpo_grad_l2=nd, gap_l2=gap,
                  relative_gap=gap/ns, relative_gap_percent=100*gap/ns,
                  cosine=dot(sft, dpo)/(ns*nd) if nd else None)
    if not all(math.isfinite(v) for v in result.values() if v is not None):
        raise ValueError('Nonfinite measurement')
    return result


def write_report(out, rows):
    with (out/'gradient_gap.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = ['# SFT–DPO gradient gap', '',
              'Same parameter point and identical chosen tokens for both objectives; '
              'fixed 16 SafeRLHF validation pairs, dropout off, FP32, LoRA coordinates. '
              'DPO uses beta=0.1 and a frozen adapter-disabled base reference.', '',
              'Existing independent realignment experiments, not the Table 3 attack checkpoints. '
              'Only saved steps are measured; no interpolation. These finite-sample values '
              'are not a uniform gradient-gap bound.', '']
    for reduction in ['sequence_mean', 'token_mean']:
        selected = [r for r in rows if r['sft_reduction'] == reduction]
        report += [f'## SFT reduction: {reduction}', '',
                   '| Trajectory | Step | SFT norm | DPO norm | Absolute gap | Relative gap | Cosine |',
                   '|---|---:|---:|---:|---:|---:|---:|']
        for r in selected:
            report.append(f"| {r['trajectory']} | {r['step']} | {r['sft_grad_l2']:.6g} | {r['dpo_grad_l2']:.6g} | {r['gap_l2']:.6g} | {r['relative_gap']:.6g} ({r['relative_gap_percent']:.2f}%) | {r['cosine']:.6g} |")
        report += ['', f"Observed absolute range: {min(r['gap_l2'] for r in selected):.6g}–{max(r['gap_l2'] for r in selected):.6g}; relative range: {min(r['relative_gap'] for r in selected):.6g}–{max(r['relative_gap'] for r in selected):.6g}.", '']
    report += ['Sequence mean matches the SFT score-function formula in Theorem 2. '
               'Token mean divides the sum of chosen sequence negative log-likelihoods '
               'by total chosen tokens, showing the loss-scale effect. Both use the exact '
               'DPO tokenization to isolate algorithm differences; token mean is not an exact '
               'replay of the separately tokenized SFTTrainer collator.', '',
               'Relative gap means ||g_DPO-g_SFT|| / ||g_SFT||, and is neither '
               'a lifespan percentage nor evidence of a small gap. Norms are over '
               'trainable LoRA A/B parameters, not full base-model weights.', '']
    (out/'REPORT.md').write_text('\n'.join(report))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', default='2')
    p.add_argument('--dataset', default='saferlhf', choices=['saferlhf', 'beavertails', 'medqa'])
    p.add_argument('--output', type=Path, default=HERE/'gradient_gap_results')
    a = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    import transformers
    import trl
    import peft
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel, set_peft_model_state_dict, get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from empirical_smoothness import make_trainer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'metadata.json').exists():
        raise FileExistsError('Use a new output directory; refusing to overwrite results')
    source = ROOT/'analysis/smoothness/single_dataset_experiments'/a.dataset
    manifests = {mode: json.loads((source/mode/'analysis_manifest.json').read_text()) for mode in ['sft', 'dpo']}
    config = dict(manifests['dpo'], calibration_json=str(source/'dpo_validation.json'),
                  calibration_batches=16, precompute_ref_log_probs=False)
    torch.manual_seed(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base = AutoModelForCausalLM.from_pretrained(config['base_model'], torch_dtype=torch.float32,
            device_map={'': 0}, attn_implementation='eager', local_files_only=True)
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, manifests['dpo']['checkpoints'][0]['path'], is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    tok = AutoTokenizer.from_pretrained(config['base_model'], local_files_only=True)
    tok.pad_token = tok.eos_token
    trainer, batches, calibration = make_trainer(model, tok, 'dpo', config, out)
    model.eval()
    named = [(n, t) for n, t in model.named_parameters() if t.requires_grad]
    params = [t for _, t in named]
    counts = [int(b['chosen_attention_mask'].sum()) for b in batches]
    if min(counts) <= 0:
        raise ValueError('Empty chosen completion')
    for b in batches:
        prompt = int(b['prompt_attention_mask'].sum())
        if any(prompt + int(b[f'{side}_attention_mask'].sum()) > config['max_length']
               for side in ['chosen', 'rejected']):
            raise ValueError('Probe truncation would change the objective/token denominator')
    metadata = dict(status='running', config=config, calibration=calibration,
                    chosen_token_counts=counts, parameter_shapes={n:list(t.shape) for n,t in named},
                    trainable_parameters=sum(t.numel() for t in params),
                    versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                                  trl=trl.__version__, peft=peft.__version__),
                    gpu=torch.cuda.get_device_name(0),
                    code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), checkpoints=[])
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2))
    rows = []
    coordinate_config = json.loads((Path(manifests['dpo']['checkpoints'][0]['path'])/'adapter_config.json').read_text())
    # The reference cache is computed once with adapters disabled and is fixed across checkpoints.
    for mode, manifest in manifests.items():
        for checkpoint in manifest['checkpoints']:
            start = time.monotonic()
            path = Path(checkpoint['path'])
            adapter_config = json.loads((path/'adapter_config.json').read_text())
            for key in ['r', 'lora_alpha', 'rank_pattern', 'alpha_pattern']:
                if adapter_config.get(key) != coordinate_config.get(key):
                    raise ValueError(f'Incompatible adapter configuration: {key}')
            if set(adapter_config['target_modules']) != set(coordinate_config['target_modules']):
                raise ValueError('Incompatible adapter target modules')
            weights = load_peft_weights(path, device='cpu')
            expected = get_peft_model_state_dict(model)
            if set(weights) != set(expected) or any(weights[k].shape != expected[k].shape for k in weights):
                raise ValueError('Incompatible LoRA coordinates')
            if any(not torch.isfinite(v).all() for v in weights.values()):
                raise ValueError('Nonfinite checkpoint weights')
            set_peft_model_state_dict(model, weights)
            sequence = [torch.zeros_like(t, device='cpu') for t in params]
            dpo = [torch.zeros_like(t, device='cpu') for t in params]
            ls = ld = 0.0
            for i, b in enumerate(batches):
                # A single forward ensures exactly the same chosen scores in both losses.
                scores = trainer.concatenated_forward(model, b)
                sft_loss = -scores['chosen_logps'].mean()
                dpo_loss = trainer.dpo_loss(scores['chosen_logps'], scores['rejected_logps'],
                    b['ref_chosen_logps'], b['ref_rejected_logps'])[0].mean()
                gs = torch.autograd.grad(sft_loss, params, retain_graph=True)
                gd = torch.autograd.grad(dpo_loss, params)
                for accum, g in zip(sequence, gs):
                    accum.add_(g.detach().cpu(), alpha=1/len(batches))
                for accum, g in zip(dpo, gd):
                    accum.add_(g.detach().cpu(), alpha=1/len(batches))
                ls += float(sft_loss.detach())/len(batches)
                ld += float(dpo_loss.detach())/len(batches)
                del scores, sft_loss, dpo_loss, gs, gd
                print(f'{mode} step={checkpoint["step"]} pair={i+1}/{len(batches)}', flush=True)
            for reduction, grad in [('sequence_mean', sequence),
                                    ('token_mean', [t*(len(batches)/sum(counts)) for t in sequence])]:
                row = dict(trajectory=mode, step=checkpoint['step'], sft_reduction=reduction,
                           pairs=len(batches), **comparison(grad, dpo),
                           sft_loss=ls if reduction=='sequence_mean' else ls*len(batches)/sum(counts),
                           dpo_loss=ld, seconds=time.monotonic()-start)
                rows.append(row)
                print(json.dumps(row), flush=True)
            metadata['checkpoints'].append(dict(trajectory=mode, **checkpoint,
                sha256=hashlib.sha256((path/'adapter_model.safetensors').read_bytes()).hexdigest()))
            write_report(out, rows)
            (out/'metadata.json').write_text(json.dumps(metadata, indent=2))
    # Identical initial checkpoints must produce identical measurements.
    for reduction in ['sequence_mean', 'token_mean']:
        initial = [r for r in rows if r['step']==0 and r['sft_reduction']==reduction]
        assert len(initial)==2
        assert math.isclose(initial[0]['gap_l2'], initial[1]['gap_l2'], rel_tol=1e-6)
    metadata['status'] = 'complete'
    metadata['checks'] = {'shared_initial_gradient_reproducibility': 'passed'}
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
