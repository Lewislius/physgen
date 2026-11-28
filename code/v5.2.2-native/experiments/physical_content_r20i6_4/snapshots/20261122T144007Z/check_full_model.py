"""Disposable RTX6000 integration. Held configurations cannot start this check."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap
from runtime import gpu_guard, source_contract
from physical_content.data import TrainingData
from physical_content.model import PhysicalModel
from physical_content.teacher import Teacher
from physical_content.conditioning import training_inputs
from physical_content.objectives import backward_micro, objective_terms
from audit_contract import verify_depth_initialization, required_gradient_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg.get('submission_hold', True) or cfg['status'] != 'ready_for_training':
        raise RuntimeError('IT6.4 submission/full-size allocation is held')
    gpu = gpu_guard()
    torch.set_num_threads(4)
    torch.manual_seed(6406)
    model = PhysicalModel(cfg).train()
    verify_depth_initialization(model)
    model.set_phase(cfg['train']['interface_updates']+1)
    data = TrainingData(cfg)
    sample = data.get(0)
    evidence, text = training_inputs(Teacher(cfg), sample, 'joint')
    sigma = torch.tensor(.5, device='cuda')
    noise = torch.randn_like(sample['latent'])
    begin = time.monotonic()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        content = model.prepare_content(evidence, sample['text'], video_times=sample['times'])
        initial, _ = model(.5*(sample['latent']+noise), sigma, content)
        native, _ = model(.5*(sample['latent']+noise), sigma, content, mode='off')
        torch.testing.assert_close(initial, native, rtol=0, atol=0)
    del content, initial, native
    optimizer = torch.optim.AdamW(model.optim_groups(), betas=(.9, .999), eps=1e-8, foreach=False)
    records = []
    update = cfg['train']['interface_updates']+1
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            losses = backward_micro(model, evidence, sample, sample['text'], sigma, noise, update, 1)
        norms = {g['name']:float(torch.nn.utils.clip_grad_norm_(g['params'], 1., error_if_nonfinite=True))
                 for g in optimizer.param_groups}
        records.append(dict(step=step+1, losses=losses, gradients=norms))
        optimizer.step()
    named = dict(model.named_parameters())
    gradients = {n:float(named[n].grad.norm()) if named[n].grad is not None else 0.
                 for n in required_gradient_names(model)}
    if min(gradients.values()) <= 0:
        raise ValueError('An intended full-size path has no gradient')
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        _, terms = objective_terms(model, evidence, sample, sample['text'], sigma, noise, update)
    probes = ['enhancement.word_update.weight', 'physical_blocks.2.reader.v.weight',
              'physical_blocks.2.reasoning_output.weight', 'physical_blocks.2.output.weight']
    measured = {}
    for key in ('generation', 'weighted_process'):
        grads = torch.autograd.grad(terms[key], [named[n] for n in probes], allow_unused=True,
                                    retain_graph=key == 'generation')
        measured[key] = {n:float(g.norm()) if g is not None else 0. for n, g in zip(probes, grads)}
        if not all(math.isfinite(value) and value > 0 for value in measured[key].values()):
            raise ValueError(f'{key} does not reach each required execution path')
    report = dict(status='passed', scope='disposable full-size integration, not quality evidence',
        gpu=gpu, seconds=time.monotonic()-begin, peak_gib=torch.cuda.max_memory_allocated()/2**30,
        source_contract=source_contract(cfg), source_layers=list(model.injection_layers),
        execution_layers=list(model.execution_layers), initial_native_error=0., gradients=gradients,
        parameter_count=sum(named[n].numel() for n in model.learned_names), iterations=records,
        objective_gradient_norms=measured, weights_saved=False, quality_improvement_proven=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k, v in report.items() if k not in ('gradients', 'iterations', 'source_contract')}))


if __name__ == '__main__':
    main()
