"""Disposable RTX6000 integration; never saves weights or starts formal training."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap
from runtime import attention_backend_guard, gpu_guard, source_contract
from physical_content.data import TrainingData
from physical_content.model import PhysicalModel
from physical_content.teacher import CachedReasoning
from physical_content.conditioning import training_inputs
from physical_content.objectives import backward_micro, objective_terms
from audit_contract import verify_depth_initialization, required_gradient_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    attention_backend_guard(cfg)
    gpu = gpu_guard()
    print(json.dumps(dict(stage='load_official_model',gpu=gpu,formal_training=False)),flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(6406)
    model = PhysicalModel(cfg).train()
    verify_depth_initialization(model)
    print(json.dumps(dict(stage='official_model_ready',source_layers=list(model.injection_layers))),flush=True)
    model.set_phase(1)
    data = TrainingData(cfg)
    sample = data.get(0)
    evidence, text = training_inputs(CachedReasoning(cfg), sample, 'joint')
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
    for step in range(4):
        update = (1, 2, cfg['train']['interface_updates']+1,
                  cfg['train']['interface_updates']+2)[step]
        phase = model.set_phase(update)
        if step == 0:
            draws = torch.rand(2, generator=torch.Generator().manual_seed(
                cfg['train']['seed'] * 1000003))
            check_sigma = (cfg['train']['sigma_min'] +
                           (cfg['train']['sigma_max']-cfg['train']['sigma_min'])*draws[1]).cuda()
            check_noise = torch.randn(sample['latent'].shape, device='cuda',
                generator=torch.Generator(device='cuda').manual_seed(cfg['train']['seed']*2000003))
        else:
            check_sigma, check_noise = sigma, noise
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            losses = backward_micro(model, evidence, sample, sample['text'],
                                    check_sigma, check_noise, update, 1)
        norms = {g['name']:float(torch.nn.utils.clip_grad_norm_(g['params'], 1., error_if_nonfinite=True))
                 for g in optimizer.param_groups}
        records.append(dict(step=step+1, update=update, phase=phase,
                            sigma=float(check_sigma), losses=losses, gradients=norms))
        optimizer.step()
        print(json.dumps(dict(stage='discarded_update',step=step+1,
            peak_gib=torch.cuda.max_memory_allocated()/2**30)),flush=True)
    named = dict(model.named_parameters())
    gradients = {n:float(named[n].grad.norm()) if named[n].grad is not None else 0.
                 for n in required_gradient_names(model)}
    if min(gradients.values()) <= 0:
        raise ValueError('An intended full-size path has no gradient')
    optimizer.zero_grad(set_to_none=True)
    probes = ['enhancement.word_update.weight', 'physical_blocks.2.reader.q.weight',
              'physical_blocks.2.execution.key_condition.weight',
              'physical_blocks.2.execution.time_condition.weight', 'physical_blocks.2.execution.output.weight']
    measured = {}
    for sigma_value in (.1,.5):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            _, terms = objective_terms(model, evidence, sample, sample['text'],
                torch.tensor(sigma_value,device='cuda'), noise, update)
        at_sigma={}
        for key in ('generation', 'weighted_process'):
            grads = torch.autograd.grad(terms[key], [named[n] for n in probes], allow_unused=True,
                                        retain_graph=key == 'generation')
            at_sigma[key] = {n:float(g.norm()) if g is not None else 0. for n, g in zip(probes, grads)}
            if not all(math.isfinite(value) and value > 0 for value in at_sigma[key].values()):
                raise ValueError(f'{key} does not reach each required execution path at sigma={sigma_value}')
        measured[str(sigma_value)]=at_sigma
        del terms,grads
        print(json.dumps(dict(stage='objective_gradients',sigma=sigma_value,gradients=at_sigma)),flush=True)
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
