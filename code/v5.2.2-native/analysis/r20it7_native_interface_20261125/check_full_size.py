"""Four discarded full-size updates plus process-gradient calibration.

Run only on the authorized RTX6000 allocation. This does not release or start
the formal 400-update run, save model weights, or generate benchmark scores.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
from train import validate, build_model, load_null_text
from session import TrainingSession
from process import video_objective
from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from experiments.physical_content_r20i7.runtime import gpu_guard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'candidate.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate(cfg)
    boundary = cfg['train']['interface_updates']
    settings = (1,2,boundary+1,boundary+2)
    if args.describe:
        print(json.dumps(dict(phase_settings=settings, actual_discarded_updates=4,
            effective_batch=4, resource='blk-96g RTX6000 96GiB',
            sigma_gradient_checks=[.1,.5], weights_saved=False, formal_training_started=False)))
        return
    if args.output.exists():
        raise FileExistsError('Use a new result file; do not replace prior evidence')
    gpu = gpu_guard()
    torch.set_num_threads(4)
    torch.manual_seed(cfg['train']['seed'])
    torch.cuda.manual_seed_all(cfg['train']['seed'])
    data, evidence = TrainingData(cfg), CachedReasoning(cfg)
    null = load_null_text(cfg)
    model = build_model(cfg).train()
    session = TrainingSession(model, cfg, data, evidence, null)
    first = data.get(0)
    own = evidence.input(first)
    noise = torch.randn_like(first['latent'])
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        content = model.prepare_content(own, first['text'], video_times=first['times'])
        task = flow_task(first['latent'], noise, .5)
        normal = model(task.noisy, task.frame_sigma, content)
        native = model(task.noisy, task.frame_sigma, content, mode='off')
        initial_error = float((normal-native).abs().max())
        torch.testing.assert_close(normal, native, rtol=0, atol=0)
    del content, task, normal, native
    records = []
    for setting in settings:
        session.completed, session.cursor = setting-1, (setting-1)*4
        start = time.monotonic()
        row = session.step()
        row['seconds'] = time.monotonic()-start
        depths = []
        for depth, physical in zip(model.sites, model.physical_blocks):
            values = {}
            for name, parameter in [('value', physical.source_update.weight),
                                    ('query', physical.q.weight), ('key', physical.k.weight)]:
                gradient = parameter.grad
                if gradient is None or not bool(torch.isfinite(gradient).all()):
                    raise ValueError(f'Missing/nonfinite actual gradient at layer {depth}: {name}')
                values[name] = float(gradient.float().norm())
                if (name=='value' or setting>1) and values[name]<=0:
                    raise ValueError(f'Inactive actual physical path at layer {depth}: {name}')
            depths.append(dict(layer=depth, **values))
        row['per_depth_gradients'] = depths
        if (row['gradients']['wan_video_lora']>0)!=(setting>boundary):
            raise ValueError('Actual LoRA gradient does not match the declared stage')
        records.append(row)
        print(f'Full-size discarded check {setting}: loss={row["total"]:.4f}, {row["seconds"]:.1f}s', flush=True)
    model.zero_grad(set_to_none=True)
    names = ['physical_blocks.0.source_update.weight', 'physical_blocks.4.source_update.weight',
             'physical_blocks.0.q.weight', 'wan.blocks.14.ffn.0.lora_b']
    parameters = dict(model.named_parameters())
    selected = [parameters[n] for n in names]
    calibrated = []
    for sigma in (.1,.5):
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            task = flow_task(first['latent'], noise, sigma)
            content = model.prepare_content(own, first['text'], video_times=first['times'])
            prediction = model(task.noisy, task.frame_sigma, content)
            _, parts = video_objective(prediction, task, first['latent'], first['valid'],
                update=boundary+2, process_weight=cfg['loss']['process']['weight'],
                process_warmup=cfg['loss']['process']['warmup'])
        generation = torch.autograd.grad(parts['generation'], selected, retain_graph=True)
        process = torch.autograd.grad(parts['weighted_process'], selected)
        values = {}
        for name, g, p in zip(names, generation, process):
            if not bool(torch.isfinite(g).all() and torch.isfinite(p).all()):
                raise FloatingPointError('Invalid generation/process gradient')
            ng, np = g.float().norm(), p.float().norm()
            values[name] = dict(generation=float(ng), process=float(np),
                ratio=float(np/ng) if ng>0 else None,
                cosine=float((g.float()*p.float()).sum()/(ng*np)) if ng>0 and np>0 else None)
        calibrated.append(dict(sigma=sigma, parameters=values))
        del task, content, prediction, parts, generation, process
    report = dict(status='full_size_execution_checked', gpu=gpu,
        config=cfg, source_root=str(ROOT.resolve()),
        initial_native_error=initial_error, phase_settings=settings, actual_discarded_updates=4,
        updates=records, process_gradients=calibrated,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,
        weights_saved=False, formal_training_started=False, candidate_released=False,
        actual_video_quality_verified=False, benchmark_targets_verified=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')


if __name__=='__main__':
    main()
