"""Real local Qwen/Wan integration: two discarded batch4 updates, no weights saved.

Checks the full source/execution/CFG path and actual process parameter-gradient
scale before any release. Does not run benchmark scoring or claim video gains.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from analysis.r20it7_parallel_ffn_20261125.factory import build_model, validate_config, PrefixTokenizer
from analysis.r20it7_parallel_ffn_20261125.objectives import video_objective
from analysis.r20it7_parallel_ffn_20261125.session import TrainingSession
from analysis.r20it7_parallel_ffn_20261125.sampling import sample, swap_reasoning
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
    validate_config(cfg)
    if args.describe:
        print(json.dumps(dict(schema=cfg['version'], discarded_updates=2, batch=4,
            original_samples=1600, full_local_Qwen_and_Wan=True, formal_training=False,
            saves_weights=False, output=str(args.output))))
        return
    if args.output.exists():
        raise FileExistsError('Do not overwrite an earlier integration result')
    gpu = gpu_guard()  # Reject wrong product/size before either foundation loads.
    torch.set_num_threads(4)
    torch.manual_seed(cfg['train']['seed'])
    torch.cuda.manual_seed_all(cfg['train']['seed'])
    began = time.monotonic()
    print('Loading official Wan2.2 and frozen local Qwen text network', flush=True)
    model = build_model(cfg).train()
    print(f'Foundations loaded in {time.monotonic()-began:.1f}s', flush=True)
    data, evidence = TrainingData(cfg), CachedReasoning(cfg)
    prefixes = PrefixTokenizer(cfg['paths']['qwen_checkpoint'])
    stored = torch.load(cfg['paths']['unconditional_text_cache'], map_location='cpu',
                        weights_only=True, mmap=True)
    null_text = stored['null_text'].float().to('cuda')
    del stored
    session = TrainingSession(model, cfg, data, evidence, prefixes, null_text)
    initial = data.get(0)
    initial_evidence = evidence.input(initial)
    prefix = prefixes(initial_evidence)
    noise = torch.randn_like(initial['latent'])
    task = flow_task(initial['latent'], noise, .5)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        content = model.prepare_content(initial_evidence, initial['text'],
            video_times=initial['times'], prefix_ids=prefix)
        physical = model(task.noisy, .5, content)
        length = content['video_times'].shape[1]*(task.noisy.shape[-2]//2)*(task.noisy.shape[-1]//2)
        native = model.wan([task.noisy[0]], torch.full((1,length),500.,device='cuda'),
                           [initial['text'][0]], length)[0][None]
        native_error = float((physical-native).abs().max())
        torch.testing.assert_close(physical, native, atol=0, rtol=0)
    del content, physical, native, task
    rows = []
    before_queries = None
    for step in (1,2):
        if step == 2:
            before_queries = [q.detach().clone() for q in model.metaquery.queries]
        started = time.monotonic()
        row = session.step()
        torch.cuda.synchronize()
        row['seconds'] = time.monotonic()-started
        if not row['gradients']['source_read'] > 0 or not row['gradients']['native_video_lora'] > 0:
            raise ValueError('First-step content/native adaptation is not learning')
        if step == 2 and not all(v > 0 for v in row['gradients'].values()):
            raise ValueError('A second-step extraction/execution role has no gradient')
        rows.append(row)
        print(f'Full-size query/physical FFN check {step}/2: {row["seconds"]:.1f}s/update', flush=True)
    changes = [float((q.detach().to(torch.bfloat16) != old.to(torch.bfloat16)).float().mean())
               for q, old in zip(model.metaquery.queries, before_queries)]
    if not all(v > 0 for v in changes):
        raise ValueError('An FP32 query update disappears entirely at the actual BF16 MLLM input')
    del before_queries
    named = dict(model.named_parameters())
    selected_names = ('metaquery.queries.0', 'physical_sites.0.reader.content.weight',
                      'physical_sites.0.ffn.up.weight', 'wan.blocks.0.self_attn.v.lora_b')
    selected = [named[n] for n in selected_names]
    calibration = []
    model.zero_grad(set_to_none=True)
    for sigma in (.1,.5):
        task = flow_task(initial['latent'], noise, sigma)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            content = model.prepare_content(initial_evidence, initial['text'],
                video_times=initial['times'], prefix_ids=prefix)
            prediction = model(task.noisy, sigma, content)
            _, terms = video_objective(prediction, task, initial['latent'], initial['valid'],
                update=32, process_weight=cfg['loss']['process']['weight'])
        generation = torch.autograd.grad(terms['generation'], selected, retain_graph=True)
        process = torch.autograd.grad(terms['weighted_process'], selected)
        by_parameter = {}
        for name, g, p in zip(selected_names, generation, process):
            ng, np = g.norm(), p.norm()
            if not bool(torch.isfinite(g).all() and torch.isfinite(p).all()) or not bool(ng > 0 and np > 0):
                raise ValueError('Missing/nonfinite actual task gradient at '+name)
            by_parameter[name] = dict(generation_norm=float(ng), process_norm=float(np),
                ratio=float(np/ng), cosine=float((g*p).sum()/(ng*np)))
        calibration.append(dict(sigma=sigma, gradients=by_parameter,
            generation=float(terms['generation'].detach()),
            weighted_process=float(terms['weighted_process'].detach())))
        del content, prediction, terms, task, generation, process
    # Explicit null backward uses the same cached empty-string encoding as CFG.
    model.zero_grad(set_to_none=True)
    task = flow_task(initial['latent'], noise, .5)
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        null = model.prepare_content(evidence.input(initial,drop=True), null_text,
                                      video_times=initial['times'])
        null_prediction = model(task.noisy, .5, null)
        null_loss, _ = video_objective(null_prediction, task, initial['latent'], initial['valid'],
                                       update=32, physical_present=False)
    null_loss.backward()
    if not bool(named['wan.blocks.0.self_attn.v.lora_b'].grad.norm() > 0):
        raise ValueError('Native null condition has no actual update path')
    if any(p.grad is not None for site in model.physical_sites for p in site.parameters()):
        raise ValueError('Null condition unexpectedly executes physical modules')
    model.zero_grad(set_to_none=True)
    del null, null_prediction, null_loss
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        normal_content = model.prepare_content(initial_evidence, initial['text'],
            video_times=initial['times'], prefix_ids=prefix)
        normal = model(task.noisy, .5, normal_content)
        responses = {}
        for mode in ('off','metaquery_off','source_mean_values'):
            alternative = model.prepare_content(initial_evidence, initial['text'],
                video_times=initial['times'], prefix_ids=prefix, mode=mode)
            predicted = model(task.noisy, .5, alternative)
            responses[mode] = float((predicted-normal).square().mean().sqrt())
            if not responses[mode] > 0:
                raise ValueError('A learned physical control is numerically inactive: '+mode)
            del alternative, predicted
        donor = data.get(1)
        swapped = swap_reasoning(initial_evidence, evidence.input(donor))
        alternative = model.prepare_content(swapped, initial['text'], video_times=initial['times'],
                                             prefix_ids=prefixes(swapped))
        predicted = model(task.noisy, .5, alternative)
        responses['reasoning_swapped'] = float((predicted-normal).square().mean().sqrt())
        del normal, normal_content, alternative, predicted, donor, swapped
        sampled = sample(model, noise, initial_evidence, evidence.input(initial,drop=True),
            initial['text'], null_text, dict(steps=2,shift=5.,cfg=5.),
            video_times=initial['times'], prefixes=prefixes)
        if sampled.shape != initial['latent'].shape or not bool(torch.isfinite(sampled).all()):
            raise ValueError('Actual CUDA two-pass sampling failed')
    report = dict(status='full_size_query_physical_FFN_check_passed', gpu=gpu, schema=model.schema,
        trainable_parameters=sum(named[n].numel() for n in model.learned_names),
        actual_Qwen_language_parameters=sum(p.numel() for p in model.metaquery.backbone.parameters()),
        initial_native_max_error=native_error, updates=rows,
        changed_BF16_query_input_fractions=changes, process_calibration=calibration,
        control_prediction_RMS_changes=responses, actual_two_step_CFG_executed=True,
        peak_gib=torch.cuda.max_memory_allocated()/2**30, seconds=time.monotonic()-began,
        weights_saved=False, formal_training_released=False,
        reasoning_benefit_or_PC_SA_quality_improvement_verified=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','peak_gib','seconds','formal_training_released')},ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
