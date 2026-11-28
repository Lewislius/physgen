"""Reproduce the step100 quality failure without changing training or sampling.

The saved-model off videos use the frozen production entry. First-noise-state
probes distinguish native LoRA adaptation from physical changes. They are not
quality scores or new inference policies.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import sys

import torch


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


@contextmanager
def official_native_lora(model):
    """Temporarily restore official native projections, then restore every B."""
    parameters = {n: p for n, p in model.named_parameters()
                  if n.startswith('wan.') and n.endswith('.lora_b')}
    if not parameters:
        raise ValueError('The native visual LoRA must be present')
    saved = {n: p.detach().cpu().clone() for n, p in parameters.items()}
    try:
        with torch.no_grad():
            for p in parameters.values():
                p.zero_()
        yield
    finally:
        with torch.no_grad():
            for name, p in parameters.items():
                p.copy_(saved[name])


def magnitude(value):
    value = value.detach().float()
    return dict(rms=float(value.square().mean().sqrt()),
                maximum=float(value.abs().max()), finite=bool(torch.isfinite(value).all()))


@torch.no_grad()
def initial_state_probes(model, tokenizer, noise, evidence, text, times, request):
    from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition
    evidence = source_condition(evidence)
    normal = model.prepare_content(evidence, text, video_times=times,
        target_request=request, source_tokens=tokenizer(evidence), mode='normal')
    off = model.prepare_content(evidence, text, video_times=times,
        target_request=request, source_tokens=None, mode='off')
    sigma = noise.new_tensor(1., dtype=torch.float32)
    baseline = model(noise, sigma, off)
    result = dict(scope='Exact first denoising state, sigma1, persisted case noise. Not a video-quality test.',
        noise=magnitude(noise), saved_native_lora_off=magnitude(baseline), modes={})
    with official_native_lora(model):
        official = model(noise, sigma, off)
        result['official_native_probe'] = dict(prediction=magnitude(official),
            saved_lora_prediction_difference=magnitude(baseline-official))
    del official
    rows, handles = [], []

    def observe(depth):
        def hook(module, args, kwargs, change):
            state = args[0]
            mean = change.detach().float().mean(dim=1, keepdim=True)
            energy = change.detach().float().square().mean()
            rows.append(dict(depth=depth, input=magnitude(state), physical_change=magnitude(change),
                full_video_common_energy_fraction=(float(mean.square().mean()/energy)
                                                  if float(energy) else 0.)))
        return hook

    try:
        for depth, site in zip(model.sites, model.physical_sites):
            handles.append(site.register_forward_hook(observe(depth), with_kwargs=True))
        for mode in ('normal', 'physical_ffn_off', 'physical_video_context_off', 'source_mean_values'):
            rows.clear()
            prediction = model(noise, sigma, dict(normal, mode=mode))
            result['modes'][mode] = dict(prediction=magnitude(prediction),
                difference_from_saved_native_lora_off=magnitude(prediction-baseline),
                sites=list(rows))
            del prediction
    finally:
        for handle in handles:
            handle.remove()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    record = json.loads(Path(plan['training_registry']).read_text())
    if (record['source'] != plan['source'] or record['run_dir'] != plan['run_dir']
            or not record.get('user_authorized') or record.get('stopped_by_user')):
        raise ValueError('Use the same authorized frozen training source')
    checkpoint = Path(plan['checkpoint'])
    if (checkpoint != Path(record['run_dir'])/'step0100.pt'
            or not checkpoint.is_file() or plan['cases'] != ['VP004', 'VP008']):
        raise ValueError('Diagnose the saved100 and the same two visual cases')
    if torch.cuda.device_count() != 1:
        raise ValueError('Allocate only one actual48GB evaluation GPU')
    gpu = torch.cuda.get_device_properties(0)
    if 'H100' in gpu.name.upper() or gpu.total_memory/2**30 < 44:
        raise ValueError('Reject an unsuitable GPU before model loading')
    output = Path(plan['output'])
    write(output/'diagnostic_status.json', dict(status='loading_frozen_model',
        checkpoint=str(checkpoint), actual_gpu=gpu.name, actual_gpu_uuid=str(gpu.uuid),
        utc=datetime.now(timezone.utc).isoformat(), training_modified=False))
    source = Path(plan['source']).resolve()
    sys.path.insert(0, str(source))
    inference = importlib.import_module('experiments.physical_content_r20i11.infer')
    if Path(inference.__file__).resolve() != source/'experiments/physical_content_r20i11/infer.py':
        raise ValueError('The inference entry did not resolve to the frozen source')
    original_sample = inference.sample
    probed = False

    def sample(model, noise, evidence, null_evidence, text, null_text, policy, **kwargs):
        nonlocal probed
        if not probed:
            print('Frozen checkpoint and decoder loaded; probing actual first noise state', flush=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                result = initial_state_probes(model, kwargs['tokenizer'], noise, evidence,
                    text, kwargs['video_times'], kwargs['target_request'])
            result.update(checkpoint=str(checkpoint), case=plan['cases'][0],
                training_modified=False, probe_weights_restored=True,
                official_scores_computed=False, utc=datetime.now(timezone.utc).isoformat())
            write(output/'initial_state_probes.json', result)
            probed = True
        kwargs['progress'] = lambda step: print(f'Frozen off sampler denoising step {step}', flush=True)
        return original_sample(model, noise, evidence, null_evidence, text, null_text, policy, **kwargs)

    inference.sample = sample
    previous = sys.argv
    try:
        sys.argv = ['infer.py', '--checkpoint', str(checkpoint), '--output', str(output),
                    '--suite', 'videophy40', '--mode', 'off', '--cases', *plan['cases']]
        print('Loading the exact frozen production entry for the off comparison', flush=True)
        inference.main()
    finally:
        inference.sample = original_sample
        sys.argv = previous
    write(output/'diagnostic_status.json', dict(status='generated_pending_visual_review',
        checkpoint=str(checkpoint), actual_gpu=gpu.name, cases=plan['cases'],
        utc=datetime.now(timezone.utc).isoformat(), training_modified=False,
        sampling_arithmetic_modified=False, official_scores_computed=False))


if __name__ == '__main__':
    main()
