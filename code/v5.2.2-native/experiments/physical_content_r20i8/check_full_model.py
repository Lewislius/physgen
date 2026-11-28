"""Unsubmitted full-foundation integration check, with three discarded updates.

No benchmark generation or scoring. This entry is prepared before the final
architecture/configuration is selected; it does not authorize or submit a job.
The selected architecture includes native caption Q/K-only adapters.
The optimizer labels 1/2/201 exercise the existing phase interface, not 201
actual updates. No check weight is retained for formal initialization.
"""
import argparse
import gc
import json
from pathlib import Path
import random
import sys
import tempfile
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.physical_content_r20i8.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i8.physical_content.conditions import source_condition, swap_reasoning
from experiments.physical_content_r20i8.runtime import TrainingSession
from experiments.physical_content_r20i8.sampling import sample
from experiments.physical_content_r20i8.physical_content.objectives import video_objective
from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from experiments.physical_content_r20i7.runtime import gpu_guard


def source_features(model, tokens):
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        return [h.detach().cpu().clone() for h in model.extractor(tokens)]


def check_initial_copies(model):
    """Compare actual same-depth initializers, not only tensor dimensions."""
    for depth, site in zip(model.sites, model.physical_sites):
        native = model.wan.blocks[depth]
        for current, original in ((site.ffn.up.weight, native.ffn[0].base.weight),
                                  (site.ffn.down.weight, native.ffn[2].base.weight)):
            torch.testing.assert_close(current, original.float(), atol=0, rtol=0)
            if current.data_ptr() == original.data_ptr():
                raise ValueError('A physical FFN shares mutable native weight storage')
        for name in ('q', 'k', 'v', 'o'):
            current, original = getattr(site.reader, name), getattr(native.cross_attn, name)
            original = getattr(original, 'base', original)
            torch.testing.assert_close(current.weight, original.weight.float(), atol=0, rtol=0)


def checkpoint_roundtrip(session, directory):
    """Exercise the real disk format without retaining a formal initializer."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='discarded_resume_probe_', dir=directory) as temporary:
        path = Path(temporary)/'probe.pt'
        torch.save(session.record(), path)
        # This disposable probe lives on NAS. Do not mmap a file which is
        # unlinked on leaving this scope: open mappings can leave .nfs files
        # and make TemporaryDirectory cleanup fail despite a correct resume.
        saved = torch.load(path, map_location='cpu', weights_only=True)
        name = session.model.learned_names[0]
        with torch.no_grad():
            session.named[name].flatten()[0].add_(.125)
        session.optimizer.zero_grad(set_to_none=True)
        session.optimizer.state.clear()
        session.completed, session.cursor = 0, 0
        torch.rand(3, device='cuda'); random.random()
        session.restore(saved)
        for name, value in saved['model']['parameters'].items():
            torch.testing.assert_close(session.named[name].detach().cpu(), value, atol=0, rtol=0)
        if (session.completed, session.cursor) != (saved['update'], saved['cursor']):
            raise ValueError('The real resume did not restore its training cursor')
        if not torch.equal(torch.get_rng_state(), saved['torch_rng']):
            raise ValueError('CPU random state was not restored')
        if random.getstate() != saved['python_rng']:
            raise ValueError('Python random state was not restored')
        if any(not torch.equal(a, b) for a, b in zip(
                torch.cuda.get_rng_state_all(), saved['cuda_rng'])):
            raise ValueError('CUDA random states were not restored')
        count = 0
        for state in session.optimizer.state.values():
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                if key not in state or not bool(torch.isfinite(state[key]).all()):
                    raise ValueError('An optimizer state did not restore finite values')
            count += 1
        if count != len(saved['optimizer']['state']):
            raise ValueError('An optimizer parameter state was lost on resume')
        del saved
    return dict(disk_model_optimizer_rng_restored=True, optimizer_states=count,
                full_size_next_update_replayed=False, temporary_probe_removed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    if (cfg['model']['wan_width'], cfg['model']['qwen_width'],
            cfg['model']['source_tail_layers'], cfg['model']['source_lora_rank']) != (3072,4096,8,32):
        raise ValueError('This full-size entry requires the declared official model dimensions')
    if args.describe:
        print(json.dumps(dict(schema=cfg['version'], actual_discarded_updates=3,
            update_labels=[1,2,201], original_samples=1600, batch=4,
            formal_training_submitted=False, benchmark_generation=False,
            retained_check_weights=False, full_foundations_loaded=False)))
        return
    if args.output.exists():
        raise FileExistsError('Preserve earlier integration evidence')
    gpu = gpu_guard()  # Reject wrong GPU before loading either foundation.
    print(f'Full-source check GPU: {gpu}', flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(cfg['train']['seed']); random.seed(cfg['train']['seed'])
    torch.cuda.manual_seed_all(cfg['train']['seed'])
    began = time.monotonic()
    print('Loading official Wan2.2 and the local pretrained physical extraction module', flush=True)
    model, tokenizer = build_runtime(cfg)
    model.train()
    if (len(model.extractor.foundation.layers), model.extractor.prefix_layers) != (36,28):
        raise ValueError('The real Qwen prefix/tail boundary differs from this recipe')
    check_initial_copies(model)
    data, evidence = TrainingData(cfg), CachedReasoning(cfg)
    stored = torch.load(cfg['paths']['unconditional_text_cache'], map_location='cpu', weights_only=True)
    null_text = stored['null_text'].float().to('cuda')
    del stored
    session = TrainingSession(model, cfg['train'], cfg['loss'], data, evidence, tokenizer, null_text)
    initial = data.get(0)
    if tuple(initial['latent'].shape) != (1,48,21,30,52):
        raise ValueError('The full-size input is not the actual 81-frame Wan2.2 cache')
    condition = source_condition(evidence.input(initial))
    null_condition = source_condition(evidence.input(initial, drop=True))
    tokens = tokenizer(condition)
    noise = torch.randn_like(initial['latent'])
    task = flow_task(initial['latent'], noise, .5)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        content = model.prepare_content(condition, initial['text'],
            video_times=initial['times'], source_tokens=tokens)
        physical = model(task.noisy, .5, content)
        length = 21*15*26
        native = model.wan([task.noisy[0]], torch.full((1,length),500.,device='cuda'),
                           [initial['text'][0]], length)[0][None]
        native_error = float((physical-native).abs().max())
        torch.testing.assert_close(physical, native, atol=0, rtol=0)
    del physical, native, content, task
    rows, feature_changes = [], None
    named = session.named
    for label in (1,2,201):
        if label == 201:
            session.completed, session.cursor = 200,800
        before = source_features(model, tokens) if label == 2 else None
        started = time.monotonic()
        row = session.step()
        torch.cuda.synchronize()
        row['seconds'] = time.monotonic()-started
        if not all(row['gradients'][role] > 0 for role in
                   ('source_read','native_video_lora','native_caption_lora')):
            raise ValueError('Actual generation does not reach source content and native adaptation')
        if label > 1 and not all(value > 0 for value in row['gradients'].values()):
            raise ValueError('An intended learned role receives no actual task gradient')
        for target in model.caption_lora_targets:
            for suffix in (('lora_b',) if label == 1 else ('lora_a','lora_b')):
                parameter = named['wan.'+target+'.'+suffix]
                if (parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())
                        or not bool(parameter.grad.norm() > 0)):
                    raise ValueError('A declared native caption adapter is not learning: '+target)
        suffix = '.lora_b' if label == 2 else '.lora_a'
        if label > 1:
            for index in range(len(model.sites)):
                parameters = [p for name,p in named.items()
                    if name.startswith(f'extractor.tails.{index}.') and name.endswith(suffix)]
                if not any(p.grad is not None and bool(p.grad.norm() > 0) for p in parameters):
                    raise ValueError('A private pretrained source bank has no actual adapter gradient')
        if label == 2:
            after = source_features(model, tokens)
            feature_changes = [float((a-b).square().mean().sqrt()) for a,b in zip(after,before)]
            if not all(value > 0 for value in feature_changes):
                raise ValueError('A real source update vanished in the executed feature precision')
            del before, after
        rows.append(row)
        print(f'Discarded full-size update {len(rows)}/3 (label {label}): {row["seconds"]:.1f}s', flush=True)
    model.zero_grad(set_to_none=True)
    resume = checkpoint_roundtrip(session, args.output.parent)
    gc.collect()
    source_name = next(name for name in named if name.startswith('extractor.tails.0.')
                       and name.endswith('v_proj.lora_b'))
    selected_names = (source_name, 'physical_sites.0.reader.content.weight',
        'physical_sites.0.ffn.up.weight', 'wan.blocks.0.self_attn.v.lora_b',
        'wan.blocks.0.cross_attn.q.lora_b')
    selected = [named[name] for name in selected_names]
    calibration = []
    for sigma in (.1,.5):
        task = flow_task(initial['latent'], noise, sigma)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            content = model.prepare_content(condition, initial['text'],
                video_times=initial['times'], source_tokens=tokens)
            prediction = model(task.noisy, sigma, content)
            _, terms = video_objective(prediction, task, initial['latent'], initial['valid'],
                update=32, process_weight=cfg['loss']['process']['weight'],
                process_warmup=cfg['loss']['process']['warmup_updates'])
        generation = torch.autograd.grad(terms['generation'], selected, retain_graph=True)
        process = torch.autograd.grad(terms['weighted_process'], selected)
        by_parameter = {}
        for name,g,p in zip(selected_names,generation,process):
            ng, np = g.norm(),p.norm()
            if not bool(torch.isfinite(g).all() and torch.isfinite(p).all() and ng > 0 and np > 0):
                raise ValueError('Missing or nonfinite actual objective gradient at '+name)
            by_parameter[name] = dict(generation_norm=float(ng),process_norm=float(np),
                ratio=float(np/ng),cosine=float((g*p).sum()/(ng*np)))
        calibration.append(dict(sigma=sigma,gradients=by_parameter))
        del content,prediction,terms,task,generation,process
    task = flow_task(initial['latent'], noise, .5)
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        null = model.prepare_content(null_condition, null_text, video_times=initial['times'])
        null_prediction = model(task.noisy, .5, null)
        null_loss, _ = video_objective(null_prediction, task, initial['latent'], initial['valid'],
            update=32, physical_present=False)
    null_loss.backward()
    if not bool(named['wan.blocks.0.self_attn.v.lora_b'].grad.norm() > 0):
        raise ValueError('Real empty-string CFG condition cannot train its native path')
    if not bool(named['wan.blocks.0.cross_attn.q.lora_b'].grad.norm() > 0):
        raise ValueError('Empty-string CFG condition cannot train caption adaptation')
    if any(p.grad is not None for name,p in named.items() if not name.startswith('wan.')):
        raise ValueError('A null condition executes a physical/source module')
    model.zero_grad(set_to_none=True)
    del null,null_prediction,null_loss
    model.eval()
    responses = {}
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        content = model.prepare_content(condition, initial['text'],
            video_times=initial['times'], source_tokens=tokens)
        normal = model(task.noisy, .5, content)
        del content
        for mode in ('off','source_mean_values','physical_source_adapters_off',
                     'reading_instruction_off','caption_adapters_off'):
            alternative_tokens = None if mode == 'off' else tokenizer(condition,
                reading_instruction_enabled=mode != 'reading_instruction_off')
            content = model.prepare_content(condition, initial['text'],video_times=initial['times'],
                source_tokens=alternative_tokens,mode=mode)
            predicted = model(task.noisy, .5, content)
            responses[mode] = float((predicted-normal).square().mean().sqrt())
            del content,predicted,alternative_tokens
        donor = data.get(1)
        swapped = swap_reasoning(condition, source_condition(evidence.input(donor)))
        content = model.prepare_content(swapped, initial['text'],video_times=initial['times'],
            source_tokens=tokenizer(swapped))
        predicted = model(task.noisy, .5, content)
        responses['reasoning_swapped'] = float((predicted-normal).square().mean().sqrt())
        if not all(torch.isfinite(torch.tensor(value)) for value in responses.values()):
            raise ValueError('An actual source intervention produces nonfinite predictions')
        if responses['caption_adapters_off'] <= 0:
            raise ValueError('The actual caption adapter updates did not change the executed prediction')
        if set(model.learned_names) != {name for name,p in model.named_parameters() if p.requires_grad}:
            raise ValueError('An inference control changed trainable ownership')
        del normal,content,predicted,donor,swapped
        sampled = sample(model,noise,condition,null_condition,initial['text'],null_text,
            dict(steps=2,shift=5.,cfg=5.),video_times=initial['times'],tokenizer=tokenizer)
        if sampled.shape != initial['latent'].shape or not bool(torch.isfinite(sampled).all()):
            raise ValueError('Actual two-pass CUDA sampling failed')
    report = dict(status='full_source_private_FFN_integration_passed',gpu=gpu,schema=model.schema,
        trainable_parameters=sum(named[name].numel() for name in model.learned_names),
        initial_native_max_error=native_error,actual_optimizer_updates=3,update_labels=[1,2,201],
        updates=rows,source_feature_RMS_change_after_second_update=feature_changes,
        resume=resume,process_calibration=calibration,control_prediction_RMS_changes=responses,
        actual_two_step_CFG_executed=True,latent_shape=list(initial['latent'].shape),
        peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-began,
        weights_retained=False,formal_training_released=False,
        reasoning_benefit_or_PC_SA_quality_improvement_verified=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({key:report[key] for key in ('status','peak_gib','seconds','formal_training_released')}),flush=True)


if __name__ == '__main__':
    main()
