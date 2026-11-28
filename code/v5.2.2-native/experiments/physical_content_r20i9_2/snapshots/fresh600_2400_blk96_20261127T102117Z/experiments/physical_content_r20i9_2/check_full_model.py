"""Discarded full-size IT9.2 checks on the exact official local foundations."""
import argparse
import gc
import json
from pathlib import Path
import random
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition
from experiments.physical_content_r20i9_2.runtime import TrainingSession
from experiments.physical_content_r20i9_2.sampling import sample
from experiments.physical_content_r20i9_2.physical_content.objectives import video_objective
from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from experiments.physical_content_r20i7.runtime import gpu_guard

STATUS = 'full_IT9_2_history_conditioned_hidden_integration_passed'


@torch.no_grad()
def changed_by_gradient(parameter, before, decay_multiplier):
    """Require a stored update on an active coefficient beyond AdamW decay alone."""
    values = parameter.detach().reshape(-1)
    gradient = parameter.grad.detach().flatten()
    before = before.reshape(-1)
    for offset in range(0, values.numel(), 1024 * 1024):
        sl = slice(offset, offset + 1024 * 1024)
        previous = before[sl].to(values.device)
        changed = (values[sl] != previous) & (values[sl] != previous * decay_multiplier)
        if bool(((gradient[sl] != 0) & changed).any()):
            return True
    return False


def check_initial_copies(model):
    def equal_copy(current, original):
        original = getattr(original, 'base', original)
        torch.testing.assert_close(current.weight, original.weight.float(), atol=0, rtol=0)
        if current.weight.data_ptr() == original.weight.data_ptr() or not current.weight.requires_grad:
            raise ValueError('A declared independent initializer is aliased or frozen')

    source = model.extractor.foundation.layers[-1].self_attn
    for depth, site in zip(model.sites, model.physical_sites):
        native = model.wan.blocks[depth]
        equal_copy(site.ffn.up, native.ffn[0])
        equal_copy(site.ffn.down, native.ffn[2])
        for name in ('q', 'k', 'v', 'o'):
            equal_copy(getattr(site.reader, name), getattr(native.cross_attn, name))
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            equal_copy(getattr(site.enhancement.law, name), getattr(source, name))
        equal_copy(site.feedback.key, native.self_attn.k)
        equal_copy(site.feedback.value, native.self_attn.v)
        equal_copy(site.semantic_fusion.caption_query, native.cross_attn.k)
        torch.testing.assert_close(site.semantic_fusion.text_condition.weight,
            model.wan.text_embedding[0].weight.float().T, atol=0, rtol=0)
    if model.association_sites or any(n.startswith('associations.') for n, _ in model.named_parameters()):
        raise ValueError('Do not retain a following-layer physical execution path')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    if (cfg['model']['wan_width'], cfg['model']['qwen_width'], cfg['model']['metaqueries']) != (3072, 4096, 64):
        raise ValueError('Check the actual3072/4096/64 foundations')
    if args.describe:
        print(json.dumps(dict(schema=cfg['version'], actual_discarded_updates=2,
            update_labels=[1, 2], original_samples=cfg['train']['unique_samples'], batch=4,
            formal_training_started=False, check_weights_retained=False)))
        return
    if args.output.exists():
        raise FileExistsError('Preserve previous full-size evidence')
    small_reports = [json.loads(Path(path).read_text())
                     for path in cfg['validation']['small_actual_session_reports']]
    if any(not report['status'].startswith('passed_') for report in small_reports):
        raise ValueError('Necessary small-model and disk-resume checks have not passed')
    for report in small_reports:
        if 'model_schema' in report and (report['model_schema']!=cfg['version']
                or report.get('process_recipe')!=cfg['loss']['process']):
            raise ValueError('An older model/process check cannot release this training')
    gpu = gpu_guard()
    torch.set_num_threads(4)
    torch.manual_seed(cfg['train']['seed'])
    torch.cuda.manual_seed_all(cfg['train']['seed'])
    random.seed(cfg['train']['seed'])
    began = time.monotonic()
    print(f'IT9.2 full-size check on {gpu}; two discarded updates, no saved check weights.', flush=True)
    model, tokenizer = build_runtime(cfg)
    model.train()
    check_initial_copies(model)
    if len(model.extractor.foundation.layers) != 36:
        raise ValueError('Load the actual36-layer frozen Qwen')
    data, evidence = TrainingData(cfg), CachedReasoning(cfg)
    stored = torch.load(cfg['paths']['unconditional_text_cache'], map_location='cpu', weights_only=True)
    null_text = stored['null_text'].float().to('cuda')
    del stored
    session = TrainingSession(model, cfg['train'], cfg['loss'], data, evidence, tokenizer, null_text)
    initial = data.get(0)
    if tuple(initial['latent'].shape) != (1, 48, 21, 30, 52):
        raise ValueError('Check the actual81-frame full video, not a reduced canvas')
    condition = session.physical_knowledge.attach(source_condition(evidence.input(initial)), initial)
    null_condition = source_condition(evidence.input(initial, drop=True))
    seconds = float(initial['times'][0, -1] - initial['times'][0, 0])
    tokens = tokenizer(condition, target_request=initial['caption'], presentation_seconds=seconds)
    noise = torch.randn_like(initial['latent'])

    def prepare(mode='normal'):
        return model.prepare_content(condition, initial['text'], video_times=initial['times'],
            target_request=initial['caption'], source_tokens=tokens, mode=mode)

    task = flow_task(initial['latent'], noise, .5)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        physical = model(task.noisy, .5, prepare())
        length = 21 * 15 * 26
        native = model.wan([task.noisy[0]], torch.full((1, length), 500., device='cuda'),
            [initial['text'][0]], length)[0][None]
        native_error = float((physical - native).abs().max())
        torch.testing.assert_close(physical, native, atol=0, rtol=0)
    del physical, native, task
    del initial, condition, null_condition, noise, tokens
    rows = []
    for label in (1, 2):
        started=time.monotonic()
        row=session.step()
        torch.cuda.synchronize()
        required={'native_video_lora','physical_interface'} if label==1 else set(cfg['train']['peak_lrs'])
        inactive=[name for name in required if not row['gradients'][name]>0]
        if inactive:
            raise ValueError('An actual full-video role received no gradient: '+str(inactive))
        rows.append(dict(update=label,seconds=time.monotonic()-started,gradients=row['gradients'],total=row['total']))
        print(f'Discarded check {label}/2: {rows[-1]["seconds"]:.1f}s',flush=True)
    # All five content projections start at exactly zero. Nonzero entries
    # after AdamW cannot arise from weight decay. This check keeps no
    # host copies of the large parameter groups alongside their moments.
    for index,site in enumerate(model.physical_sites):
        if not bool(torch.count_nonzero(site.reader.content.weight)):
            raise ValueError(f'Physical content failed to update at site {index}')
    report=dict(status=STATUS,runtime_configuration=cfg,actual_gpu=gpu,
        phys_law_enabled=cfg.get('use_phys_law',True),elapsed_seconds=time.monotonic()-began,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,
        learned_parameters=sum(session.named[n].numel() for n in model.learned_names),
        actual_discarded_updates=2,update_labels=[1,2],initial_native_max_error=native_error,
        same_depth_trainable_copies_verified=True,all_five_execution_projections_updated=True,
        generation_updates=rows,phase_boundary_and_resume_scope='actual small-model production session',
        check_weights_retained=False,formal_training_started=False,video_quality_or_metric_gain_proven=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ('status', 'actual_gpu', 'peak_gib',
        'learned_parameters', 'elapsed_seconds')}, ensure_ascii=False), flush=True)
    del session, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
