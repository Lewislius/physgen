"""Actual Blackwell validation: native equality, initial RGB, two discarded updates."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch

from experiments.physical_content_r20i12.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i12.physical_content.caption_views import NativeCaptionViews, condition_inputs
from experiments.physical_content_r20i12.runtime import TrainingSession
from experiments.physical_content_r20i12.quality_preview import write_live_preview
from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition
from experiments.physical_content_r20i7.physical_content.data import CachedReasoning
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from experiments.physical_content_r20i7.infer import save_json
from tools.blk_devices import require_training_device

STATUS = 'passed_actual_full_size_IT12_scene_grounded_generation'


def check(cfg, output):
    output = Path(output)
    validate_config(cfg)
    if output.exists():
        raise FileExistsError('Preserve existing full-size evidence')
    eid = os.environ.get('DET_EXPERIMENT_ID', 'local')
    gpu = require_training_device(Path(cfg['paths']['experiment_dir'])/'reports/gpu_allocations'/f'{eid}.json')
    torch.set_num_threads(4)
    torch.manual_seed(cfg['train']['seed'])
    torch.cuda.manual_seed_all(cfg['train']['seed'])
    random.seed(cfg['train']['seed'])
    data, evidence = NativeCaptionViews(cfg), CachedReasoning(cfg)
    began = time.monotonic()
    print('IT12 actual full-size check; no validation weights enter formal training.', flush=True)
    model, tokenizer = build_runtime(cfg)
    if (model.wan.dim != 3072 or model.extractor.width != 4096
            or len(model.extractor.foundation.layers) != 36):
        raise ValueError('Use the actual official full-size foundations')
    for depth, site in zip(model.sites, model.physical_sites):
        native = model.wan.blocks[depth]
        for name, copied in site.block.named_parameters():
            path, attribute = name.rsplit('.', 1) if '.' in name else ('', name)
            original_module = native.get_submodule(path)
            original_module = getattr(original_module, 'base', original_module)
            original = getattr(original_module, attribute)
            torch.testing.assert_close(copied, original.float(), atol=0, rtol=0)
            if copied.data_ptr() == original.data_ptr():
                raise ValueError('Use independent physical blocks from corresponding depths')
        for name, reference in site.native_reasoning_reference.items():
            originals = dict(getattr(native.cross_attn, name).named_parameters())
            for parameter_name, parameter in reference.named_parameters():
                torch.testing.assert_close(parameter, originals[parameter_name].float(), atol=0, rtol=0)
                if parameter.requires_grad:
                    raise ValueError('The native reasoning reference stays immutable')
    null_text = torch.load(cfg['paths']['unconditional_text_cache'],
                          map_location='cpu', weights_only=True)['null_text'].float().to('cuda')
    session = TrainingSession(model, cfg['train'], cfg['loss'], data, evidence, tokenizer, null_text)
    cursor = next(i for i, arm in enumerate(session.arms) if arm == 'joint')
    initial = data.get(cursor)
    if tuple(initial['latent'].shape) != (1, 48, 21, 30, 52):
        raise ValueError('Validate the full video canvas')
    raw, text, request = condition_inputs('joint', initial, evidence, null_text)
    condition = source_condition(raw)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        content = model.prepare_content(condition, text, video_times=initial['times'],
            target_request=request, source_tokens=tokenizer(condition))
        task = flow_task(initial['latent'], torch.randn_like(initial['latent']), .5)
        actual = model(task.noisy, .5, content)
        length = 21*15*26
        native = model.wan([task.noisy[0]], torch.full((1, length), 500., device='cuda'),
                           [text[0]], length)[0][None]
        error = float((actual-native).abs().max())
        torch.testing.assert_close(actual, native, atol=0, rtol=0)
    del initial, raw, text, condition, content, task, actual, native
    preview = Path(cfg['paths']['run_dir'])/'preflight'/f'initial_rgb_{eid}_{uuid.uuid4().hex[:12]}'
    write_live_preview(model, tokenizer, cfg, 0, preview,
        scope='official initialization before two discarded validation updates; not trained weights')
    rows = []
    for label in (1, 2):
        started = time.monotonic()
        row = session.step()
        torch.cuda.synchronize()
        required = ({'native_video_lora', 'physical_execution', 'physical_interface'}
                    if label == 1 else set(cfg['train']['peak_lrs']))
        if any(not row['gradients'][key] > 0 for key in required):
            raise ValueError('A required generation path received no actual gradient')
        rows.append(dict(update=label, seconds=time.monotonic()-started,
            gradients=row['gradients'], total=row['total'], fm=row['fm'], tail=row['tail'],
            process=row['process'], examples=row['examples']))
        print(f'Discarded actual update {label}/2: {rows[-1]["seconds"]:.1f}s', flush=True)
    if any(not bool(torch.count_nonzero(site.content.weight)) for site in model.physical_sites):
        raise ValueError('A physical content projection did not update')
    report = dict(status=STATUS, runtime_configuration=cfg, actual_gpu=gpu,
        initial_native_max_error=error, generation_updates=rows,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,
        learned_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        elapsed_seconds=time.monotonic()-began, actual_discarded_updates=2,
        initial_preview_output=str(preview), initial_RGB_actual_visual_review_required=True,
        check_weights_retained=False, formal_training_started=False,
        process_gradient_scope=cfg['loss']['process']['gradient_scope'],
        physical_quality_gain_proven=False)
    save_json(output, report)
    print(json.dumps({k: report[k] for k in ('status','peak_gib','learned_parameters','elapsed_seconds')}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(json.loads(args.config.read_text()), args.output)


if __name__ == '__main__':
    main()
