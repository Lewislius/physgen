"""Actual full-video previews from the live model, preserving training state.

No early checkpoint selection, official scoring or learned-quality objective.
The production sampler and RGB conversion are shared with final inference.
"""
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import random
import time

import torch

from experiments.physical_content_r20i11.sampling import sample
from experiments.physical_content_r20i12.evaluation_inputs import protocol, load_case
from experiments.physical_content_r20i7.infer import write_video, save_json


@contextmanager
def temporary_inference(model):
    """Restore exact mixed module modes and RNG even when a preview fails."""
    modes = [(module, module.training) for module in model.modules()]
    cpu_rng, python_rng = torch.get_rng_state(), random.getstate()
    cuda_rng = {index: torch.cuda.get_rng_state(index)
                for index in {p.device.index for p in model.parameters() if p.is_cuda}}
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, mode in modes:
            module.training = mode
        torch.set_rng_state(cpu_rng)
        random.setstate(python_rng)
        for index, state in cuda_rng.items():
            torch.cuda.set_rng_state(state, index)


@torch.no_grad()
def generate_rgb(model, tokenizer, decoder, inputs, policy, request, *, mode='normal'):
    device = inputs['noise'].device.type
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device=='cuda', cache_enabled=False):
        latent = sample(model, inputs['noise'], inputs['evidence'], inputs['null_evidence'],
            inputs['text'], inputs['null_text'], policy, video_times=inputs['video_times'],
            target_request=request, tokenizer=tokenizer, mode=mode)
        frames = decoder(latent)
    expected = (policy['num_frames'], 3, policy['height'], policy['width'])
    if tuple(frames.shape) != expected or not bool(torch.isfinite(frames).all()):
        raise ValueError('Unexpected complete-video RGB decode')
    return ((frames.permute(0, 2, 3, 1).clamp(-1, 1)+1)*127.5).round().byte().cpu().numpy()


def write_live_preview(model, tokenizer, cfg, update, output, *, scope):
    """Decode the same two original-prompt cases without reloading foundations."""
    if update not in (0, 25, 100):
        raise ValueError('Only the predeclared initialization/25/100 visual previews')
    reference, cases = protocol('videophy40', ['VP004', 'VP008'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(cfg['paths']['run_dir'])/f'step{update:04d}.pt'
    if update == 100 and not checkpoint.is_file():
        raise ValueError('Save the complete100-update checkpoint before its live preview')
    checkpoint = str(checkpoint) if update==100 else None
    plan = dict(cases=cases, suite='early_visual_preview', mode='normal',
        checkpoint=checkpoint, in_memory_training_update=update,
        revision=model.schema, sampling=cfg['inference'], fps=24, scope=scope,
        original_prompts=True, official_scoring=False, checkpoint_selection=False)
    if (output/'manifest.json').exists() and json.loads((output/'manifest.json').read_text()) != plan:
        raise ValueError('Preserve a preview belonging to another actual model/update')
    save_json(output/'manifest.json', plan)
    decoder = None
    try:
        with temporary_inference(model):
            from physgen_native.decoder import VideoDecoder
            decoder = VideoDecoder(cfg).eval()
            for case in cases:
                path = output/'cases'/case['id']/'planned.mp4'
                metadata = path.with_suffix('.json')
                if path.exists() or metadata.exists():
                    raise FileExistsError('Keep previews from this previous process attempt')
                started = time.monotonic()
                inputs = load_case(case, cfg)
                rgb = generate_rgb(model, tokenizer, decoder, inputs,
                                   cfg['inference'], case['caption'])
                path.parent.mkdir(parents=True, exist_ok=True)
                write_video(rgb, path, 24)
                save_json(metadata, dict(case=case['id'], caption=case['caption'],
                    generation_caption=case['caption'], mode='normal',
                    checkpoint=checkpoint, in_memory_training_update=update,
                    revision=model.schema, sampling=cfg['inference'], fps=24,
                    prompt_variant='original', seconds=time.monotonic()-started,
                    seed=inputs['seed'], official_scoring=False, scope=scope))
                print(f'Live preview update{update} {case["id"]}', flush=True)
                del inputs, rgb
    finally:
        del decoder
        gc.collect()
        if any(p.is_cuda for p in model.parameters()):
            torch.cuda.empty_cache()
    save_json(output/'status.json', dict(status='generated_pending_actual_visual_review',
        update=update, cases=['VP004','VP008'], original_prompts=True,
        RNG_restored=True, training_modes_restored=True, training_parameters_changed=False,
        official_scoring=False, quality_passed=None, goal_achieved=False))
