"""Evaluation-only A400: official expanded ALL600, fixed HARD180, no law."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def validate_protocol(protocol):
    cases = protocol['cases']
    if (len(cases) != 600 or len({c['id'] for c in cases}) != 600
            or sum(str(c['is_hard']) == '1' for c in cases) != 180
            or any(c['index'] != i for i, c in enumerate(cases))
            or protocol['phys_law_enabled'] is not False):
        raise ValueError('Use the complete official ALL600 and its fixed HARD180, without law')


def evidence(case, protocol, native_overrides, device='cuda'):
    import torch
    folder = Path(protocol['caption_cache']) / case['id']
    cached = torch.load(folder / 'conditions.pt', map_location='cpu', weights_only=True, mmap=True)
    ready = read(folder / 'ready.json')
    if ready['caption'] != case['generation_caption'] or ready['seed'] != 42 + case['index']:
        raise ValueError('Expanded caption or persisted noise seed changed')
    raw = (native_overrides[case['id']] if case['id'] in native_overrides else
           torch.load(Path(case['reasoning_inputs']) / 'positive.pt', map_location='cpu',
                      weights_only=True, mmap=True))
    relations = raw['relations']
    words = raw['word_strings']
    native = raw['native_condition']
    if (' '.join(relations).split() != words or native.shape != (len(words), 3072)
            or not len(words) or not torch.isfinite(native).all()):
        raise ValueError('The complete R and its original native word values must correspond')
    positive = dict(caption=case['generation_caption'], scope='request_only',
                    relations=relations, word_strings=words,
                    native_condition=native.to(device), reasoning_source_sample=case['id'])
    negative = dict(caption='', scope='request_only', relations=[''])
    noise = torch.load(folder / 'noise.pt', map_location='cpu', weights_only=True)
    if noise.shape != (1, 48, 21, 30, 52) or cached['text'].shape[-1] != 4096:
        raise ValueError('Use official Wan2.2 geometry and exact full native caption features')
    null = torch.load(protocol['unconditional_text_cache'], map_location='cpu', weights_only=True)['null_text']
    if null.ndim == 2:
        null = null[None]
    return dict(noise=noise.float().to(device), evidence=positive, null_evidence=negative,
                text=cached['text'].float().to(device), null_text=null.float().to(device),
                video_times=__import__('torch').arange(0, 81, 4, device=device,
                    dtype=torch.float32)[None] / 16)


def prepare_overrides(model, cfg, protocol):
    """Encode the explicitly corrected R records; do not regenerate other R."""
    import re
    import torch
    overrides = protocol.get('reasoning_corrections', {})
    if not overrides:
        return {}
    from wan.modules.t5 import T5EncoderModel
    base = Path(cfg['paths']['wan_checkpoint'])
    encoder = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device='cuda',
        checkpoint_path=str(base / 'models_t5_umt5-xxl-enc-bf16.pth'),
        tokenizer_path=str(base / 'google/umt5-xxl'))
    result = {}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for case, statements in overrides.items():
            lines = [encoder.tokenizer._clean(x) for x in statements]
            values = []
            for line in lines:
                encoded = encoder.tokenizer.tokenizer(line, return_tensors='pt',
                    add_special_tokens=True, return_offsets_mapping=True, truncation=False)
                offsets = encoded.pop('offset_mapping')[0]
                hidden = encoder.model(encoded['input_ids'].cuda(), encoded['attention_mask'].cuda())
                native = model.wan.text_embedding(hidden).float()[0]
                for word in re.finditer(r'\S+', line):
                    indices = ((offsets[:, 1] > word.start()) &
                               (offsets[:, 0] < word.end())).nonzero().flatten().cuda()
                    if not indices.numel():
                        raise ValueError('Corrected source word has no native encoding')
                    values.append(native[indices].mean(0).cpu())
            result[case] = dict(relations=lines, word_strings=' '.join(lines).split(),
                                native_condition=torch.stack(values).bfloat16())
    del encoder
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    return result


def generate(args, protocol):
    import torch
    from experiments.physical_content_r20i7.runtime import gpu_guard
    from experiments.physical_content_r20i9.infer import checkpoint_config
    from experiments.physical_content_r20i9.physical_content.factory import build_runtime
    from experiments.physical_content_r20i9.sampling import sample
    from experiments.physical_content_r20i7.infer import write_video
    from physgen_native.decoder import VideoDecoder
    name = gpu_guard()
    print('ALL600 device: ' + name, flush=True)
    torch.set_num_threads(4)
    record = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg = checkpoint_config(record)
    model, tokenizer = build_runtime(cfg)
    model.load_learned_checkpoint(record['model'])
    del record
    model.eval().requires_grad_(False)
    decoder = VideoDecoder(cfg).eval()
    overrides = prepare_overrides(model, cfg, protocol)
    plan = copy.deepcopy(protocol['manifest_base'])
    policy = dict(cfg['inference'])
    policy.pop('fixed40_60_fps', None)
    policy.update(fps=16, seed_policy='42+official index', frames=81)
    cases = [dict(c, output=f'cases/{c["id"]}/planned.mp4', generation_seed=42+c['index'])
             for c in protocol['cases']]
    plan.update(cases=cases, suite='videophy600', mode='normal', fps=16, sampling=policy,
        source_protocol='official VideoPhy2 ALL600 and fixed HARD180',
        conditioning='official expanded caption plus complete R; no phys_law',
        phys_law_enabled=False, inference_phys_law_source=None,
        noise_policy='existing per-case FP32 noise, seed42+official index',
        scope='A400 T2V, official expanded ALL600; HARD180 is the official fixed subset; no law')
    plan['protocol_reference'] = protocol['paper']
    plan['sampler_disclosure'] = protocol['sampler_disclosure']
    plan['reasoning_sources'] = protocol['reasoning_source_description']
    manifest = args.output / 'manifest.json'
    if manifest.exists() and read(manifest) != plan:
        raise ValueError('Do not overwrite videos from another complete evaluation protocol')
    save(manifest, plan)
    for index, case in enumerate(cases, 1):
        path = args.output / case['output']
        metadata = path.with_suffix('.json')
        identity = dict(case=case['id'], caption=case['caption'],
            generation_caption=case['generation_caption'], checkpoint=str(args.checkpoint),
            revision=cfg['version'], mode='normal', fps=16, seed=case['generation_seed'],
            is_hard=case['is_hard'], phys_law_enabled=False, sampling=policy)
        if path.is_file() and metadata.is_file():
            old = read(metadata)
            if any(old.get(k) != v for k, v in identity.items()):
                raise ValueError('A completed video has different model/input provenance')
            continue
        started = time.monotonic()
        loaded = evidence(case, protocol, overrides)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            latent = sample(model, loaded['noise'], loaded['evidence'], loaded['null_evidence'],
                loaded['text'], loaded['null_text'], policy, video_times=loaded['video_times'],
                target_request=case['generation_caption'], tokenizer=tokenizer, mode='normal')
            frames = decoder(latent)
        if tuple(frames.shape) != (81, 3, 480, 832):
            raise ValueError('Full600 must retain the declared frame geometry')
        rgb = ((frames.permute(0, 2, 3, 1).clamp(-1, 1)+1)*127.5).round().byte().cpu().numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        write_video(rgb, path, 16)
        save(metadata, dict(identity, seconds=time.monotonic()-started,
                            peak_gib=torch.cuda.max_memory_allocated()/2**30))
        save(args.output/'generation_status.json', dict(completed=index, requested=600,
             last_case=case['id'], status='generating', goal_achieved=False))
        print(f'ALL600 [{index}/600] {case["id"]}', flush=True)
        del loaded, latent, frames, rgb
    save(args.output/'generation_status.json', dict(completed=600, requested=600, status='complete'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generate-only', action='store_true')
    args = parser.parse_args()
    protocol = read(args.protocol)
    validate_protocol(protocol)
    if args.generate_only:
        return generate(args, protocol)
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output/'pipeline_status.json', dict(stage='ALL600_generation', goal_achieved=False))
    subprocess.run([sys.executable, '-B', '-u', str(Path(__file__).resolve()),
        '--protocol', str(args.protocol), '--checkpoint', str(args.checkpoint),
        '--output', str(args.output), '--generate-only'], cwd=ROOT, check=True)
    from experiments.physical_content_r20i7.evaluate_run import scoring_environment
    python, env = scoring_environment()
    save(args.output/'pipeline_status.json', dict(stage='ALL600_scoring', goal_achieved=False))
    subprocess.run([python, '-I', '-B', '-u', str(HERE/'evaluate.py'), str(args.output)],
                   cwd=ROOT, env=env, check=True)
    from experiments.physical_content_r20i7.evaluate import aggregate
    scores = read(args.output/'scores.json')
    hard_ids = {c['id'] for c in protocol['cases'] if str(c['is_hard']) == '1'}
    hard = [r for r in scores['cases'] if r['id'] in hard_ids]
    if len(scores['cases']) != 600 or len(hard) != 180:
        raise ValueError('ALL600/HARD180 requires complete official membership')
    save(args.output/'HARD180_scores.json', dict(summary=aggregate(hard), cases=hard,
        source='same ALL600 videos and official scores; no second generation',
        checkpoint=str(args.checkpoint), phys_law_enabled=False))
    save(args.output/'pipeline_status.json', dict(status='ALL600_HARD180_scored_visual_review_pending',
        all_cases=600, hard_cases=180, goal_achieved=False))


if __name__ == '__main__':
    main()
