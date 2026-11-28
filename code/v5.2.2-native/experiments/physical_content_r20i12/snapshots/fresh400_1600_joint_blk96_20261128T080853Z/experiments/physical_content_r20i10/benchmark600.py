"""Evaluate the final IT10 checkpoint on original ALL600 and its HARD180 subset.

Each allocated GPU owns complete videos. Use a frozen training source tree;
the sampling implementation, learned weights and official scorer are reused.
This entry point submits no jobs and does not run from the training pipeline.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def read(path):
    return json.loads(Path(path).read_text())


def configure(path):
    settings = read(path)
    if (settings['resource_pool'] not in ('ada-48g', 'amp-48g')
            or settings['workers'] not in range(1, 5)):
        raise ValueError('Use one to four allocated ADA/AMP GPUs')
    base, source = Path(settings['project_root']).resolve(), Path(settings['source']).resolve()
    if (source == base or not source.is_dir()
            or not (source / 'experiments/physical_content_r20i10/physical_content/model.py').is_file()):
        raise ValueError('Use the frozen source tree of the trained candidate')
    sys.path.insert(0, str(source))
    if str(base) not in sys.path:
        sys.path.append(str(base))
    common = module('it10_official600_common', base / 'experiments/physical_content_r20i2_prophy600/common.py')
    inputs = module('it10_original600_inputs', Path(__file__).with_name('evaluation600_inputs.py'))
    return settings, base, source, common, inputs


def checkpoint(settings, source):
    import torch
    from experiments.physical_content_r20i10 import infer
    if not Path(infer.__file__).resolve().is_relative_to(source):
        raise ValueError('Inference must come from the frozen model source')
    record = torch.load(settings['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    cfg = infer.checkpoint_config(record)
    return record, cfg


def manifest(settings, source, inputs):
    record, cfg = checkpoint(settings, source)
    reference = inputs.protocol(settings['reference'])
    policy = cfg['inference']
    expected = dict(steps=50, shift=5.0, cfg=5.0, num_frames=81, height=480,
                    width=832, sampler='shifted_euler', clamp_first=False,
                    best_of_n=1, all600_fps=16)
    if any(policy.get(key) != value for key, value in expected.items()):
        raise ValueError('Preserve the declared whole-video Euler50/CFG5 protocol')
    return dict(
        cases=reference['cases'], suite='all600', task='t2v', mode='normal',
        checkpoint=str(Path(settings['checkpoint']).resolve()), checkpoint_step=400,
        revision=cfg['version'], model=dict(name='R20IT10 joint', source=str(source),
            base_checkpoint=cfg['paths']['wan_checkpoint']),
        fps=16, sampling=policy, evaluation=dict(reference['evaluation'], joint_threshold=4),
        generation_prompts='original_videophy2_caption', scoring_prompts='original_videophy2_caption',
        reasoning_encoding_context='complete reasoning only; frozen online Qwen',
        source_protocol=str(Path(settings['reference']) / 'protocol.json'),
        source_cache=str(Path(settings['reference']) / 'cache'),
        time_conditioning='output frame timestamps0..5s, native temporal stride4, 81frames at16fps',
        noise_policy='unchanged persisted FP32 noise, seed42+case.index',
        hard180_policy='official subset of the same ALL600 videos; no extra generation')


def devices(expected):
    import torch
    from uuid import UUID
    result = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        raw = props.uuid
        identity = UUID(bytes=raw) if isinstance(raw, bytes) else UUID(str(raw).lower().removeprefix('gpu-'))
        result.append(dict(index=index, name=props.name, uuid='GPU-' + str(identity),
                           capacity_gib=props.total_memory / 2**30))
    if len(result) != expected or any('H100' in d['name'].upper() or d['capacity_gib'] < 44 for d in result):
        raise ValueError('Use the explicitly allocated48GiB GPUs: ' + str(result))
    return result


def shard_cases(plan, shard, count):
    if count not in range(1, 5) or not 0 <= shard < count:
        raise ValueError('Invalid complete-video worker partition')
    return [case for i, case in enumerate(plan['cases']) if i % count == shard]


def generate(settings, source, common, inputs, shard, count):
    import torch
    hardware = devices(1)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    output = Path(settings['output'])
    common.save(output / 'jobs' / os.environ.get('DET_EXPERIMENT_ID', 'local')
                / f'hardware_generate_{shard}.json', dict(devices=hardware))
    record, cfg = checkpoint(settings, source)
    from experiments.physical_content_r20i10.physical_content.factory import build_runtime
    from experiments.physical_content_r20i10.sampling import sample
    from experiments.physical_content_r20i7.infer import write_video
    from physgen_native.decoder import VideoDecoder
    model, tokenizer = build_runtime(cfg)
    model.load_learned_checkpoint(record['model'])
    del record
    model.eval().requires_grad_(False)
    decoder = VideoDecoder(cfg).eval()
    plan = read(output / 'manifest.json')
    cases = shard_cases(plan, shard, count)
    for index, case in enumerate(cases):
        video = output / 'cases' / case['id'] / 'planned.mp4'
        metadata = video.with_suffix('.json')
        identity = dict(checkpoint=plan['checkpoint'], checkpoint_step=400,
            revision=plan['revision'], case=case['id'], caption=case['caption'],
            generation_caption=case['caption'], mode='normal', prompt_variant='original',
            sampling=plan['sampling'], fps=16, seed=42 + case['index'],
            time_conditioning=plan['time_conditioning'])
        if video.is_file() and metadata.is_file():
            previous = read(metadata)
            if any(previous.get(key) != value for key, value in identity.items()):
                raise ValueError('Saved video belongs to another checkpoint or protocol: ' + case['id'])
            continue
        if any(video.with_suffix(f'.{task}.json').exists() for task in ('sa', 'pc')):
            raise ValueError('Preserve videos already associated with official scores')
        began = time.monotonic()
        data = inputs.load_case(case, reference=settings['reference'])
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            latent = sample(model, data['noise'], data['evidence'], data['null_evidence'],
                data['text'], data['null_text'], plan['sampling'], video_times=data['video_times'],
                target_request=case['caption'], tokenizer=tokenizer, mode='normal')
            frames = decoder(latent)
        if tuple(frames.shape) != (81, 3, 480, 832) or not bool(torch.isfinite(frames).all()):
            raise ValueError('Unexpected full-video decode')
        rgb = ((frames.permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
        video.parent.mkdir(parents=True, exist_ok=True)
        write_video(rgb, video, 16)
        elapsed = time.monotonic() - began
        common.save(metadata, dict(identity, seconds=elapsed,
                    video_times_seconds=data['video_times'][0].cpu().tolist(),
                    time_metadata=data['time_metadata'], gpu=hardware[0]))
        print(json.dumps(dict(case=case['id'], worker=shard, completed=index + 1,
                              total=len(cases), seconds=elapsed)), flush=True)
        del data, latent, frames, rgb


def score(settings, base, common, shard, count):
    devices(1)
    output = Path(settings['output'])
    plan = read(output / 'manifest.json')
    cases = shard_cases(plan, shard, count)
    folder = output / 'scoring_shards' / str(shard)
    folder.mkdir(parents=True, exist_ok=True)
    link = folder / 'cases'
    if not link.exists():
        link.symlink_to(output / 'cases', target_is_directory=True)
    common.save(folder / 'manifest.json', dict(plan, cases=cases))
    evaluator = module('it10_official_autoeval', base / 'tools/evaluate_videophy2.py')
    evaluator.parse_score = common.physvid_score
    sys.argv = ['evaluate_videophy2.py', str(folder)]
    evaluator.main()


def launch(stage, settings_path, settings, hardware, common):
    from experiments.physical_content_r20i7.evaluate_run import scoring_environment
    python, environment = scoring_environment() if stage == 'score' else (sys.executable, os.environ.copy())
    job = Path(settings['output']) / 'jobs' / os.environ.get('DET_EXPERIMENT_ID', 'local')
    job.mkdir(parents=True, exist_ok=True)
    children, logs = [], []
    try:
        for shard, device in enumerate(hardware):
            log = (job / f'{stage}_{shard}.log').open('a')
            logs.append(log)
            children.append(subprocess.Popen([
                python, '-I' if stage == 'score' else '-B', '-u', str(Path(__file__).resolve()),
                '--settings', str(settings_path.resolve()), '--stage', stage,
                '--shard', str(shard), '--count', str(len(hardware))],
                cwd=settings['project_root'], env=dict(environment, CUDA_VISIBLE_DEVICES=device['uuid']),
                stdout=log, stderr=subprocess.STDOUT))
        while any(child.poll() is None for child in children):
            for child in children:
                if child.poll() not in (None, 0):
                    raise subprocess.CalledProcessError(child.returncode, child.args)
            time.sleep(5)
        for child in children:
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, child.args)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        for log in logs:
            log.close()


def summarize(settings, plan, common):
    output = Path(settings['output'])
    rows = [row for shard in range(settings['workers'])
            for row in read(output / 'scoring_shards' / str(shard) / 'scores.json')['cases']]
    index = {row['id']: row for row in rows}
    if len(rows) != 600 or len(index) != 600 or set(index) != {c['id'] for c in plan['cases']}:
        raise ValueError('Expected all600 unique actual official scores')
    rows = [dict(index[case['id']], is_hard=case['is_hard'], source_case=case['source_id'])
            for case in plan['cases']]
    hard = [row for row in rows if str(row['is_hard']) == '1']
    if len(hard) != 180:
        raise ValueError('Expected the official HARD180 subset')
    result = dict(summary=common.aggregate(rows), hard=common.aggregate(hard), cases=rows,
        checkpoint=plan['checkpoint'], revision=plan['revision'], model=plan['model'],
        suite='all600', definitions=dict(sa='SA>=4', pc='PC>=4', joint='SA>=4 and PC>=4'))
    common.save(output / 'scores.json', result)
    common.save(output / 'hard180_scores.json', dict(summary=result['hard'], cases=hard,
                source=str(output / 'scores.json'), additional_videos_generated=0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings', required=True, type=Path)
    parser.add_argument('--stage', choices=('run', 'generate', 'score', 'preflight'), default='run')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--count', type=int, default=1)
    args = parser.parse_args()
    settings, base, source, common, inputs = configure(args.settings)
    if args.stage == 'generate':
        return generate(settings, source, common, inputs, args.shard, args.count)
    if args.stage == 'score':
        return score(settings, base, common, args.shard, args.count)
    plan = manifest(settings, source, inputs)
    if args.stage == 'preflight':
        for case in plan['cases']:
            folder = Path(settings['reference']) / 'cache' / case['id']
            if not all((folder / name).is_file() for name in (
                    'conditions.pt', 'noise.pt', 'positive.pt', 'negative.pt', 'ready.json')):
                raise ValueError('Missing existing ALL600 input: ' + case['id'])
        print(json.dumps(dict(status='inputs_present', checkpoint=plan['checkpoint'],
            cases=600, hard=180, source=str(source), time_conditioning=plan['time_conditioning'],
            generation_started=False, training_changed=False)), flush=True)
        return
    hardware = devices(settings['workers'])
    output = Path(settings['output'])
    target = output / 'manifest.json'
    if target.exists() and read(target) != plan:
        raise ValueError('Existing evaluation has a different model or protocol')
    common.save(target, plan)
    job = output / 'jobs' / os.environ.get('DET_EXPERIMENT_ID', 'local')
    common.save(job / 'hardware.json', dict(devices=hardware, resource_pool=settings['resource_pool']))
    for stage in ('generate', 'score'):
        common.save(job / 'status.json', dict(stage=stage, status='running'))
        launch(stage, args.settings, settings, hardware, common)
    result = summarize(settings, plan, common)
    common.save(job / 'status.json', dict(status='completed', cases=600, hard=180))
    print(json.dumps(dict(summary=result['summary'], hard=result['hard'])), flush=True)


if __name__ == '__main__':
    main()
