"""Unsubmitted IT11 ALL600/HARD180 adapter using the frozen production model."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE, CACHE, REFERENCE, aggregate, identity, load_case, make_plan, partition, read, save


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def production(source):
    source = source.resolve()
    expected = source / 'experiments/physical_content_r20i11/infer.py'
    if not expected.is_file() or source == BASE:
        raise ValueError('Select the actual immutable IT11 source snapshot')
    sys.path.insert(0, str(source))
    import experiments.physical_content_r20i11.infer as inference
    if Path(inference.__file__).resolve() != expected:
        raise ValueError('Inference imported another source instead of the frozen snapshot')
    return inference


def gpu_guard(expected, output):
    import torch
    from uuid import UUID
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        raw = getattr(props, 'uuid', os.environ.get('CUDA_VISIBLE_DEVICES', ''))
        value = UUID(bytes=raw) if isinstance(raw, bytes) else UUID(str(raw).lower().removeprefix('gpu-'))
        devices.append(dict(name=props.name, uuid='GPU-'+str(value),
                            capacity_gib=props.total_memory/2**30))
    accepted = len(devices) == expected and all(
        'H100' not in d['name'].upper() and d['capacity_gib'] >= 44 for d in devices)
    save(output, dict(devices=devices, expected=expected, accepted=accepted))
    if not accepted:
        raise RuntimeError('Expected the declared48GiB evaluation GPUs before model loading')
    return devices


def manifest(output, plan):
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.manifest.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        target = output / 'manifest.json'
        if target.exists() and read(target) != plan:
            raise ValueError('Preserve the existing evaluation identity')
        save(target, plan)


def complete(video, wanted):
    if not video.is_file() or not video.with_suffix('.json').is_file():
        return False
    saved = read(video.with_suffix('.json'))
    if any(saved.get(k) != v for k, v in wanted.items()):
        raise ValueError('Existing video has another model/condition/timestamp identity')
    return True


def generate(args, plan, cfg, record, inference):
    import torch
    selected = partition(plan['cases'], args.shard, args.count)
    if all(complete(args.output/'cases'/c['id']/'planned.mp4', identity(plan, c)) for c in selected):
        return
    model, tokenizer = inference.build_runtime(cfg)
    model.load_learned_checkpoint(record['model'])
    model.eval().requires_grad_(False)
    from physgen_native.decoder import VideoDecoder
    decoder = VideoDecoder(cfg).eval()
    for case in selected:
        video = args.output/'cases'/case['id']/'planned.mp4'
        wanted = identity(plan, case)
        if complete(video, wanted):
            continue
        if any(video.with_suffix(f'.{task}.json').exists() for task in ('sa', 'pc')):
            raise ValueError('Preserve every video with official scores')
        inputs = load_case(case)
        started = time.monotonic()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            latent = inference.sample(model, inputs['noise'], inputs['evidence'], inputs['null_evidence'],
                inputs['text'], inputs['null_text'], plan['sampling'], video_times=inputs['video_times'],
                target_request=case['caption'], tokenizer=tokenizer, mode='normal')
            frames = decoder(latent)
        if tuple(frames.shape) != (81, 3, 480, 832) or not bool(torch.isfinite(frames).all()):
            raise ValueError('Unexpected decoded complete video')
        rgb = ((frames.permute(0, 2, 3, 1).clamp(-1, 1)+1)*127.5).round().byte().cpu().numpy()
        video.parent.mkdir(parents=True, exist_ok=True)
        inference.write_video(rgb, video, 16)
        save(video.with_suffix('.json'), dict(wanted, seconds=time.monotonic()-started))
        print(json.dumps(dict(case=case['id'], shard=args.shard, status='video_complete')), flush=True)
        del inputs, latent, frames, rgb


def score(args, plan):
    selected = partition(plan['cases'], args.shard, args.count)
    if not all(complete(args.output/'cases'/c['id']/'planned.mp4', identity(plan, c)) for c in selected):
        raise ValueError('Generate every declared shard video before scoring')
    directory = args.output/'scoring_shards'/f'{args.count}_{args.shard}'
    manifest(directory, dict(plan, cases=selected))
    link = directory/'cases'
    if not link.exists():
        link.symlink_to((args.output/'cases').resolve(), target_is_directory=True)
    if link.resolve() != (args.output/'cases').resolve():
        raise ValueError('The scoring shard must refer to these same videos')
    cached = [scored_row(args.output/'cases'/c['id']/'planned.mp4', c) for c in selected]
    if all(row is not None for row in cached):
        save(directory/'scores.json', dict(summary=aggregate(cached), cases=cached,
            suite='all600_shard', reused_complete_scores=True, model_loaded=False))
        return
    evaluator = module('it11_all600_official_evaluator', BASE/'tools/evaluate_videophy2.py')
    official = module('it11_all600_official_parser', REFERENCE/'common.py')
    evaluator.parse_score = official.physvid_score
    previous = sys.argv
    try:
        sys.argv = ['evaluate_videophy2.py', str(directory)]
        evaluator.main()
    finally:
        sys.argv = previous


def scored_row(video, case):
    row = dict(id=case['id'], caption=case['caption'], is_hard=case['is_hard'],
               source_case=case['source_id'])
    for task in ('sa', 'pc'):
        path = video.with_suffix(f'.{task}.json')
        if not path.is_file():
            return None
        saved = read(path)
        if (saved.get('case_id') != case['id'] or saved.get('task') != task
                or type(saved.get('score')) is not int or not 0 <= saved['score'] <= 5):
            raise ValueError('Official score does not match this case/task')
        row[task] = saved['score']
    return row


def summarize(output, plan):
    rows = []
    for case in plan['cases']:
        video = output/'cases'/case['id']/'planned.mp4'
        if not complete(video, identity(plan, case)):
            raise ValueError('Do not aggregate incomplete generation')
        row = scored_row(video, case)
        if row is None:
            raise ValueError('Finish all declared case scores before full600 aggregation')
        rows.append(row)
    hard = [r for r in rows if str(r['is_hard']) == '1']
    if len(rows) != 600 or len(hard) != 180 or len({r['id'] for r in rows}) != 600:
        raise ValueError('Expected all600 and the exact official HARD180 subset')
    result = dict(summary=aggregate(rows), hard=aggregate(hard), cases=rows,
        checkpoint=plan['checkpoint'], revision=plan['revision'], suite='all600',
        model=plan['model'], definitions=dict(sa='SA>=4', pc='PC>=4', joint='SA>=4 and PC>=4'),
        official_zero_fallback_counts={task: sum(r[task] == 0 for r in rows) for task in ('sa', 'pc')})
    save(output/'scores.json', result)
    save(output/'hard180_scores.json', dict(summary=result['hard'], cases=hard,
        source=str(output/'scores.json'), additional_videos_generated=0))
    return result


def launch(args, devices, stage):
    from experiments.physical_content_r20i7.evaluate_run import scoring_environment
    python, environment = scoring_environment() if stage == 'score' else (sys.executable, os.environ.copy())
    children, handles = [], []
    try:
        for shard, device in enumerate(devices):
            log = args.output/'jobs'/f'{stage}_{shard}.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            handle = log.open('a'); handles.append(handle)
            command = [python, '-I' if stage == 'score' else '-B', '-u', str(Path(__file__).resolve()),
                '--stage', stage, '--source', str(args.source), '--checkpoint', str(args.checkpoint),
                '--output', str(args.output), '--shard', str(shard), '--count', str(args.count)]
            children.append(subprocess.Popen(command, cwd=BASE,
                env=dict(environment, CUDA_VISIBLE_DEVICES=device['uuid']), stdout=handle,
                stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None, 0) for p in children):
                raise RuntimeError('A declared evaluation worker failed; preserve its logs and outputs')
            time.sleep(5)
        if any(p.returncode for p in children):
            raise RuntimeError('A declared evaluation worker failed')
    finally:
        for p in children:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait()
        for handle in handles:
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('preflight', 'run', 'generate', 'score', 'summarize'), default='preflight')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--count', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    args = parser.parse_args()
    args.source, args.checkpoint, args.output = (p.resolve() for p in (args.source, args.checkpoint, args.output))
    if not 1 <= args.count <= 4 or not 0 <= args.shard < args.count:
        raise ValueError('Use at most four disjoint whole-video workers')
    if args.stage in ('score', 'summarize'):
        # The official scorer runs in its own existing environment. It needs
        # neither Qwen/Wan imports nor their training checkpoint tensors.
        cfg = read(args.source/'experiments/physical_content_r20i11/configs/candidate.json')
        plan = make_plan(cfg, args.source, args.checkpoint)
        if read(args.output/'manifest.json') != plan:
            raise ValueError('Score the exact original generation manifest')
        if args.stage == 'score':
            gpu_guard(1, args.output/'jobs'/f'hardware_score_{args.shard}.json')
            return score(args, plan)
        result = summarize(args.output, plan)
        save(args.output/'pipeline_status.json', dict(status='completed', cases=600, hard=180))
        print(json.dumps(dict(summary=result['summary'], hard=result['hard'])), flush=True)
        return
    inference = production(args.source)
    if args.stage == 'preflight':
        cfg = read(args.source/'experiments/physical_content_r20i11/configs/candidate.json')
        inference.validate_config(cfg)
        plan = make_plan(cfg, args.source, args.checkpoint)
        for case in plan['cases']:
            for filename in ('conditions.pt', 'noise.pt', 'positive.pt', 'negative.pt', 'ready.json'):
                if not (CACHE/case['id']/filename).is_file():
                    raise ValueError('Missing existing benchmark input: '+case['id'])
        report = dict(status='protocol_ready_pending_final400_and_quality_decision',
            cases=600, hard=180, workers=args.count, source=str(args.source),
            checkpoint=str(args.checkpoint), checkpoint_exists=args.checkpoint.is_file(),
            last_frame_seconds=plan['last_frame_seconds'], original_prompts=True,
            model_loaded=False, submitted=False, generated=False, scored=False)
        if args.report:
            save(args.report, report)
        print(json.dumps(report), flush=True)
        return
    devices = None
    if args.stage in ('run', 'generate'):
        devices = gpu_guard(args.count if args.stage == 'run' else 1,
            args.output/'jobs'/f'hardware_{args.stage}_{args.shard}.json')
    import torch
    torch.set_num_threads(4)
    record = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg = inference.checkpoint_config(record, final_only=True)
    plan = make_plan(cfg, args.source, args.checkpoint)
    manifest(args.output, plan)
    if args.stage == 'generate':
        with torch.no_grad():
            generate(args, plan, cfg, record, inference)
        return
    del record
    if args.stage == 'run':
        for stage in ('generate', 'score'):
            save(args.output/'pipeline_status.json', dict(stage=stage, status='running'))
            launch(args, devices, stage)
    result = summarize(args.output, plan)
    save(args.output/'pipeline_status.json', dict(status='completed', cases=600, hard=180))
    print(json.dumps(dict(summary=result['summary'], hard=result['hard'])), flush=True)


if __name__ == '__main__':
    main()
