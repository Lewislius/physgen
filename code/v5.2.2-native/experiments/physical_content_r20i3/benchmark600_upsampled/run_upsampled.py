"""Generate and score the selected VideoPhy2 protocol from the R20IT3-400 checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_protocol import ROOT, SHARDS, read, save
from run import evaluator_environment, visible_gpus

EVAL_PYTHON = '/home/liuzhirui/miniconda3/envs/physvid/bin/python'
INPUT_FILES = ('positive.pt', 'negative.pt', 'conditions.pt', 'noise.pt', 'ready.json')


def load_protocol(path=ROOT/'protocol.json'):
    protocol = read(path)
    cases = protocol['cases']
    model = protocol['model']
    stats = Path(model['checkpoint']).stat()
    if (len(cases) != 600 or len({c['id'] for c in cases}) != 600
            or sum(str(c['is_hard']) == '1' for c in cases) != 180
            or any(not c['generation_caption'].strip() or c['index'] != i
                   for i, c in enumerate(cases))):
        raise ValueError('Invalid fixed ALL600/HARD180 case list')
    if (stats.st_size, stats.st_mtime_ns) != (model['checkpoint_bytes'], model['checkpoint_mtime_ns']):
        raise ValueError('The frozen R20IT3 evaluation checkpoint changed')
    if protocol['generation_prompt_field'] == 'caption' and any(
            case['generation_caption'] != case['caption'] for case in cases):
        raise ValueError('Original generation and SA captions must match')
    return protocol


def worker_cases(protocol, shard, limit=None):
    return protocol['cases'][shard::protocol.get('shards', SHARDS)][:limit]


def output_dir(protocol):
    return Path(protocol['workspace'])/'outputs'/protocol['model']['name']


def gpu_inventory(expected):
    import torch

    count = torch.cuda.device_count()
    if count != expected:
        raise ValueError(f'Expected {expected} allocated GPUs, saw {count}')
    devices = []
    for index in range(count):
        item = torch.cuda.get_device_properties(index)
        brand = ''.join(c for c in item.name.upper() if c.isalnum())
        if (not any(kind in brand for kind in ('A6000', 'A100', 'A800')) or
                item.total_memory < 45 * 2**30 or item.major < 8):
            raise RuntimeError(f'Unsupported amp-48g GPU: {item.name}, {item.total_memory} bytes')
        devices.append(dict(index=index, name=item.name, uuid=str(item.uuid),
                            total_memory_bytes=item.total_memory))
    if len({device['uuid'] for device in devices}) != expected:
        raise ValueError('Multiple workers would share a GPU')
    return devices


def prepare_inputs(protocol, cases):
    import torch
    from prepare import qwen_stage, t5_stage

    torch.set_num_threads(2)
    cache = Path(protocol['input_cache'])
    expanded = [dict(case, caption=case['generation_caption']) for case in cases]
    for case in expanded:
        folder = cache/case['id']
        for name in ('qwen_positive.pt', 'ready.json'):
            path = folder/name
            if path.is_file():
                marker = read(path) if name.endswith('.json') else torch.load(
                    path, map_location='cpu', weights_only=True)
                if marker['caption'] != case['caption']:
                    raise ValueError(f'{case["id"]}: different caption in the input cache')
    qwen_stage(expanded, cache, None)
    t5_stage(expanded, cache, None, protocol)
    for case in cases:
        folder = cache/case['id']
        ready = read(folder/'ready.json')
        if (not all((folder/name).is_file() for name in INPUT_FILES)
                or ready['id'] != case['id'] or ready['scope'] != 'request_only'
                or ready['caption'] != case['generation_caption']
                or ready['feature_encoder'] != protocol['model']['qwen_checkpoint']
                or ready['seed'] != protocol['sampling']['seed'] + case['index']):
            raise ValueError(f'{case["id"]}: wrong cache identity, encoder or noise seed')


def write_video(frames, path, sampling):
    import imageio.v2 as imageio

    temporary = path.with_suffix('.partial.mp4')
    try:
        with imageio.get_writer(
                str(temporary), fps=sampling['fps'], codec='libx264', pixelformat='yuv420p',
                macro_block_size=None, ffmpeg_params=['-threads', '2', '-crf', '18']) as writer:
            for frame in frames:
                writer.append_data(frame)
        stream, = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
            '-show_entries', 'stream=width,height,nb_read_frames,avg_frame_rate',
            '-of', 'json', str(temporary)], text=True))['streams']
        numerator, denominator = map(int, stream['avg_frame_rate'].split('/'))
        if (stream['width'], stream['height'], int(stream['nb_read_frames']),
                numerator / denominator) != (
                sampling['width'], sampling['height'], sampling['frames'], sampling['fps']):
            raise ValueError(f'Video has incorrect spatial or temporal geometry: {path}')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def video_identity(protocol, case):
    return dict(case=case['id'], caption=case['caption'],
                generation_caption=case['generation_caption'],
                seed=protocol['sampling']['seed'] + case['index'],
                is_hard=case['is_hard'], source_case=case['source_id'],
                model=protocol['model'], sampling=protocol['sampling'],
                task='t2v', first_frame_used=False)


def completed_video(folder, identity):
    path = folder/'video.mp4'
    record = folder/'video.json'
    if not path.is_file() or not record.is_file():
        return False
    saved = read(record)
    if any(saved.get(key) != value for key, value in identity.items()):
        raise ValueError(f'Different video provenance: {folder}')
    return path.stat().st_size > 0


def generate(protocol, cases, job, shard):
    import torch

    spec = protocol['model']
    sys.path.insert(0, spec['source'])
    import bootstrap
    from physical_content.common import REVISION, design_hash, validate_config
    from physical_content.model import PhysicalModel
    from physgen_native.decoder import VideoDecoder

    torch.set_num_threads(2)
    torch.manual_seed(protocol['sampling']['seed'])
    saved = torch.load(spec['checkpoint'], map_location='cpu', mmap=True, weights_only=False)
    cfg = validate_config(saved['config'])
    if (saved['revision'], saved['update'], saved['design_hash']) != (
            REVISION, spec['step'], design_hash(cfg)) or saved['design_hash'] != spec['design_hash']:
        raise ValueError('The checkpoint was saved with different R20IT3 code or settings')
    pending = []
    for case in cases:
        folder = output_dir(protocol)/'cases'/case['id']
        identity = video_identity(protocol, case)
        if not completed_video(folder, identity):
            pending.append((case, folder, identity))
    if not pending:
        return
    model = PhysicalModel(cfg)
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    if (set(saved['model']) != set(model.learned_names)
            or set(saved['constants']) != set(model.constant_state())
            or saved['physical_source_layers'] != list(model.injection_layers)
            or saved['video_lora_targets'] != list(model.video_lora_targets)):
        raise ValueError('Checkpoint state does not match the IT3 architecture')
    with torch.no_grad():
        for name, value in saved['model'].items():
            params[name].copy_(value)
        for name, value in saved['constants'].items():
            buffers[name].copy_(value)
    del saved
    model.eval().requires_grad_(False)
    decoder = VideoDecoder(cfg).eval()
    policy = cfg['inference']
    grid = torch.linspace(1, 0, policy['steps'] + 1, device='cuda')
    grid = policy['shift'] * grid / (1 + (policy['shift'] - 1) * grid)
    for count, (case, output, identity) in enumerate(pending, len(cases)-len(pending)+1):
        start = time.monotonic()
        folder = Path(protocol['input_cache'])/case['id']
        load = lambda path: torch.load(path, map_location='cpu', weights_only=True)
        pos = load(folder/'positive.pt')
        neg = load(folder/'negative.pt')
        conditions = load(folder/'conditions.pt')
        noise = load(folder/'noise.pt')
        reference_folder = Path(protocol['reference_cache'])/case['id']
        if (noise.shape != (1, 48, 21, 30, 52) or
                (reference_folder != folder and not torch.equal(noise, load(reference_folder/'noise.pt')))):
            raise ValueError(f'{case["id"]}: expected the pinned 42+index noise')
        if (pos['sample'] != neg['sample'] or pos['sample'] != case['id']
                or pos['caption'] != case['generation_caption'] or neg['caption']
                or pos['scope'] != 'request_only' or neg['scope'] != 'request_only'
                or pos['model'] != 'Qwen3-VL-8B-Instruct'
                or pos['request_word_strings'] != case['generation_caption'].split()
                or conditions['text'].shape != (1, case['generation_umt5_tokens'], 4096)):
            raise ValueError(f'{case["id"]}: wrong positive, null, or UMT5 condition')
        for evidence in (pos, neg):
            if (evidence['words'].shape != (len(evidence['word_strings']), 4096)
                    or evidence['native_condition'].shape != (len(evidence['word_strings']), 3072)
                    or evidence['request_words'].shape != (len(evidence['request_word_strings']), 4096)):
                raise ValueError(f'{case["id"]}: words and native features are misaligned')
        text, null_text, times = (conditions[key].float().cuda()
                                  for key in ('text', 'null_text', 'times'))
        times = times[None]
        pos, neg = [{key: value.cuda() if torch.is_tensor(value) else value
                     for key, value in evidence.items()} for evidence in (pos, neg)]
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            content, groups = model.prepare_content(pos, text)
            null_content, null_groups = model.prepare_content(neg, null_text)
            x = noise.cuda()
            for index in range(policy['steps']):
                positive, _ = model.velocity(x, None, text, grid[index], content, groups, times)
                negative, _ = model.velocity(x, None, null_text, grid[index], null_content,
                                             null_groups, times)
                x = x + (grid[index+1] - grid[index]) * (negative + policy['cfg'] * (positive-negative))
                if (index+1) % 10 == 0:
                    print(json.dumps(dict(stage='sampling', case=case['id'], step=index+1)), flush=True)
            frames = decoder(x)
        rgb = ((frames.permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
        output.mkdir(parents=True, exist_ok=True)
        write_video(rgb, output/'video.mp4', protocol['sampling'])
        save(output/'video.json', dict(identity, seconds=time.monotonic()-start,
                                      peak_gib=torch.cuda.max_memory_allocated()/2**30))
        save(job/f'generated_shard{shard}.json',
             dict(complete=count, requested=len(cases), last_case=case['id']))
        print(json.dumps(dict(stage='video_complete', case=case['id'], shard=shard,
                              complete=count, seconds=time.monotonic()-start)), flush=True)
        del frames, rgb, x, positive, negative, content, null_content, pos, neg


def score(protocol, cases, job, smoke=False, shard_rows=None):
    from evaluate import main as evaluate

    out = output_dir(protocol)
    for case in cases:
        if not completed_video(out/'cases'/case['id'], video_identity(protocol, case)):
            raise FileNotFoundError(case['id'] + ' has no verified video')
    if smoke:
        smoke_root = job/'smoke'
        target = smoke_root/'outputs'/protocol['model']['name']/'cases'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(out/'cases', target_is_directory=True)
        evaluate(['--partial'], protocol=dict(protocol, cases=cases), root=smoke_root)
        return
    workspace = Path(protocol['workspace'])
    if shard_rows is not None:
        evaluate([], protocol=dict(protocol, cases=cases), root=workspace, shard_rows=shard_rows)
        return
    evaluate([], protocol=protocol, root=workspace)
    scores = read(out/'scores.json')
    local = {}
    for suite, summary in (('ALL600', scores['summary']), ('HARD180', scores['hard'])):
        local[suite] = {metric: 100 * summary[metric+'_pass_rate']
                        for metric in ('pc', 'sa', 'joint')}
    published = protocol['published_prophy_percent']
    delta = {model: {suite: {metric: local[suite][metric] - reported[suite][metric]
                             for metric in ('pc', 'sa', 'joint')} for suite in local}
             for model, reported in published.items()}
    save(out/'prophy_comparison.json', dict(
        scope=protocol['scope'], paper=protocol['paper'], metric_unit='percent',
        r20it3=local, prophy_reported=published, delta_percentage_points=delta))


def command(protocol, phase, shard=0, limit=None):
    python = EVAL_PYTHON if phase == 'score' else sys.executable
    args = [python, '-I', '-B', '-u', __file__, '--phase', phase, '--shard', str(shard),
            '--protocol', str(Path(protocol['workspace'])/'protocol.json')]
    if limit is not None:
        args.extend(('--limit', str(limit)))
    return args


def run_shard(protocol, shard):
    if not protocol.get('reuse_prepared_inputs'):
        if shard == 0:
            for phase in ('prepare', 'generate', 'score'):
                env = evaluator_environment() if phase == 'score' else None
                subprocess.run(command(protocol, phase, limit=1), env=env, check=True)
        subprocess.run(command(protocol, 'prepare', shard), check=True)
    subprocess.run(command(protocol, 'generate', shard), check=True)
    if protocol.get('score_per_shard'):
        subprocess.run(command(protocol, 'score', shard), env=evaluator_environment(), check=True)


def launch(protocol, job):
    ids = visible_gpus()
    shards = protocol.get('shards', SHARDS)
    devices = gpu_inventory(shards)
    if len(ids) != shards:
        raise ValueError(f'Allocation visibility differs from the {shards}-GPU plan')
    save(job/'allocation.json', dict(devices=devices, resource_pool='amp-48g'))
    stage = 'generating_and_scoring' if protocol.get('score_per_shard') else 'preparing_and_generating'
    save(job/'status.json', dict(stage=stage, slots=shards, cases=600))
    processes = []
    try:
        for shard, gpu in enumerate(ids):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, GPU_POLICY='amp-48g')
            with (job/f'shard{shard}.log').open('a') as log:
                worker = subprocess.Popen(command(protocol, 'shard', shard), env=env, stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(worker)
        while any(worker.poll() is None for worker in processes):
            failed = [(shard, worker.returncode) for shard, worker in enumerate(processes)
                      if worker.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f'GPU worker failed: {failed}')
            time.sleep(5)
        if any(worker.returncode for worker in processes):
            raise RuntimeError('A generation worker exited with an error')
    finally:
        import signal
        for worker in processes:
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGTERM)
                worker.wait()
    if protocol.get('score_per_shard'):
        from evaluate import write_results
        rows = []
        for shard in range(shards):
            part = read(job/f'shard{shard}'/'scores.json')
            if [row['id'] for row in part] != [c['id'] for c in worker_cases(protocol, shard)]:
                raise ValueError(f'Incomplete or mismatched scores in shard {shard}')
            rows.extend(part)
        write_results(rows, protocol, Path(protocol['workspace']))
    else:
        save(job/'status.json', dict(stage='scoring', cases=600))
        env = evaluator_environment()
        env.update(CUDA_VISIBLE_DEVICES=ids[0], GPU_POLICY='amp-48g')
        with (job/'evaluate.log').open('a') as log:
            subprocess.run(command(protocol, 'score'), env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    save(job/'status.json', dict(stage='completed', cases=600, hard_cases=180,
                                 output=str(output_dir(protocol))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT/'protocol.json')
    parser.add_argument('--phase', default='all',
                        choices=('all', 'shard', 'prepare', 'generate', 'score', 'describe'))
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--limit', type=int, choices=(1,))
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    shards = protocol.get('shards', SHARDS)
    if not 0 <= args.shard < shards:
        parser.error(f'shard must be in [0, {shards})')
    job = Path(protocol['workspace'])/'jobs'/os.getenv('DET_EXPERIMENT_ID', 'local')
    if args.phase == 'describe':
        print(json.dumps(dict(checkpoint=protocol['model']['checkpoint'],
                              output=str(output_dir(protocol)), cases=len(protocol['cases']),
                              shard_counts=[len(worker_cases(protocol, i)) for i in range(shards)],
                              sampling=protocol['sampling'], evaluation=protocol['evaluation'])))
        return
    job.mkdir(parents=True, exist_ok=True)
    if args.phase == 'all':
        launch(protocol, job)
    elif args.phase == 'shard':
        run_shard(protocol, args.shard)
    else:
        gpu_inventory(1)
        cases = worker_cases(protocol, args.shard, args.limit)
        if args.phase == 'prepare':
            prepare_inputs(protocol, cases)
        elif args.phase == 'generate':
            generate(protocol, cases, job, args.shard)
        elif protocol.get('score_per_shard'):
            score(protocol, cases, job, shard_rows=job/f'shard{args.shard}'/'scores.json')
        else:
            score(protocol, cases if args.limit else protocol['cases'], job, smoke=bool(args.limit))


if __name__ == '__main__':
    main()
