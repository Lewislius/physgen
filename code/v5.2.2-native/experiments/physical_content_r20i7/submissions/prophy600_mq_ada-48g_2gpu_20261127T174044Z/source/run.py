"""Evaluation-only sharding of completed MQ/GT checkpoints on allocated GPUs.

Copy beside the submission's settings.json and unchanged ALL600 common.py.
Each worker owns complete videos. Neither distributed attention nor model
weights, sampler equations, prompts, noise or official score parsing change.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BASE, CACHE, CHECKPOINT, OUTPUT, REFERENCE, SETTINGS, SOURCE,
                    aggregate, load_case, protocol, read, save)
if str(BASE) not in sys.path:
    sys.path.append(str(BASE))


def allocated_devices(expected):
    import torch
    from uuid import UUID
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        raw = getattr(props, 'uuid', os.environ.get('CUDA_VISIBLE_DEVICES', ''))
        uuid = str(UUID(bytes=raw) if isinstance(raw, bytes)
                   else UUID(str(raw).lower().removeprefix('gpu-')))
        devices.append(dict(index=index, name=props.name, uuid='GPU-'+uuid,
                            capacity_gib=props.total_memory/2**30))
    accepted = len(devices) == expected and all(
        'H100' not in d['name'].upper() and d['capacity_gib'] >= 44
        for d in devices)
    hardware_name = 'hardware_'+os.environ['PHYS_EVAL_WORKER']+'.json' if 'PHYS_EVAL_WORKER' in os.environ else 'hardware.json'
    save(OUTPUT/'jobs'/os.environ.get('DET_EXPERIMENT_ID', 'local')/hardware_name,
         dict(devices=devices, expected=expected, accepted=accepted,
              resource_pool=SETTINGS['pool']))
    if not accepted:
        raise RuntimeError('Expected the explicitly allocated 48GiB GPUs: '+str(devices))
    return devices


def model_record():
    import torch
    record = torch.load(CHECKPOINT, map_location='cpu', weights_only=False, mmap=True)
    cfg = record['config']
    if record.get('update') != 400 or cfg['task'] != 't2v':
        raise ValueError('Evaluate the completed400 T2V checkpoint only')
    if SETTINGS['kind'] == 'mq':
        if cfg['version'] != 'IT7-parallel-FFN-metaquery-research-v1':
            raise ValueError('Wrong MQ checkpoint')
    elif SETTINGS['kind'] == 'gt':
        if cfg['variant_id'] != 'R20GT' or record['revision'] != cfg['revision']:
            raise ValueError('Wrong GT checkpoint')
    else:
        raise ValueError('Unknown completed model')
    return record, cfg


def make_manifest():
    record, cfg = model_record()
    reference = protocol()
    policy = cfg['inference']
    if (policy['steps'], policy['shift'], policy['cfg'], policy['num_frames'],
            policy['height'], policy['width'], policy['sampler'], policy['clamp_first'],
            policy['best_of_n']) != (50, 5.0, 5.0, 81, 480, 832, 'shifted_euler', False, 1):
        raise ValueError('Preserve the original whole-video CFG5 Euler50 protocol')
    if any(policy[k] != reference['sampling'][other] for k, other in
           (('steps', 'steps'), ('shift', 'shift'), ('cfg', 'guidance'))):
        raise ValueError('Sampling differs from the existing ALL600 protocol')
    result = dict(cases=reference['cases'], suite='all600', checkpoint=str(CHECKPOINT),
        checkpoint_step=400, revision=cfg.get('version', cfg.get('revision')),
        mode='normal', task='t2v', fps=16, sampling=policy,
        evaluation=dict(reference['evaluation'], joint_threshold=4),
        scope=SETTINGS['name']+' original-caption T2V; official ALL600/HARD180',
        source_protocol=str(REFERENCE/'protocol.json'), source_cache=str(CACHE),
        training_experiment=SETTINGS['training_experiment'],
        model=dict(name=SETTINGS['name'], source=str(SOURCE),
                   base_checkpoint=cfg['paths']['wan_checkpoint']),
        generation_prompts='original_videophy2_caption',
        scoring_prompts='original_videophy2_caption',
        time_conditioning='unchanged cached latent times; MP4 export at16fps',
        noise_policy='unchanged persisted 42+case.index FP32 noise',
        hard180_policy='official subset of ALL600, no additional generation')
    del record
    return result


def load_model(cfg, record):
    import torch
    if SETTINGS['kind'] == 'mq':
        from analysis.r20it7_parallel_ffn_20261125.factory import build_model, restore_model
        model = build_model(cfg, device='cpu')
        restore_model(model, cfg, record)
        # Keep frozen Qwen off GPU during full-video denoising. It is used
        # unchanged once per condition, then returned to CPU before attention.
        backbone = model.metaquery.backbone
        model.metaquery.backbone = torch.nn.Identity()
        model.to('cuda')
        model.metaquery.backbone = backbone
        original_prepare = model.prepare_content

        def prepare(*args, **kwargs):
            use_qwen = kwargs.get('prefix_ids') is not None
            if use_qwen:
                backbone.to('cuda')
            try:
                return original_prepare(*args, **kwargs)
            finally:
                if use_qwen:
                    backbone.to('cpu')
                    torch.cuda.empty_cache()
        model.prepare_content = prepare
    else:
        sys.path.insert(0, str(SOURCE))
        import bootstrap
        from physical_content.model import PhysicalModel
        model = PhysicalModel(cfg)
        if record['physical_source_layers'] != list(model.injection_layers):
            raise ValueError('GT depth initialization identity differs')
        parameters, buffers = dict(model.named_parameters()), dict(model.named_buffers())
        if set(record['model']) != set(model.learned_names):
            raise ValueError('GT learned ownership differs')
        with torch.no_grad():
            for name, value in record['model'].items():
                if parameters[name].shape != value.shape:
                    raise ValueError('GT learned tensor shape differs: '+name)
                parameters[name].copy_(value)
            for name, value in record['constants'].items():
                buffers[name].copy_(value)
    return model.eval().requires_grad_(False)


def gt_sample(model, inputs, policy, case_id):
    import torch
    positive, groups = model.prepare_content(inputs['evidence'], inputs['text'])
    negative, null_groups = model.prepare_content(inputs['null_evidence'], inputs['null_text'])
    x = inputs['noise'].clone()
    grid = torch.linspace(1, 0, policy['steps']+1, device=x.device)
    grid = policy['shift']*grid/(1+(policy['shift']-1)*grid)
    for index in range(policy['steps']):
        pos, _ = model.velocity(x, None, inputs['text'], grid[index], positive,
                                groups, inputs['video_times'], physical_mode='normal')
        neg, _ = model.velocity(x, None, inputs['null_text'], grid[index], negative,
                                null_groups, inputs['video_times'], physical_mode='normal')
        x = x+(grid[index+1]-grid[index])*(neg+policy['cfg']*(pos-neg))
        if (index+1) % 10 == 0:
            print(json.dumps(dict(case=case_id, sampling_step=index+1)), flush=True)
    return x


def generate(shard, count):
    import torch
    allocated_devices(1)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    record, cfg = model_record()
    model = load_model(cfg, record)
    del record
    from physgen_native.decoder import VideoDecoder
    from experiments.physical_content_r20i7.infer import write_video
    decoder = VideoDecoder(cfg).eval()
    if SETTINGS['kind'] == 'mq':
        from analysis.r20it7_parallel_ffn_20261125.factory import PrefixTokenizer
        from analysis.r20it7_parallel_ffn_20261125.sampling import sample
        prefixes = PrefixTokenizer(cfg['paths']['qwen_checkpoint'])
    plan = read(OUTPUT/'manifest.json')
    selected = [case for i, case in enumerate(plan['cases']) if i % count == shard]
    for index, case in enumerate(selected):
        video = OUTPUT/'cases'/case['id']/'planned.mp4'
        metadata = video.with_suffix('.json')
        identity = dict(checkpoint=str(CHECKPOINT), revision=plan['revision'],
            case=case['id'], caption=case['caption'], mode='normal',
            sampling=plan['sampling'], fps=16, seed=42+case['index'])
        if video.is_file() and metadata.is_file():
            old = read(metadata)
            if any(old.get(key) != value for key, value in identity.items()):
                raise ValueError('Existing video identity differs: '+case['id'])
            continue
        if any(video.with_suffix('.'+task+'.json').exists() for task in ('sa', 'pc')):
            raise ValueError('Preserve every scored video')
        started = time.monotonic()
        inputs = load_case(case)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            if SETTINGS['kind'] == 'mq':
                latent = sample(model, inputs['noise'], inputs['evidence'], inputs['null_evidence'],
                    inputs['text'], inputs['null_text'], plan['sampling'],
                    video_times=inputs['video_times'], prefixes=prefixes,
                    progress=lambda step: print(json.dumps(dict(case=case['id'], sampling_step=step)), flush=True))
            else:
                latent = gt_sample(model, inputs, plan['sampling'], case['id'])
            decoded = decoder(latent)
        if tuple(decoded.shape) != (81, 3, 480, 832):
            raise ValueError('Wrong decoded ALL600 geometry')
        rgb = ((decoded.permute(0, 2, 3, 1).clamp(-1, 1)+1)*127.5).round().byte().cpu().numpy()
        video.parent.mkdir(parents=True, exist_ok=True)
        write_video(rgb, video, 16)
        save(metadata, dict(identity, seconds=time.monotonic()-started))
        print(json.dumps(dict(kind='video_complete', case=case['id'], shard=shard,
            completed=index+1, total=len(selected), seconds=time.monotonic()-started,
            peak_gib=torch.cuda.max_memory_allocated()/2**30)), flush=True)
        del inputs, latent, decoded, rgb


def score(shard, count):
    allocated_devices(1)
    plan = read(OUTPUT/'manifest.json')
    selected = [case for i, case in enumerate(plan['cases']) if i % count == shard]
    directory = OUTPUT/'scoring_shards'/str(shard)
    directory.mkdir(parents=True, exist_ok=True)
    link = directory/'cases'
    if not link.exists():
        link.symlink_to(OUTPUT/'cases', target_is_directory=True)
    save(directory/'manifest.json', dict(plan, cases=selected))
    def module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        value = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(value)
        return value
    evaluator = module('t2v600_autoeval', BASE/'tools/evaluate_videophy2.py')
    official = module('t2v600_parser', REFERENCE/'common.py')
    evaluator.parse_score = official.physvid_score
    sys.argv = ['evaluate_videophy2.py', str(directory)]
    evaluator.main()


def launch(stage, devices):
    from experiments.physical_content_r20i7.evaluate_run import scoring_environment
    python, environment = scoring_environment() if stage == 'score' else (sys.executable, os.environ.copy())
    job = OUTPUT/'jobs'/os.environ.get('DET_EXPERIMENT_ID', 'local')
    job.mkdir(parents=True, exist_ok=True)
    children, logs = [], []
    try:
        for shard, device in enumerate(devices):
            env = dict(environment, CUDA_VISIBLE_DEVICES=device['uuid'],
                       PHYS_EVAL_WORKER=f'{stage}_{shard}')
            log = (job/f'{stage}_{shard}.log').open('a')
            logs.append(log)
            children.append(subprocess.Popen([python, '-I' if stage == 'score' else '-B',
                '-u', str(Path(__file__).resolve()), '--stage', stage,
                '--shard', str(shard), '--count', str(len(devices))],
                cwd=BASE, env=env, stdout=log, stderr=subprocess.STDOUT))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['run', 'generate', 'score', 'preflight'], default='run')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--count', type=int, default=1)
    args = parser.parse_args()
    if args.stage == 'generate':
        return generate(args.shard, args.count)
    if args.stage == 'score':
        return score(args.shard, args.count)
    plan = make_manifest()
    if args.stage == 'preflight':
        for case in plan['cases']:
            if not all((CACHE/case['id']/name).is_file() for name in
                       ('conditions.pt', 'noise.pt', 'positive.pt', 'negative.pt', 'ready.json')):
                raise ValueError('Missing existing ALL600 cache: '+case['id'])
        print(json.dumps(dict(status='passed', name=SETTINGS['name'], cases=600,
            hard=180, checkpoint=str(CHECKPOINT), prompt='original', training=False)))
        return
    devices = allocated_devices(SETTINGS['workers'])
    target = OUTPUT/'manifest.json'
    if target.exists() and read(target) != plan:
        raise ValueError('Existing manifest belongs to a different evaluation')
    save(target, plan)
    job = OUTPUT/'jobs'/os.environ.get('DET_EXPERIMENT_ID', 'local')
    for stage in ('generate', 'score'):
        save(job/'status.json', dict(stage=stage, status='running'))
        launch(stage, devices)
    rows = [row for shard in range(len(devices))
            for row in read(OUTPUT/'scoring_shards'/str(shard)/'scores.json')['cases']]
    index = {row['id']: row for row in rows}
    if len(rows) != 600 or len(index) != 600 or set(index) != {c['id'] for c in plan['cases']}:
        raise ValueError('Expected all600 unique scored cases')
    rows = [dict(index[case['id']], is_hard=case['is_hard'], source_case=case['source_id'])
            for case in plan['cases']]
    hard = [row for row in rows if str(row['is_hard']) == '1']
    if len(hard) != 180:
        raise ValueError('Expected official HARD180 subset')
    result = dict(summary=aggregate(rows), hard=aggregate(hard), cases=rows,
        checkpoint=plan['checkpoint'], revision=plan['revision'], model=plan['model'],
        suite='all600', definitions=dict(sa='SA>=4', pc='PC>=4', joint='SA>=4 and PC>=4'))
    save(OUTPUT/'scores.json', result)
    save(OUTPUT/'hard180_scores.json', dict(summary=result['hard'], cases=hard,
        source=str(OUTPUT/'scores.json'), additional_videos_generated=0))
    save(job/'status.json', dict(status='completed', cases=600, hard=180))
    print(json.dumps(dict(summary=result['summary'], hard=result['hard'])), flush=True)


if __name__ == '__main__':
    main()
