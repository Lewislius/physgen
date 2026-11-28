"""4-GPU launcher: prepare -> generate -> ProPhy VideoPhy2 evaluation.

Each of the four shards gets one GPU via CUDA_VISIBLE_DEVICES. The preparation
and generation waves run in parallel; the final evaluation runs on the first
GPU after all 600 videos are present.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import plan, save

EVAL_PYTHON = '/home/liuzhirui/miniconda3/envs/physvid/bin/python'


def evaluator_environment():
    environment = dict(os.environ)
    for name in tuple(environment):
        if name.startswith(('PYTHON', 'CONDA')) or name == 'VIRTUAL_ENV':
            environment.pop(name)
    prefix = '/home/liuzhirui/miniconda3/envs/physvid'
    for name in ('PATH', 'LD_LIBRARY_PATH'):
        environment[name] = ':'.join(
            part for part in environment.get(name, '').split(':')
            if part and '/envs/' not in part)
    environment['PATH'] = prefix + '/bin:' + environment['PATH']
    environment['CONDA_PREFIX'] = prefix
    return environment


def visible_gpus():
    value = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    ids = [part.strip() for part in value.split(',') if part.strip()]
    if not ids:
        import torch
        ids = [str(index) for index in range(torch.cuda.device_count())]
    return ids


def check_ada_allocation(job, count):
    import torch

    visible = torch.cuda.device_count()
    devices = [torch.cuda.get_device_properties(index) for index in range(visible)]
    save(job/'allocation.json', dict(resource_pool='ada-48g', devices=[
        dict(name=gpu.name, uuid=str(gpu.uuid), memory_bytes=gpu.total_memory,
             capability=[gpu.major, gpu.minor]) for gpu in devices]))
    if (visible != count or len({str(gpu.uuid) for gpu in devices}) != count
            or any((gpu.major, gpu.minor) != (8, 9) or gpu.total_memory < 40 * 2**30
                   for gpu in devices)):
        raise RuntimeError(f'Expected {count} distinct 48 GB Ada GPUs, got {devices}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, default=ROOT / 'protocol.json')
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--skip-prepare', action='store_true',
                        help='reuse a complete cache and start at generation')
    args = parser.parse_args()
    protocol = plan(args.protocol)
    if protocol.get('input_cache') and not args.skip_prepare:
        parser.error('--skip-prepare is required with a shared prepared cache')
    ids = visible_gpus()[:args.shards]
    if len(ids) != args.shards:
        raise SystemExit(f'requires {args.shards} visible GPUs, got {ids}')
    workspace = Path(protocol.get('workspace', ROOT))
    job = workspace / 'jobs' / os.getenv('DET_EXPERIMENT_ID', 'local')
    job.mkdir(parents=True, exist_ok=True)
    gpu_policy = os.getenv('GPU_POLICY', 'amp-48g')
    if protocol.get('require_ada_48g'):
        check_ada_allocation(job, args.shards)
    python = [sys.executable, '-I', '-B', '-u']
    started = time.monotonic()

    def wave(script, stage):
        save(job / 'status.json', dict(
            status=stage, shards=args.shards, gpus=ids,
            protocol=str(args.protocol), experiment_id=os.getenv('DET_EXPERIMENT_ID'),
            seconds=time.monotonic() - started))
        processes = []
        for index, gpu in enumerate(ids):
            environment = dict(os.environ)
            environment['CUDA_VISIBLE_DEVICES'] = gpu
            environment['GPU_POLICY'] = gpu_policy
            log = (job / f'{stage}_shard{index}.log').open('a')
            command = [*python, str(ROOT / script),
                       '--protocol', str(args.protocol),
                       '--shard', str(index), '--shards', str(len(ids))]
            processes.append((index, log,
                              subprocess.Popen(command, stdout=log,
                                               stderr=subprocess.STDOUT,
                                               env=environment)))
        failed = []
        for index, log, process in processes:
            code = process.wait()
            log.close()
            if code:
                failed.append((index, code))
        if failed:
            raise RuntimeError(f'{stage} shard failures: {failed}')

    if not args.skip_prepare:
        wave('prepare.py', 'prepare')
    wave('generate.py', 'generate')
    environment = evaluator_environment()
    environment['CUDA_VISIBLE_DEVICES'] = ids[0]
    environment['GPU_POLICY'] = gpu_policy
    with (job / 'evaluate.log').open('a') as log:
        subprocess.run([EVAL_PYTHON, '-I', '-B', '-u',
                        str(ROOT / 'evaluate.py'),
                        '--protocol', str(args.protocol)],
                       stdout=log, stderr=subprocess.STDOUT,
                       env=environment, check=True)
    save(job / 'status.json', dict(
        status='completed', shards=args.shards, gpus=ids,
        protocol=str(args.protocol), experiment_id=os.getenv('DET_EXPERIMENT_ID'),
        seconds=time.monotonic() - started))


if __name__ == '__main__':
    main()
