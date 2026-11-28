"""Fresh official training and explicit same-run checkpoint recovery."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch
from experiments.physical_content_r20i11.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i11.runtime import TrainingSession
from experiments.physical_content_r20i9_2.physical_content.training_utils import reconcile_log
from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
from experiments.physical_content_r20i7.infer import save_json
from tools.blk_devices import require_training_device


def save(session, run):
    if session.completed % session.train['save_every']:
        raise ValueError('Permanent training checkpoints are saved at100-update boundaries')
    temporary = run/'checkpoint.partial.pt'
    torch.save(session.record(for_immediate_save=True), temporary)
    os.replace(temporary, run/'latest.pt')
    target = run/f'step{session.completed:04d}.pt'
    if target.exists():
        raise FileExistsError('Do not replace a saved training milestone: ' + str(target))
    os.link(run/'latest.pt', target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    if cfg['submission_hold'] or cfg['status'] != 'ready_for_training':
        raise RuntimeError('The design has not passed the necessary implementation checks')
    eid = os.environ.get('DET_EXPERIMENT_ID', 'local')
    require_training_device(Path(cfg['paths']['experiment_dir'])/'reports/gpu_allocations'/f'{eid}.json')
    torch.set_num_threads(4)
    seed = cfg['train']['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    run = Path(cfg['paths']['run_dir'])
    if (run/'latest.pt').exists() and args.resume is None:
        raise FileExistsError('Existing training requires an explicit same-run resume')
    if args.resume is not None and args.resume.resolve() != (run/'latest.pt').resolve():
        raise ValueError('Resume only this exact run, never another model')
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text()) != cfg:
        raise ValueError('Run configuration changed')
    model, tokenizer = build_runtime(cfg)
    data, evidence = TrainingData(cfg), CachedReasoning(cfg)
    null_text = torch.load(cfg['paths']['unconditional_text_cache'],
                          map_location='cpu', weights_only=True)['null_text'].float().to('cuda')
    session = TrainingSession(model, cfg['train'], cfg['loss'], data, evidence, tokenizer, null_text)
    if args.resume is not None:
        record = torch.load(args.resume, map_location='cpu', weights_only=True, mmap=True)
        session.restore(record)
        del record
        milestone = run/f'step{session.completed:04d}.pt'
        if not milestone.exists():
            os.link(run/'latest.pt', milestone)
    run.mkdir(parents=True, exist_ok=True)
    reconcile_log(run, session.completed)
    save_json(run/'config.json', cfg)
    while session.completed < cfg['train']['max_updates']:
        began = time.monotonic()
        row = session.step()
        row.update(seconds=time.monotonic()-began,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30)
        with (run/'train.jsonl').open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        if row['update'] == 1 or row['update'] % 10 == 0:
            print(f'IT11 {row["update"]}/400 FM={row["fm"]:.5f} '
                  f'tail={row["tail"]:.5f} process={row["process"]:.5f} total={row["total"]:.5f}', flush=True)
        if session.completed % cfg['train']['save_every'] == 0:
            save(session, run)
        save_json(run/'status.json', dict(update=session.completed, cursor=session.cursor,
            status='complete' if session.completed == 400 else 'training', goal_achieved=False))


if __name__ == '__main__':
    main()
