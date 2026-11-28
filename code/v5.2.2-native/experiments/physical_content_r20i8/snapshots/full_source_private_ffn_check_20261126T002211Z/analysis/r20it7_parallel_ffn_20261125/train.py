"""Held 400-update training entry; no allocation or submission side effects."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from analysis.r20it7_parallel_ffn_20261125.factory import build_model, PrefixTokenizer, validate_config
from analysis.r20it7_parallel_ffn_20261125.session import TrainingSession, condition_schedule
from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
from experiments.physical_content_r20i7.runtime import gpu_guard


def save(session, run):
    temporary = run/'checkpoint.partial.pt'
    torch.save(session.record(), temporary)
    os.replace(temporary, run/'latest.pt')
    if session.completed in (session.cfg['train']['phase_boundary'], session.cfg['train']['max_updates']):
        target = run/f'step{session.completed:04d}.pt'
        if target.exists():
            raise FileExistsError('A completed checkpoint must never silently retain older weights')
        os.link(run/'latest.pt', target)


def reconcile_log(run, update):
    path = run/'train.jsonl'
    if not path.exists():
        return
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if any(row['update'] > update for row in rows):
        archive = run/f'train_before_resume_{time.time_ns()}.jsonl'
        path.replace(archive)
        with path.open('w') as stream:
            for row in rows:
                if row['update'] <= update:
                    stream.write(json.dumps(row, ensure_ascii=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'candidate.json')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    arms = condition_schedule(cfg['train'])
    if args.describe:
        print(json.dumps(dict(schema=cfg['version'], submission_hold=cfg['submission_hold'],
            original_samples=len(arms), joint=arms.count('joint'), joint_null=arms.count('joint_null'),
            updates=400, phases=[200,200], all_modules_joint_from_update=1,
            loss_families=['FM/tail','observed_state_process'], formal_training_started=False)))
        return
    if cfg.get('submission_hold', True) or cfg.get('status') != 'ready_for_training':
        raise RuntimeError('Formal training remains held pending real-model design/integration review')
    gpu = gpu_guard()
    torch.set_num_threads(4)
    seed = cfg['train']['seed']
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed); random.seed(seed)
    run = Path(cfg['paths']['run_dir'])
    if (run/'latest.pt').exists() and args.resume is None:
        raise FileExistsError('Existing progress requires explicit same-run resume')
    if args.resume is not None and args.resume.resolve() != (run/'latest.pt').resolve():
        raise ValueError('Resume must use this run latest checkpoint')
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text()) != cfg:
        raise ValueError('Do not overwrite a different run configuration')
    data, evidence = TrainingData(cfg), CachedReasoning(cfg)
    model = build_model(cfg)
    cache = torch.load(cfg['paths']['unconditional_text_cache'], map_location='cpu',
                       weights_only=True, mmap=True)
    null_text = cache['null_text'].float().to('cuda')
    del cache
    session = TrainingSession(model, cfg, data, evidence,
        PrefixTokenizer(cfg['paths']['qwen_checkpoint']), null_text)
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False, mmap=True)
        session.restore(saved)
        del saved
        reconcile_log(run, session.completed)
    run.mkdir(parents=True, exist_ok=True)
    (run/'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2)+'\n')
    maximum = cfg['train']['max_updates']
    print(f'IT7 query/physical FFN {gpu}: {session.completed}/{maximum}', flush=True)
    while session.completed < maximum:
        began = time.monotonic()
        row = session.step()
        row.update(seconds=time.monotonic()-began, peak_gib=torch.cuda.max_memory_allocated()/2**30)
        with (run/'train.jsonl').open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        update = session.completed
        if update % 10 == 0 or update in (1,200,201,400):
            count = int(20*update/maximum)
            print(f'[{"█"*count+"·"*(20-count)}] {update}/{maximum} ({100*update/maximum:.1f}%) '
                  f'FM={row["fm"]:.4f} tail={row["tail"]:.4f} '
                  f'process={row["weighted_process"]:.4f} total={row["total"]:.4f}', flush=True)
        if update % cfg['train']['save_every'] == 0 or update in (200,400):
            save(session, run)
        (run/'status.json').write_text(json.dumps(dict(update=update, cursor=session.cursor,
            status='complete' if update == maximum else 'training', goal_achieved=False)))
    final = run/f'step{maximum:04d}.pt'
    if not final.exists():
        os.link(run/'latest.pt', final)
    if not os.path.samefile(run/'latest.pt', final):
        raise ValueError('Final checkpoint and latest do not refer to the same completed weights')
    (run/'status.json').write_text(json.dumps(dict(update=session.completed, cursor=session.cursor,
        status='complete', goal_achieved=False)))


if __name__ == '__main__':
    main()
