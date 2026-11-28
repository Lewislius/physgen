"""R20IT7 candidate training entry. No scheduler or job submission side effects."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
PROJECT = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0] = [str(ROOT),str(PROJECT)]
from experiments.physical_content_r20i7.physical_content.data import TrainingData,CachedReasoning
from experiments.physical_content_r20i7.physical_content.model import PhysicalModel
from experiments.physical_content_r20i7.physical_content.training import TrainingSession,schedules
from experiments.physical_content_r20i7.runtime import gpu_guard


def save(session, run):
    temporary = run/'checkpoint.tmp.pt'
    torch.save(session.record(),temporary)
    os.replace(temporary,run/'latest.pt')
    if session.completed == session.cfg['train']['max_updates']:
        target = run/f'step{session.completed:04d}.pt'
        if not target.exists():
            os.link(run/'latest.pt',target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--describe',action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    arms,tasks = schedules(cfg['train'])
    if args.describe:
        print(json.dumps(dict(version=cfg['version'],submission_hold=cfg['submission_hold'],
            updates=cfg['train']['max_updates'],physical_updates=cfg['train']['interface_updates'],
            samples=len(arms),text_only=arms.count('text_only'),training_tasks=sorted(set(tasks)),
            loss_terms=['FM','tail','executed_source_cycle'],training_submitted=False),ensure_ascii=False))
        return
    if cfg.get('submission_hold',True) or cfg['status'] != 'ready_for_training':
        raise RuntimeError('IT7 remains a held candidate; full-size training is not authorized here')
    gpu = gpu_guard()
    torch.set_num_threads(4)
    seed = cfg['train']['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    run = Path(cfg['paths']['run_dir'])
    if (run/'latest.pt').exists() and args.resume is None:
        raise FileExistsError('Existing IT7 progress requires explicit resume')
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text()) != cfg:
        raise ValueError('Run directory belongs to a different configuration')
    data = TrainingData(cfg)
    model = PhysicalModel(cfg).train()
    session = TrainingSession(model,data,CachedReasoning(cfg))
    if args.resume:
        record = torch.load(args.resume,map_location='cpu',weights_only=False,mmap=True)
        session.restore(record)
        del record
    run.mkdir(parents=True,exist_ok=True)
    (run/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')
    maximum = cfg['train']['max_updates']
    print(f'R20IT7 {gpu} {session.completed}/{maximum}',flush=True)
    while session.completed < maximum:
        started = time.monotonic()
        row = session.step()
        row['seconds'] = time.monotonic()-started
        row['peak_gib'] = torch.cuda.max_memory_allocated()/2**30
        with (run/'train.jsonl').open('a') as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        update = session.completed
        boundary = cfg['train']['interface_updates']
        if update%10 == 0 or update in (1,boundary,boundary+1,maximum):
            done = int(20*update/maximum)
            bar = '█'*done+'·'*(20-done)
            print(f'[{bar}] {update}/{maximum} ({100*update/maximum:.1f}%) '
                  f'{row["phase"]} FM={row["fm"]:.4f} tail={row["tail"]:.4f} '
                  f'read={row["weighted_source_cycle"]:.4f} '
                  f'total={row["total"]:.4f}',flush=True)
        if update%cfg['train']['save_every'] == 0 or update in (boundary,maximum):
            save(session,run)
        (run/'status.json').write_text(json.dumps(dict(
            status='complete' if update == maximum else 'training',update=update,cursor=session.cursor)))
    if not (run/f'step{maximum:04d}.pt').exists():
        save(session,run)
    # Also finish the status record when resuming an already saved final update
    # after a previous process stopped between checkpoint and status writes.
    (run/'status.json').write_text(json.dumps(dict(status='complete',
        update=session.completed,cursor=session.cursor)))


if __name__ == '__main__':
    main()
