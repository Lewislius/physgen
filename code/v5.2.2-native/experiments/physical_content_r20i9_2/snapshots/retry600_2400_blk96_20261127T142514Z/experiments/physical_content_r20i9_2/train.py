"""IT9.2 fresh joint training with 2400 distinct clips and batch four."""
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
sys.path.insert(0,str(ROOT))

from experiments.physical_content_r20i9_2.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i9_2.runtime import TrainingSession
from experiments.physical_content_r20i9_2.physical_content.training_utils import condition_schedule
from experiments.physical_content_r20i9_2.physical_content.training_utils import reconcile_log
from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
from experiments.physical_content_r20i7.runtime import gpu_guard
from experiments.physical_content_r20i7.infer import save_json


def save(session, run):
    temporary = run/'checkpoint.partial.pt'
    torch.save(session.record(for_immediate_save=True),temporary)
    os.replace(temporary,run/'latest.pt')
    link_stage(session, run)


def link_stage(session, run):
    if session.completed in (session.train['phase_boundary'],session.train['max_updates']):
        target = run/f'step{session.completed:04d}.pt'
        if target.exists():
            if not os.path.samefile(run/'latest.pt', target):
                raise FileExistsError(f'Conflicting completed stage at {target}')
            return
        os.link(run/'latest.pt',target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--recovery-save-every',type=int)
    parser.add_argument('--describe',action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate_config(cfg)
    save_every = cfg['train']['save_every'] if args.recovery_save_every is None else args.recovery_save_every
    if save_every < 1:
        parser.error('--recovery-save-every must be positive')
    arms = condition_schedule(cfg['train'])
    if args.describe:
        print(json.dumps(dict(schema=cfg['version'],submission_hold=cfg.get('submission_hold',True),
            original_samples=len(arms),joint=arms.count('joint'),joint_null=arms.count('joint_null'),
            updates=cfg['train']['max_updates'],phases=[cfg['train']['phase_boundary'],
                cfg['train']['max_updates'] - cfg['train']['phase_boundary']],all_modules_joint_from_update=1,
            phys_law_fraction=cfg['train'].get('phys_law_fraction',1.),
            loss_families=['FM/tail','observed_state_process'],formal_training_started=False)))
        return
    if cfg.get('submission_hold',True) or cfg.get('status') != 'ready_for_training':
        raise RuntimeError('No released final design/configuration is declared')
    gpu = gpu_guard()
    torch.set_num_threads(4)
    seed = cfg['train']['seed']
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed)
    run = Path(cfg['paths']['run_dir'])
    if (run/'latest.pt').exists() and args.resume is None:
        raise FileExistsError('Existing training requires explicit same-run resume')
    if args.resume is not None and args.resume.resolve() != (run/'latest.pt').resolve():
        raise ValueError('Resume only this run latest checkpoint')
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text()) != cfg:
        raise ValueError('Preserve the original training configuration')
    model,tokenizer = build_runtime(cfg)
    data,evidence = TrainingData(cfg),CachedReasoning(cfg)
    cache = torch.load(cfg['paths']['unconditional_text_cache'],map_location='cpu',weights_only=True)
    null_text = cache['null_text'].float().to('cuda')
    del cache
    session = TrainingSession(model,cfg['train'],cfg['loss'],data,evidence,tokenizer,null_text)
    if args.resume is not None:
        record = torch.load(args.resume,map_location='cpu',weights_only=True,mmap=True)
        session.restore(record)
        del record
        link_stage(session,run)
    run.mkdir(parents=True,exist_ok=True)
    reconcile_log(run,session.completed)
    started_at = session.completed
    save_json(run/'config.json',cfg)
    maximum = cfg['train']['max_updates']
    print(f'Complete-source physical adaptation {gpu}: {session.completed}/{maximum}',flush=True)
    while session.completed < maximum:
        began = time.monotonic()
        row = session.step()
        row.update(seconds=time.monotonic()-began,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        with (run/'train.jsonl').open('a') as stream:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        update = session.completed
        if update % 10 == 0 or update in (1, cfg['train']['phase_boundary'] + 1):
            count = int(20*update/maximum)
            print(f'[{"█"*count+"·"*(20-count)}] {update}/{maximum} ({100*update/maximum:.1f}%) '
                  f'FM={row["fm"]:.4f} tail={row["tail"]:.4f} '
                  f'process={row["weighted_process"]:.4f} total={row["total"]:.4f}',flush=True)
        if (update == started_at+1 or update % save_every == 0
                or (update <= 60 and update % 10 == 0) or update in (cfg['train']['phase_boundary'], maximum)):
            save(session,run)
        save_json(run/'status.json',dict(update=update,cursor=session.cursor,
            status='complete' if update == maximum else 'training',goal_achieved=False))
    final = run/f'step{maximum:04d}.pt'
    if not final.exists():
        os.link(run/'latest.pt',final)
    if not os.path.samefile(run/'latest.pt',final):
        raise ValueError('Latest and final do not refer to the same completed model')
    save_json(run/'status.json',dict(update=session.completed,cursor=session.cursor,
        status='complete',goal_achieved=False))


if __name__ == '__main__':
    main()
