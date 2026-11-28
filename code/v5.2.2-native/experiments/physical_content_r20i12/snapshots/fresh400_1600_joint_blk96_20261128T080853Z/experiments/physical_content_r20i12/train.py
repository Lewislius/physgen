"""Official-fresh400, save100 and live-RAM quality previews without RNG drift."""
import argparse
import gc
import json
import os
from pathlib import Path
import random
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import torch

from experiments.physical_content_r20i12.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i12.physical_content.caption_views import NativeCaptionViews
from experiments.physical_content_r20i12.runtime import TrainingSession
from experiments.physical_content_r20i12.quality_preview import write_live_preview
from experiments.physical_content_r20i11.train import save
from experiments.physical_content_r20i9_2.physical_content.training_utils import reconcile_log
from experiments.physical_content_r20i7.physical_content.data import CachedReasoning
from experiments.physical_content_r20i7.infer import save_json
from tools.blk_devices import require_training_device


def run_training(cfg, *, resume=None, then_evaluate=False):
    # The checked runner calls this in the same interpreter after discarding
    # validation objects. Foundations and optimizer are always built afresh;
    # only Python imports are reused, not validation tensors or learned state.
    validate_config(cfg)
    if cfg['submission_hold'] or cfg['status'] != 'ready_for_training':
        raise RuntimeError('Finalize the candidate before formal training')
    eid = os.environ.get('DET_EXPERIMENT_ID', 'local')
    require_training_device(Path(cfg['paths']['experiment_dir'])/'reports/gpu_allocations'/f'{eid}.json')
    torch.set_num_threads(4)
    torch.manual_seed(cfg['train']['seed'])
    torch.cuda.manual_seed_all(cfg['train']['seed'])
    random.seed(cfg['train']['seed'])
    run = Path(cfg['paths']['run_dir'])
    if (run/'latest.pt').exists() and resume is None:
        raise FileExistsError('Recover this exact run explicitly')
    if resume is not None and resume.resolve() != (run/'latest.pt').resolve():
        raise ValueError('Never resume another experiment')
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text()) != cfg:
        raise ValueError('The saved run recipe changed')
    # Verify the already prepared caption plan before expensive foundation I/O.
    data, evidence = NativeCaptionViews(cfg), CachedReasoning(cfg)
    model, tokenizer = build_runtime(cfg)
    null_text = torch.load(cfg['paths']['unconditional_text_cache'],
                          map_location='cpu', weights_only=True)['null_text'].float().to('cuda')
    session = TrainingSession(model, cfg['train'], cfg['loss'], data, evidence, tokenizer, null_text)
    if resume is not None:
        record = torch.load(resume, map_location='cpu', weights_only=True, mmap=True)
        session.restore(record)
        del record
        milestone = run/f'step{session.completed:04d}.pt'
        if not milestone.exists():
            os.link(run/'latest.pt', milestone)
    run.mkdir(parents=True, exist_ok=True)
    reconcile_log(run, session.completed)
    save_json(run/'config.json', cfg)
    attempt = f'{eid}_{uuid.uuid4().hex[:12]}'
    while session.completed < cfg['train']['max_updates']:
        began = time.monotonic()
        row = session.step()
        row.update(seconds=time.monotonic()-began,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30)
        with (run/'train.jsonl').open('a') as stream:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
        if row['update'] == 1 or row['update'] % 10 == 0:
            print(f'IT12 {row["update"]}/400 FM={row["fm"]:.5f} '
                  f'tail={row["tail"]:.5f} process={row["process"]:.5f} total={row["total"]:.5f}', flush=True)
        if session.completed % cfg['train']['save_every'] == 0:
            save(session, run)
        save_json(run/'status.json', dict(update=session.completed, cursor=session.cursor,
            status='complete' if session.completed == 400 else 'training', goal_achieved=False))
        if session.completed in cfg['quality_preview']['live_updates']:
            write_live_preview(model, tokenizer, cfg, session.completed,
                run/'evaluation/live_previews'/attempt/f'update{session.completed:04d}',
                scope='predeclared actual training preview; not a checkpoint selection')
    if then_evaluate:
        # Adam and gradients are no longer needed. Keep the exact just-saved
        # model in RAM instead of repeatedly loading both foundations per stage.
        session.optimizer.zero_grad(set_to_none=True)
        del session, data, evidence, null_text
        for parameter in model.parameters():
            parameter.grad = None
        model.eval().requires_grad_(False)
        gc.collect()
        torch.cuda.empty_cache()
        from experiments.physical_content_r20i12.evaluate_run import evaluate
        evaluate(run/'step0400.pt', run/'evaluation', model=model, tokenizer=tokenizer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--then-evaluate', action='store_true')
    args = parser.parse_args()
    run_training(json.loads(args.config.read_text()), resume=args.resume,
                 then_evaluate=args.then_evaluate)


if __name__ == '__main__':
    main()
