"""Native/process candidate training; no scheduler operations in this entry."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import types

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJECT = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0] = [str(HERE), str(ROOT)]
from analysis.r20it7_2_native_process_20261125.native_process_model import NativeProcessWan
from analysis.r20it7_2_native_process_20261125.session import TrainingSession
from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
from experiments.physical_content_r20i7.evaluation_inputs import protocol
from experiments.physical_content_r20i7.runtime import gpu_guard


def validate(cfg):
    t = cfg['train']
    if (cfg['version'] != NativeProcessWan.schema or cfg['task'] != 't2v'
            or t['max_updates'] != 400 or t['gradient_accumulation'] != 4 or t['unique_samples'] != 1600
            or t['interface_updates'] != 0 or t['phase_boundary'] != 200
            or t['joint_adaptation_from_update'] != 1):
        raise ValueError('This candidate is original1600 / batch4 / 200+200 updates')
    # A submitted source snapshot contains code, not the historical run tree.
    # This is a fixed data/protocol reference, never a mutable candidate file.
    original = PROJECT/'experiments/physical_content_r20i7/runs/fresh400_1600_blk96_20261124T114241Z/config.json'
    reference = json.loads(original.read_text())
    if json.loads(Path(t['sample_sequence']).read_text())['ids'] != json.loads(Path(reference['train']['sample_sequence']).read_text())['ids']:
        raise ValueError('The original 1600 sample identities and order must not change')
    if cfg['loss']['generation'] != {'tail_weight': .2, 'tail_fraction': .25, 'fine_tail': True}:
        raise ValueError('The executed generation loss must match its config')
    p=cfg['loss']['process']
    if (p['normalization'] != 'analytic_sigma_squared_limit' or p['target'] != 'complete_ordered_latent_patches'
            or p['patch'] != 2 or p['lags'] != [1,4,8] or p['patches_per_time'] != 6 or not 0<p['weight']<1):
        raise ValueError('Process config must match the implemented full-state objective')
    if cfg['base'] != {'video_lora_rank': 32, 'video_lora_alpha': 32, 'freeze_text_qkvo': False}:
        raise ValueError('Native text AND video adapters must be trainable')
    if t['condition_probabilities'] != {'joint':.95,'joint_null':.05} or t['task_probabilities'] != {'uniform':1.0}:
        raise ValueError('Use ordinary whole-video FM and both two-pass CFG arms')
    if cfg['paths']['interface_output'] != reference['paths']['interface_output']:
        raise ValueError('Use the original1600 source normalization')
    if tuple(cfg['model']['injection_layers']) != (0, 7, 14, 21, 28):
        raise ValueError('Use the five actual native depths')
    if cfg['inference'] != reference['inference']:
        raise ValueError('Use the existing IT6 two-pass CFG comparison protocol')
    _, cases = protocol('videophy60')
    canonical = Path(cases[0]['prepared_inputs'])/'conditions.pt'
    if Path(cfg['paths']['unconditional_text_cache']).resolve()!=canonical.resolve():
        raise ValueError('Train and evaluate with the same existing empty-text encoding')


def load_null_text(cfg, device='cpu'):
    cached = torch.load(cfg['paths']['unconditional_text_cache'], map_location='cpu', weights_only=True, mmap=True)
    text = cached['null_text'].detach().float()
    if text.ndim!=3 or text.shape[0]!=1 or text.shape[1]!=1 or not bool(torch.isfinite(text).all()):
        raise ValueError('Use the existing native empty-prompt encoding')
    return text.to(device)


def build_model(cfg, device='cuda'):
    if 'wan' not in sys.modules:
        package = types.ModuleType('wan')
        package.__path__ = [str(Path(cfg['paths']['wan_code'])/'wan')]
        sys.modules['wan'] = package
    from physgen_native.generator import load_wan
    native = load_wan(cfg, device)
    normalization = torch.load(cfg['paths']['interface_output'], map_location='cpu', weights_only=True)
    m = cfg['model']
    return NativeProcessWan(native, normalization, source_width=m['qwen_width'],
        sites=m['injection_layers'], checkpointing=cfg['train']['gradient_checkpointing'],
        rank=cfg['base']['video_lora_rank']).to(device)


def save(session, run):
    final = session.completed==session.cfg['train']['max_updates']
    target = run/f'step{session.completed:04d}.pt'
    if final and target.exists():
        # Do not replace latest.pt while leaving an older step0400.pt for the
        # evaluation driver. A completed run is resumed without saving again.
        raise FileExistsError('A final checkpoint already exists; do not retrain into this run')
    temporary = run/'checkpoint.tmp.pt'
    torch.save(session.record(), temporary)
    os.replace(temporary, run/'latest.pt')
    if final:
        os.link(run/'latest.pt', target)


def validate_resume_path(run, resume):
    latest = run/'latest.pt'
    if latest.exists() and resume is None:
        raise FileExistsError('Existing progress requires explicit resume')
    if latest.exists() and not os.path.samefile(latest, resume):
        raise ValueError('Resume this run from its latest checkpoint, not an earlier or different run')


def reconcile_log(run, completed):
    """Keep the active log aligned with restored progress; retain the old log.

    A preemption can leave logged updates newer than the last saved optimizer
    state. They must not be counted a second time after replaying those updates.
    """
    log = run/'train.jsonl'
    if not log.exists():
        return None
    lines, kept = log.read_text().splitlines(keepends=True), []
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index!=len(lines)-1 or line.endswith('\n'):
                raise
            continue  # Interrupted final write remains in the archived log.
        if row['update']<=completed:
            kept.append(line if line.endswith('\n') else line+'\n')
    if ''.join(kept)==''.join(lines):
        return None
    archive = run/f'train.before_resume_u{completed}_{time.time_ns()}.jsonl'
    temporary = run/'train.resume.tmp.jsonl'
    temporary.write_text(''.join(kept))
    os.link(log, archive)
    os.replace(temporary, log)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE/'candidate.json')
    parser.add_argument('--describe', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    validate(cfg)
    if args.describe:
        print(json.dumps(dict(schema=cfg['version'], submission_hold=cfg['submission_hold'],
            updates=400, samples=1600, effective_batch=4, stages=[200,200],native_and_source_joint_from_step=1,
            loss=cfg['loss'], condition_probabilities=cfg['train']['condition_probabilities'], training_started=False)))
        return
    if cfg.get('submission_hold', True) or cfg.get('status') != 'ready_for_training':
        raise RuntimeError('Candidate is not released for formal training')
    gpu = gpu_guard()
    torch.set_num_threads(4)
    seed = cfg['train']['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    run = Path(cfg['paths']['run_dir'])
    validate_resume_path(run, args.resume)
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=cfg:
        raise ValueError('Run directory belongs to a different experiment')
    model = build_model(cfg)
    null_text = load_null_text(cfg)
    session = TrainingSession(model, cfg, TrainingData(cfg), CachedReasoning(cfg), null_text)
    if args.resume:
        record = torch.load(args.resume, map_location='cpu', weights_only=False, mmap=True)
        session.restore(record)
        del record
        reconcile_log(run, session.completed)
    run.mkdir(parents=True, exist_ok=True)
    (run/'config.json').write_text(json.dumps(cfg, ensure_ascii=False, indent=2)+'\n')
    maximum = cfg['train']['max_updates']
    print(f'IT7.2 native/process candidate: {gpu} {session.completed}/{maximum}', flush=True)
    while session.completed<maximum:
        start = time.monotonic()
        row = session.step()
        row.update(seconds=time.monotonic()-start, peak_gib=torch.cuda.max_memory_allocated()/2**30)
        with (run/'train.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        update = session.completed
        boundary = cfg['train']['phase_boundary']
        if update%10==0 or update in (1, boundary, boundary+1, maximum):
            count = int(20*update/maximum)
            bar = '█'*count+'·'*(20-count)
            print(f'[{bar}] {update}/{maximum} ({100*update/maximum:.1f}%) '
                  f'FM={row["fm"]:.4f} tail={row["tail"]:.4f} '
                  f'process={row["weighted_process"]:.4f} total={row["total"]:.4f}', flush=True)
        if update%cfg['train']['save_every']==0 or update in (boundary, maximum):
            save(session, run)
    if not (run/f'step{maximum:04d}.pt').exists():
        save(session, run)
    (run/'status.json').write_text(json.dumps(dict(status='complete', update=session.completed, cursor=session.cursor)))


if __name__ == '__main__':
    main()
