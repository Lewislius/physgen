"""Run the full-size check, fresh training and matched 40/60/16 evaluations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import UUID

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def execution_plan(config, cfg, resume=None):
    preparation=[sys.executable,'-B','-u',str(HERE/'prepare_inference_knowledge.py'),'--config',str(config)]
    training = [sys.executable,'-B','-u',str(HERE/'train.py'),'--config',str(config),
                '--recovery-save-every','25']
    if resume is not None:
        training += ['--resume',str(resume)]
    evaluation = [sys.executable,'-B','-u',str(HERE/'evaluate_run.py'),
        '--checkpoint',str(Path(cfg['paths']['run_dir'])/f"step{cfg['train']['max_updates']:04d}.pt"),
        '--output',str(Path(cfg['paths']['run_dir'])/'evaluation')]
    return preparation,training,evaluation


def allocated_gpu(cfg):
    # A short-lived worker owns the CUDA context used for allocation checks.
    sys.path.insert(0, str(ROOT))
    from experiments.physical_content_r20i7.runtime import gpu_guard
    import torch
    experiment = os.environ.get('DET_EXPERIMENT_ID', '')
    if experiment.isdecimal() and torch.cuda.device_count()==1:
        actual=torch.cuda.get_device_name(0)
        raw=torch.cuda.get_device_properties(0).uuid
        try:
            device_uuid=str(UUID(bytes=raw) if isinstance(raw,bytes) else UUID(str(raw).lower().removeprefix('gpu-')))
        except (TypeError,ValueError):
            listing=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True)
            device_uuid=str(UUID(listing.strip().lower().removeprefix('gpu-')))
        excluded=os.environ.get('PHYS_GEN_EXCLUDED_GPU_UUID','').strip().lower().removeprefix('gpu-')
        interrupted_card=bool(excluded and device_uuid==excluded)
        allocation_dir=Path(cfg['paths']['run_dir']).parent.parent/'reports/gpu_allocations'
        allocation_dir.mkdir(parents=True,exist_ok=True)
        marker=allocation_dir/(experiment+'.json')
        temporary=marker.with_suffix('.partial')
        temporary.write_text(json.dumps({'experiment_id':int(experiment),'gpu':actual,
            'gpu_uuid':device_uuid,'excluded_device':interrupted_card,
            'wrong_h100':'H100' in actual.upper(),'model_loaded':False})+'\n')
        temporary.replace(marker)
        if 'H100' in actual.upper() or interrupted_card:
            return None
    return gpu_guard()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--describe',action='store_true')
    parser.add_argument('--allocation-probe',action='store_true',help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.allocation_probe:
        print(json.dumps(allocated_gpu(cfg)),flush=True)
        return
    run=Path(cfg['paths']['run_dir'])
    latest=run/'latest.pt'
    resume=args.resume if args.resume is not None else (latest if latest.is_file() else None)
    preparation,training,evaluation = execution_plan(args.config.resolve(),cfg,resume)
    if args.describe:
        print(json.dumps(dict(submission_hold=cfg.get('submission_hold',True),
            required_full_size_report=cfg.get('validation',{}).get('required_full_size_report'),
            preparation=preparation,training=training,evaluation=evaluation,formal_training_started=False)))
        return
    probe=subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),'--config',
                          str(args.config.resolve()),'--allocation-probe'],cwd=ROOT,
                         check=True,stdout=subprocess.PIPE,text=True)
    gpu=json.loads(probe.stdout)
    if gpu is None:
        print('Excluded allocation released before loading models; actual device recorded.',flush=True)
        return
    print(f'IT9.2 allocated {gpu}', flush=True)
    subprocess.run(preparation,cwd=ROOT,check=True)
    report=Path(cfg['validation']['required_full_size_report'])
    if not report.is_file():
        subprocess.run([sys.executable,'-B','-u',str(HERE/'check_full_model.py'),
            '--config',str(args.config.resolve()),'--output',str(report)],cwd=ROOT,check=True)
    checked=json.loads(report.read_text())
    if (checked.get('status')!='full_IT9_2_history_conditioned_hidden_integration_passed'
            or checked.get('runtime_configuration')!=cfg
            or checked.get('phys_law_enabled')!=cfg.get('use_phys_law',True)):
        raise ValueError('Actual checked configuration and this formal variant disagree')
    if not (run/f"step{cfg['train']['max_updates']:04d}.pt").is_file():
        experiment=os.environ.get('DET_EXPERIMENT_ID','local')
        command=[sys.executable,'-B','-u',str(ROOT/'tools/run_recorded.py'),
                 '--output',str(run/f'worker_{experiment}.jsonl'),'--',*training]
        subprocess.run(command,cwd=ROOT,check=True)
    subprocess.run(evaluation,cwd=ROOT,check=True)


if __name__ == '__main__':
    main()
