"""Run the full-size check, fresh training and matched 40/60/16 evaluations."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def execution_plan(config, cfg, resume=None):
    preparation=[sys.executable,'-B','-u',str(HERE/'prepare_inference_knowledge.py'),'--config',str(config)]
    training = [sys.executable,'-B','-u',str(HERE/'train.py'),'--config',str(config)]
    if resume is not None:
        training += ['--resume',str(resume)]
    evaluation = [sys.executable,'-B','-u',str(HERE/'evaluate_run.py'),
        '--checkpoint',str(Path(cfg['paths']['run_dir'])/f"step{cfg['train']['max_updates']:04d}.pt"),
        '--output',str(Path(cfg['paths']['run_dir'])/'evaluation')]
    return preparation,training,evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--describe',action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    preparation,training,evaluation = execution_plan(args.config.resolve(),cfg,args.resume)
    if args.describe:
        print(json.dumps(dict(submission_hold=cfg.get('submission_hold',True),
            required_full_size_report=cfg.get('validation',{}).get('required_full_size_report'),
            preparation=preparation,training=training,evaluation=evaluation,formal_training_started=False)))
        return
    sys.path.insert(0, str(ROOT))
    from experiments.physical_content_r20i7.runtime import gpu_guard
    import torch
    experiment = os.environ.get('DET_EXPERIMENT_ID', '')
    if experiment.isdecimal() and torch.cuda.device_count()==1:
        actual=torch.cuda.get_device_name(0)
        allocation_dir=Path(cfg['paths']['run_dir']).parent.parent/'reports/gpu_allocations'
        allocation_dir.mkdir(parents=True,exist_ok=True)
        marker=allocation_dir/(experiment+'.json')
        temporary=marker.with_suffix('.partial')
        temporary.write_text(json.dumps({'experiment_id':int(experiment),'gpu':actual,
            'wrong_h100':'H100' in actual.upper(),'model_loaded':False})+'\n')
        temporary.replace(marker)
        if 'H100' in actual.upper():
            print(f'Experiment {experiment} allocated H100; releasing before loading models.',flush=True)
            return
    gpu = gpu_guard()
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
    subprocess.run(training,cwd=ROOT,check=True)
    subprocess.run(evaluation,cwd=ROOT,check=True)


if __name__ == '__main__':
    main()
