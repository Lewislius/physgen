"""Prepare the added800, audit2400, then run disposable preflight and fresh600.

All stages are sequential and fail closed. Preparation/audit cannot reuse the
stopped1600-repeat run's checkpoint or authorize training on incomplete caches.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import gpu_guard

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    gpu=gpu_guard()
    if cfg['train']['unique_samples']!=2400 or cfg['train']['max_updates']!=600:
        raise ValueError('The user requested2400 unique samples and600 updates')
    if cfg.get('submission_hold',True) or cfg['status']!='ready_for_training':
        raise ValueError('Candidate is not authorized for submission')
    run=Path(cfg['paths']['run_dir'])
    job=run/'jobs'/os.getenv('DET_EXPERIMENT_ID','local');job.mkdir(parents=True,exist_ok=True)
    commands=[
        ('prepare_added800',[str(ROOT/'prepare_training2400.py'),'--config',str(args.config)]),
        ('audit2400',[str(ROOT/'tests/check_data_and_pipeline.py')]),
        ('preflight_train600_evaluation',[str(ROOT/'run_candidate.py'),'--config',str(args.config)])]
    for name,command in commands:
        status=dict(stage=name,gpu=gpu,unique_samples=2400,updates=600)
        (job/'expanded_stage.json').write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(status),flush=True)
        with (job/(name+'.log')).open('a') as log:
            subprocess.run([sys.executable,'-B','-u',*command],stdout=log,
                           stderr=subprocess.STDOUT,check=True)
        if name=='audit2400':
            from runtime import source_contract
            report=json.loads((ROOT/'reports/data_pipeline_audit.json').read_text())
            if (report.get('status')!='passed' or report.get('unique_training_samples')!=2400
                    or report.get('source_contract')!=source_contract(cfg)):
                raise ValueError('2400-sample audit did not pass for this exact candidate')
    (job/'expanded_stage.json').write_text(json.dumps(dict(stage='requested_pipeline_complete',
        unique_samples=2400,updates=600,goal_achieved=False),indent=2)+'\n')


if __name__=='__main__':main()
