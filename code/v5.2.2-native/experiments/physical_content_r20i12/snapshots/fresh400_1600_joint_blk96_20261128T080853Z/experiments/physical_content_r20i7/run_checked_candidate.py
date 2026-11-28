"""Keep one RTX allocation from the disposable check through formal evaluation.

The host agent reviews the completed check before releasing formal training.
No disposable weights are saved or passed to the fresh training process.
"""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
PROJECT=Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0]=[str(ROOT.parents[1]),str(PROJECT)]
from experiments.physical_content_r20i7.runtime import gpu_guard


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def approved_config(cfg,report,release,source_root,report_path):
    if (report.get('status')!='passed' or report.get('config')!=cfg
            or Path(report.get('source_root','')).resolve()!=source_root.resolve()
            or report.get('actual_updates_executed')!=4 or report.get('weights_saved') is not False
            or report.get('actual_microbatches')!=4*cfg['train']['gradient_accumulation']
            or report.get('initial_public_native_max_error')!=0):
        raise ValueError('Formal training requires the exact completed disposable check')
    if (release.get('checked_config')!=cfg or release.get('schema')!=cfg['version']
            or Path(release.get('source_root','')).resolve()!=source_root.resolve()
            or Path(release.get('report','')).resolve()!=report_path.resolve()
            or release.get('gpu')!=report.get('gpu')):
        raise ValueError('Review release does not match this config/source/report/GPU')
    result=copy.deepcopy(cfg)
    result.update(status='ready_for_training',submission_hold=False)
    if release.get('approved_config')!=result:
        raise ValueError('Review release tries to change the checked training design')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    location=parser.add_mutually_exclusive_group(required=True)
    location.add_argument('--control',type=Path)
    location.add_argument('--output',type=Path,help='Compatibility with the already queued check entry')
    parser.add_argument('--review-timeout',type=int,default=900)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    gpu=gpu_guard()  # Reject the wrong GPU before Qwen/Wan/VAE are loaded.
    control=args.control.resolve() if args.control else args.output.resolve().parent
    status=control/'pipeline_status.json'
    report=control/'full_size_check.json'
    release=control/'review_release.json'
    command=[sys.executable,'-B','-u']
    write_json(status,dict(stage='preparation_and_disposable_check',gpu=gpu,formal_training_started=False))
    try:
        reviewed=Path(cfg['paths']['reviewed_reasoning_cache'])
        reviewed.mkdir(parents=True,exist_ok=True)
        # Two user-authorized runs share these three repaired feature files.
        # A kernel lock prevents simultaneous encoders from racing on them;
        # process exit releases it, so a stale marker cannot block preparation.
        with (reviewed/'.encoding.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            subprocess.run(command+[str(ROOT/'prepare_reviewed_reasoning.py'),
                '--config',str(args.config.resolve()),'--repairs',str(ROOT/'reasoning_repairs.json'),
                '--output',str(reviewed),'--encode'],cwd=PROJECT,check=True)
        subprocess.run(command+[str(ROOT/'check_full_model.py'),'--config',str(args.config.resolve()),
            '--output',str(report)],cwd=PROJECT,check=True)
        checked=json.loads(report.read_text())
        if checked.get('status')!='passed' or checked.get('config')!=cfg:
            raise ValueError('Disposable full-size check did not pass for this config')
        write_json(status,dict(stage='awaiting_agent_review',gpu=gpu,formal_training_started=False))
        print('Full-size check passed; allocation retained for prompt agent review',flush=True)
        deadline=time.monotonic()+args.review_timeout
        while not release.is_file():
            if time.monotonic()>=deadline:
                raise TimeoutError('Agent review not received; releasing the allocation without training')
            time.sleep(5)
        approved=approved_config(cfg,checked,json.loads(release.read_text()),ROOT.parents[1],report)
        gpu_guard()
        target=control/'approved_training_config.json'
        write_json(target,approved)
        write_json(status,dict(stage='formal_training_and_evaluation',gpu=gpu,
            formal_training_started=True,official_fresh=True,disposable_weights_reused=False))
        subprocess.run(command+[str(ROOT/'run_candidate.py'),'--config',str(target)],cwd=PROJECT,check=True)
        write_json(status,dict(stage='requested_pipeline_complete_visual_review_pending',gpu=gpu,
            formal_training_started=True,goal_achieved=False))
    except Exception as error:
        previous=json.loads(status.read_text()) if status.is_file() else {}
        write_json(status,dict(previous,stage='failed',error_type=type(error).__name__,error=str(error)))
        raise


if __name__=='__main__':
    main()
