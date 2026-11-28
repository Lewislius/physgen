"""Sequential IT6.4 preflight/train/evaluation on one allocated RTX6000.

Requires a finalized configuration; this script does not allocate a GPU.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import gpu_guard, source_contract

ROOT=Path(__file__).resolve().parent
BASE=Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--skip-train',action='store_true')
    parser.add_argument('--include600',action='store_true')
    parser.add_argument('--only600',action='store_true',help='Evaluate ALL600 without rerunning fixed40/60 and controls')
    parser.add_argument('--only-controls',action='store_true',help='Resume missing paired controls without rerunning fixed40/60')
    parser.add_argument('--preflight-report',type=Path)
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    if args.only600 and (not args.skip_train or args.include600):
        parser.error('--only600 requires --skip-train and cannot be combined with --include600')
    if args.only_controls and (not args.skip_train or args.only600 or args.include600):
        parser.error('--only-controls requires --skip-train and cannot be combined with the 600 options')
    if cfg.get('submission_hold', True) or cfg['status']!='ready_for_training':raise ValueError('IT6.4 candidate has not been finalized')
    gpu_guard()
    run=Path(cfg['paths']['run_dir']);run.mkdir(parents=True,exist_ok=True)
    maximum = cfg['train']['max_updates']
    output=run/'evaluation';checkpoint=run/f'step{maximum:04d}.pt'
    job=run/'jobs'/os.getenv('DET_EXPERIMENT_ID','local');job.mkdir(parents=True,exist_ok=True)
    python=[sys.executable,'-B','-u']

    def stage(name,command,env=None):
        print(json.dumps(dict(stage=name)),flush=True)
        path=job/f'{name}.log';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a') as log:
            subprocess.run(command,cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

    if not checkpoint.exists() and not args.skip_train:
        if args.preflight_report:
            checked=json.loads(args.preflight_report.read_text())
            if (checked.get('status')!='passed' or checked.get('weights_saved') is not False
                    or checked.get('source_contract')!=source_contract(cfg)):
                raise ValueError('Preflight must have passed with disposable weights')
        elif not (run/'latest.pt').exists():
            stage('full_size_check',python+[str(ROOT/'check_full_model.py'),'--config',str(args.config),
                '--output',str(job/'full_size_check.json')])
            checked=json.loads((job/'full_size_check.json').read_text())
            if (checked.get('status')!='passed' or checked.get('weights_saved') is not False
                    or checked.get('source_contract')!=source_contract(cfg)):
                raise ValueError('Fresh preflight does not match the requested training implementation')
        command=python+[str(ROOT/'train.py'),'--config',str(args.config)]
        if (run/'latest.pt').exists():command+=['--resume',str(run/'latest.pt')]
        stage(f'train{maximum}',command)
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)

    def evaluate(name,suite,cases=None,mode='normal'):
        destination=output/name
        command=python+[str(ROOT/'infer.py'),'--checkpoint',str(checkpoint),
            '--output',str(destination),'--suite',suite,'--mode',mode]
        if cases:command+=['--cases',*cases]
        stage(name+'_generation',command)
        # Preserve the established evaluator environment without loading Wan
        # or changing the installed training/evaluation packages.
        env=os.environ.copy()
        for key in tuple(env):
            if key.startswith(('PYTHON','CONDA')) or key=='VIRTUAL_ENV':env.pop(key)
        prefix='/home/liuzhirui/miniconda3/envs/physvid'
        for key in ('PATH','LD_LIBRARY_PATH'):
            env[key]=':'.join(p for p in env.get(key,'').split(':') if p and '/envs/' not in p)
        env['PATH']=prefix+'/bin:'+env['PATH'];env['CONDA_PREFIX']=prefix
        stage(name+'_scoring',['/home/liuzhirui/miniconda3/envs/physvid/bin/python','-I','-B','-u',
              str(ROOT/'evaluate.py'),str(destination)],env)

    if args.only600:
        evaluate('all600','all600')
        (job/'status.json').write_text(json.dumps(dict(status='all600_scores_complete_visual_review_pending',
            checkpoint=str(checkpoint),full600=True,goal_achieved=False)))
        return

    paired=[f'VP{i:03d}' for i in (2,4,5,9,10,13,15,16,17,18,24,25,26,27,34,38)]
    if args.only_controls:
        for mode in cfg['evaluation']['controls']:
            scored=output/'controls'/mode/'scores.json'
            if scored.is_file():
                result=json.loads(scored.read_text())
                if (result.get('mode')!=mode or result.get('checkpoint')!=str(checkpoint.resolve())
                        or result.get('summary',{}).get('count')!=len(paired)
                        or {row['id'] for row in result.get('cases',[])}!=set(paired)):
                    raise ValueError(f'Existing control scores have wrong provenance: {mode}')
                continue
            evaluate('controls/'+mode,'videophy40',paired,mode)
        (job/'status.json').write_text(json.dumps(dict(status='requested_controls_complete_visual_review_pending',
            checkpoint=str(checkpoint),full600=False,goal_achieved=False)))
        return

    evaluate('videophy40','videophy40')
    # Full60 reuses the first40 output files, then generates only the extra20.
    forty=output/'videophy40'/'cases';sixty=output/'videophy60'/'cases';sixty.mkdir(parents=True,exist_ok=True)
    for case in sorted(forty.iterdir()):
        destination=sixty/case.name
        if not destination.exists():destination.symlink_to(case.resolve(),target_is_directory=True)
    evaluate('videophy60','videophy60')
    for mode in cfg['evaluation']['controls']:
        evaluate('controls/'+mode,'videophy40',paired,mode)
    if args.include600:evaluate('all600','all600')
    (job/'status.json').write_text(json.dumps(dict(status='requested_scores_complete_visual_review_pending',
        checkpoint=str(checkpoint),full600=args.include600,goal_achieved=False)))


if __name__=='__main__':main()
