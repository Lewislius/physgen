"""Single allocated RTX6000: disposable integration, fresh600, then fixed40/60/16.

Uses existing data and evidence. Does not allocate GPUs or start an ALL600 run.
"""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import gpu_guard,source_contract

ROOT=Path(__file__).resolve().parent
BASE=Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
PAIRED=[f'VP{i:03d}' for i in (2,4,5,9,10,13,15,16,17,18,24,25,26,27,34,38)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--skip-train',action='store_true')
    parser.add_argument('--integration-report',type=Path,
                        help='Reuse a completed integration of this exact design instead of rerunning it')
    parser.add_argument('--describe',action='store_true')
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    if args.describe:
        print(json.dumps(dict(training_updates=cfg['train']['max_updates'],
            phases=[cfg['train']['interface_updates'],cfg['train']['max_updates']-cfg['train']['interface_updates']],
            unique_samples=cfg['train']['unique_samples'],conditions=cfg['train']['condition_probabilities'],
            suites=['videophy40','videophy60'],reuses_first40_videos_and_scores=True,
            paired_cases=PAIRED,controls=cfg['evaluation']['controls'],
            full600=False,submission_hold=cfg['submission_hold'],submitted=False),ensure_ascii=False));return
    if cfg.get('submission_hold',True) or cfg['status']!='ready_for_training':
        raise ValueError('Candidate design and full-size execution are not finalized')
    if cfg['evaluation']['full600_and_hard180_required']:
        raise ValueError('This runner implements only the requested fixed40/60 and controls')
    gpu_guard()
    run=Path(cfg['paths']['run_dir'])
    handover=run/'handover_71744.ok'
    deadline=time.monotonic()+600
    print(json.dumps(dict(stage='waiting_for_a6000_handover',gate=str(handover))),flush=True)
    while not handover.exists():
        if time.monotonic()>deadline:
            raise TimeoutError('A6000 handover was not confirmed within 10 minutes')
        time.sleep(5)
    run.mkdir(parents=True,exist_ok=True)
    job=run/'jobs'/os.getenv('DET_EXPERIMENT_ID','local');job.mkdir(parents=True,exist_ok=True)
    checkpoint=run/f"step{cfg['train']['max_updates']:04d}.pt"
    python=[sys.executable,'-B','-u']
    def stage(name,command,env=None):
        (job/'status.json').write_text(json.dumps(dict(stage=name,goal_achieved=False)))
        print(json.dumps(dict(stage=name)),flush=True)
        path=job/f'{name}.log';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a') as log:
            if name!='train600':
                subprocess.run(command,cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                return
            recent=deque(maxlen=6)
            with subprocess.Popen(command,cwd=BASE,env=env,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,bufsize=1) as process:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    recent.append(line.rstrip())
                    try: row=json.loads(line)
                    except json.JSONDecodeError: continue
                    if row.get('kind')!='train': continue
                    update=int(row['update']);maximum=cfg['train']['max_updates']
                    boundary=cfg['train']['interface_updates']
                    if update not in (1,boundary,boundary+1,maximum) and update%10: continue
                    width=20;filled=round(width*update/maximum)
                    bar='█'*filled+'·'*(width-filled)
                    total=row['generation']+row['weighted_process']
                    print(f"[{bar}] {update}/{maximum} ({100*update/maximum:.1f}%) "
                          f"{row['phase']}  FM={row['fm']:.4f}  tail={row['tail']:.4f} "
                          f"process={row['weighted_process']:.4f}  total={total:.4f}",flush=True)
                code=process.wait()
            if code:
                print('train600 failed: '+' | '.join(recent),flush=True)
                raise subprocess.CalledProcessError(code,command)
    if not checkpoint.exists() and not args.skip_train:
        if not (run/'latest.pt').exists():
            report=args.integration_report or job/'full_size_check.json'
            if args.integration_report is None:
                stage('full_size_check',python+[str(ROOT/'check_full_model.py'),'--config',str(args.config),'--output',str(report)])
            checked=json.loads(report.read_text())
            if (checked['status']!='passed' or checked['weights_saved'] is not False
                    or checked['source_contract']!=source_contract(cfg)):
                raise ValueError('Disposable integration does not match the candidate')
        command=python+[str(ROOT/'train.py'),'--config',str(args.config)]
        if (run/'latest.pt').exists():command+=['--resume',str(run/'latest.pt')]
        stage('train600',command)
    if not checkpoint.exists():raise FileNotFoundError(checkpoint)
    output=run/'evaluation'
    def evaluate(name,suite,mode='normal',cases=None):
        destination=output/name
        command=python+[str(ROOT/'infer.py'),'--checkpoint',str(checkpoint),
            '--output',str(destination),'--suite',suite,'--mode',mode]
        if cases:command+=['--cases',*cases]
        stage(name+'_generation',command)
        env=os.environ.copy()
        for key in tuple(env):
            if key.startswith(('PYTHON','CONDA')) or key=='VIRTUAL_ENV':env.pop(key)
        prefix='/home/liuzhirui/miniconda3/envs/physvid'
        for key in ('PATH','LD_LIBRARY_PATH'):
            env[key]=':'.join(p for p in env.get(key,'').split(':') if p and '/envs/' not in p)
        env['PATH']=prefix+'/bin:'+env['PATH'];env['CONDA_PREFIX']=prefix
        stage(name+'_scoring',[prefix+'/bin/python','-I','-B','-u',str(ROOT/'evaluate.py'),str(destination)],env)
    evaluate('videophy40','videophy40')
    sixty=output/'videophy60'/'cases';sixty.mkdir(parents=True,exist_ok=True)
    for source in sorted((output/'videophy40'/'cases').iterdir()):
        destination=sixty/source.name
        if not destination.exists():destination.symlink_to(source.resolve(),target_is_directory=True)
    evaluate('videophy60','videophy60')
    for mode in cfg['evaluation']['controls']:evaluate('controls/'+mode,'videophy40',mode,PAIRED)
    (job/'status.json').write_text(json.dumps(dict(status='requested_scores_complete_visual_review_pending',
        checkpoint=str(checkpoint),full600=False,goal_achieved=False)))


if __name__=='__main__':main()
