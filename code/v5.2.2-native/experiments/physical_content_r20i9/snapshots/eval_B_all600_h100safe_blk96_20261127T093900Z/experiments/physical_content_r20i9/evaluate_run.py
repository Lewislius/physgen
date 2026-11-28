"""Matched fixed40/60/16; A has law-on/off suites, B is entirely law-free."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i7.evaluate_run import reuse_first40,scoring_environment,paired_scores
from experiments.physical_content_r20i7.evaluation_inputs import PAIRED
from experiments.physical_content_r20i7.runtime import gpu_guard
from experiments.physical_content_r20i7.infer import save_json

CONTROLS=('off','reasoning_swapped','source_mean_values','physical_vo_initial',
          'physical_iterations_off','physical_association_off')


def stages(cfg=None):
    settings=(cfg['evaluation']['knowledge_settings'] if cfg is not None
              else ['with_phys_law','without_phys_law'])
    result=[]
    for index,setting in enumerate(settings):
        prefix='' if index==0 else setting+'/'
        law=setting=='with_phys_law'
        for name,suite,mode,cases in [
                ('videophy40','videophy40','normal',None),
                ('videophy60','videophy60','normal',None),
                *[(f'controls/{m}','videophy40',m,list(PAIRED)) for m in CONTROLS]]:
            result.append(dict(name=prefix+name,suite=suite,mode=mode,cases=cases,
                context_prefix=prefix,phys_law=law,kind=name))
    return result


def commands(checkpoint,output,stage,score_python):
    destination=output/stage['name']
    generation=[sys.executable,'-B','-u',str(HERE/'infer.py'),
        '--checkpoint',str(checkpoint),'--output',str(destination),
        '--suite',stage['suite'],'--mode',stage['mode'],
        '--phys-law','on' if stage['phys_law'] else 'off']
    if stage['cases']:generation+=['--cases',*stage['cases']]
    scoring=[score_python,'-I','-B','-u',str(HERE/'evaluate.py'),str(destination)]
    return generation,scoring


def run_commands(checkpoint,output,stage,score_python,score_env,logs):
    generation,scoring=commands(checkpoint,output,stage,score_python)
    for kind,command,environment in [('generation',generation,None),('scoring',scoring,score_env)]:
        name=stage['name'].replace('/','_')+'_'+kind
        save_json(output/'pipeline_status.json',dict(stage=name,goal_achieved=False))
        print(name,flush=True)
        with (logs/f'{name}.log').open('a') as stream:
            subprocess.run(command,cwd=ROOT,env=environment,stdout=stream,
                           stderr=subprocess.STDOUT,check=True)


def symlink_reference(link,target):
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve()!=target.resolve():
            raise ValueError('Preserve an existing different evaluation artifact')
    else:link.symlink_to(target.resolve(),target_is_directory=True)


def native_reference(checkpoint,output,cfg,score_python,score_env,logs):
    from experiments.physical_content_r20i9.evaluation_inputs import protocol,make_plan
    folder=Path(cfg['evaluation']['native_reference_dir']);folder.parent.mkdir(parents=True,exist_ok=True)
    with folder.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        reference,cases=protocol('videophy40')
        expected=make_plan(cfg,reference,cases,checkpoint,'videophy40','native_reference',use_phys_law=False)
        manifest=folder/'manifest.json';scores=folder/'scores.json'
        if manifest.is_file() and json.loads(manifest.read_text())!=expected:
            raise ValueError('Shared official reference uses different actual inputs or protocol')
        complete=False
        if scores.is_file() and (folder/'generation_status.json').is_file():
            rows=json.loads(scores.read_text())['cases']
            complete=(len(rows)==40 and {r['id'] for r in rows}=={c['id'] for c in cases})
        if not complete:
            step=dict(name=str(folder),suite='videophy40',mode='native_reference',cases=None,phys_law=False)
            generation,scoring=commands(checkpoint,output,step,score_python)
            for kind,command,environment in [('generation',generation,None),('scoring',scoring,score_env)]:
                print('native_reference40_'+kind,flush=True)
                with (logs/f'native_reference40_{kind}.log').open('a') as stream:
                    subprocess.run(command,cwd=ROOT,env=environment,stdout=stream,
                                   stderr=subprocess.STDOUT,check=True)
        symlink_reference(output/'native_reference40',folder)
        print('Matched native40 ready; reused across both variants.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path)
    parser.add_argument('--describe',action='store_true')
    args=parser.parse_args()
    if args.describe:
        cfg=json.loads(args.config.read_text()) if args.config else None
        schedule=stages(cfg);contexts=len({s['context_prefix'] for s in schedule})
        print(json.dumps(dict(stages=schedule,normal_videos=60*contexts,
            control_videos=16*len(CONTROLS)*contexts-(16 if contexts>1 else 0),
            matched_native40_shared_between_variants=True,all600=False),ensure_ascii=False));return
    if not args.checkpoint.is_file():raise FileNotFoundError(args.checkpoint)
    gpu_guard()
    import torch
    from experiments.physical_content_r20i9.infer import checkpoint_config
    record=torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    cfg=checkpoint_config(record);del record
    evaluation=cfg['evaluation']
    expected_settings=(['with_phys_law','without_phys_law'] if cfg.get('use_phys_law',True)
                       else ['without_phys_law'])
    if (evaluation['controls']!=list(CONTROLS)
            or evaluation['knowledge_settings']!=expected_settings
            or not all(evaluation[n] is True for n in ['primary40','complete60','paired16'])
            or evaluation['full600_and_hard180_required'] is not False):
        raise ValueError('Checkpoint and requested evaluation contexts disagree')
    args.output.mkdir(parents=True,exist_ok=True)
    logs=args.output/'logs';logs.mkdir(exist_ok=True)
    score_python,score_env=scoring_environment()
    for stage in stages(cfg):
        if stage['kind']=='videophy60':reuse_first40(args.output/stage['context_prefix'])
        if stage['context_prefix'] and stage['mode']=='off':
            # Same checkpoint, text/noise and no physical execution => exactly
            # the same control. Reuse video and scores rather than regenerate.
            destination=args.output/stage['name'];destination.parent.mkdir(parents=True,exist_ok=True)
            symlink_reference(destination,args.output/'controls/off')
            continue
        run_commands(args.checkpoint,args.output,stage,score_python,score_env,logs)
        if stage['name']=='videophy40':
            native_reference(args.checkpoint,args.output,cfg,score_python,score_env,logs)
    for index,setting in enumerate(evaluation['knowledge_settings']):
        folder=args.output if index==0 else args.output/setting
        normal=json.loads((folder/'videophy40/scores.json').read_text())['cases']
        controls={m:json.loads((folder/f'controls/{m}/scores.json').read_text())['cases'] for m in CONTROLS}
        save_json(folder/'paired16_scores.json',dict(physical_knowledge_setting=setting,
            **paired_scores(normal,controls)))
    save_json(args.output/'pipeline_status.json',dict(status='requested_scores_complete_visual_review_pending',
        knowledge_settings=evaluation['knowledge_settings'],all600=False,goal_achieved=False))


if __name__=='__main__':main()
