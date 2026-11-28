"""Sequential fixed40, complete60 and paired16 evaluation after training.

Reuses the first40 videos/scores. This entry consumes an existing completed
checkpoint; it does not allocate a GPU, submit jobs or start ALL600.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0] = [str(ROOT.parents[1]),str(BASE)]
from experiments.physical_content_r20i7.evaluation_inputs import PAIRED
from experiments.physical_content_r20i7.runtime import gpu_guard
from experiments.physical_content_r20i7.evaluate import aggregate

CONTROLS = ('off','reasoning_swapped','source_mean_values')


def stages():
    return [dict(name='videophy40',suite='videophy40',mode='normal',cases=None),
            dict(name='videophy60',suite='videophy60',mode='normal',cases=None),
            *[dict(name=f'controls/{mode}',suite='videophy40',mode=mode,cases=list(PAIRED))
              for mode in CONTROLS]]


def reuse_first40(output):
    source = output/'videophy40'/'cases'
    target = output/'videophy60'/'cases'
    target.mkdir(parents=True,exist_ok=True)
    for i in range(1,41):
        folder = source/f'VP{i:03d}'
        if not all((folder/name).is_file() for name in ('planned.mp4','planned.json','planned.sa.json','planned.pc.json')):
            raise ValueError('Finish first40 generation and scoring before extending to60')
        destination = target/folder.name
        if destination.exists() or destination.is_symlink():
            if not destination.is_symlink() or destination.resolve() != folder.resolve():
                raise ValueError('Existing first40 destination does not refer to the generated/scored cases')
        else:
            destination.symlink_to(folder.resolve(),target_is_directory=True)


def scoring_environment():
    env = os.environ.copy()
    for key in tuple(env):
        if key.startswith(('PYTHON','CONDA')) or key == 'VIRTUAL_ENV':
            env.pop(key)
    prefix = '/home/liuzhirui/miniconda3/envs/physvid'
    for key in ('PATH','LD_LIBRARY_PATH'):
        env[key] = ':'.join(p for p in env.get(key,'').split(':') if p and '/envs/' not in p)
    env['PATH'] = prefix+'/bin:'+env['PATH']
    env['CONDA_PREFIX'] = prefix
    return prefix+'/bin/python',env


def paired_scores(normal_rows, controls):
    normal = {row['id']:row for row in normal_rows if row['id'] in PAIRED}
    if set(normal) != set(PAIRED):
        raise ValueError('The normal40 results must contain every fixed paired case')
    result = dict(normal=aggregate(list(normal.values())),controls={})
    for name,rows in controls.items():
        by_id = {row['id']:row for row in rows}
        if len(rows) != len(PAIRED) or set(by_id) != set(PAIRED):
            raise ValueError('Every control must cover the same fixed16 exactly once')
        differences = [dict(id=key,sa=by_id[key]['sa']-normal[key]['sa'],
                            pc=by_id[key]['pc']-normal[key]['pc']) for key in PAIRED]
        result['controls'][name] = dict(summary=aggregate(rows),control_minus_normal=differences,
            equal_pc_cases=sum(d['pc'] == 0 for d in differences),
            equal_sa_cases=sum(d['sa'] == 0 for d in differences))
    result['scope'] = 'Paired scores only; equal scores do not prove equal videos or effective reasoning'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--describe',action='store_true')
    args = parser.parse_args()
    plan = dict(stages=stages(),reuses_first40_videos_and_scores=True,new_normal_videos=60,
                paired_control_videos=48,full600=False,generated=False)
    if args.describe:
        print(json.dumps(plan,ensure_ascii=False))
        return
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    gpu_guard()
    args.output.mkdir(parents=True,exist_ok=True)
    python = [sys.executable,'-B','-u']
    score_python,score_env = scoring_environment()
    logs = args.output/'logs'
    logs.mkdir(exist_ok=True)
    for step in plan['stages']:
        if step['name'] == 'videophy60':
            reuse_first40(args.output)
        destination = args.output/step['name']
        generation = python+[str(ROOT/'infer.py'),'--checkpoint',str(args.checkpoint),
            '--output',str(destination),'--suite',step['suite'],'--mode',step['mode']]
        if step['cases']:
            generation += ['--cases',*step['cases']]
        scoring = [score_python,'-I','-B','-u',str(ROOT/'evaluate.py'),str(destination)]
        for kind,command,env in (('generation',generation,None),('scoring',scoring,score_env)):
            name = step['name'].replace('/','_')+'_'+kind
            (args.output/'pipeline_status.json').write_text(json.dumps(dict(stage=name,goal_achieved=False)))
            print(name,flush=True)
            with (logs/f'{name}.log').open('a') as stream:
                subprocess.run(command,cwd=BASE,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    normal = json.loads((args.output/'videophy40/scores.json').read_text())['cases']
    controls = {mode:json.loads((args.output/f'controls/{mode}/scores.json').read_text())['cases']
                for mode in CONTROLS}
    (args.output/'paired16_scores.json').write_text(json.dumps(paired_scores(normal,controls),
        ensure_ascii=False,indent=2)+'\n')
    (args.output/'pipeline_status.json').write_text(json.dumps(dict(
        status='requested_scores_complete_visual_review_pending',checkpoint=str(args.checkpoint.resolve()),
        full600=False,goal_achieved=False)))


if __name__ == '__main__':
    main()
