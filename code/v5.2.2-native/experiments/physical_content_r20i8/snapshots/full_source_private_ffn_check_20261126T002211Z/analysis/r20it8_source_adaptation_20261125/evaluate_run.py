"""Unreleased fixed40/60 and four paired16 pipeline; no scheduler action."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))

from experiments.physical_content_r20i7.evaluate_run import (
    reuse_first40, scoring_environment, paired_scores)
from experiments.physical_content_r20i7.evaluation_inputs import PAIRED
from experiments.physical_content_r20i7.runtime import gpu_guard
from experiments.physical_content_r20i7.infer import save_json

# These are the four prepared source-prototype controls, not an extra request
# to extend the live MQ experiment or a declaration of the final IT8 design.
CONTROLS = ('off','reasoning_swapped','source_mean_values','physical_source_adapters_off')


def stages():
    return [dict(name='videophy40',suite='videophy40',mode='normal',cases=None),
            dict(name='videophy60',suite='videophy60',mode='normal',cases=None),
            *[dict(name=f'controls/{mode}',suite='videophy40',mode=mode,cases=list(PAIRED))
              for mode in CONTROLS]]


def commands(checkpoint, output, stage, score_python):
    destination = output/stage['name']
    generation = [sys.executable,'-B','-u',str(HERE/'infer.py'),
        '--checkpoint',str(checkpoint),'--output',str(destination),
        '--suite',stage['suite'],'--mode',stage['mode']]
    if stage['cases']:
        generation += ['--cases',*stage['cases']]
    scoring = [score_python,'-I','-B','-u',
        str(ROOT/'experiments/physical_content_r20i7/evaluate.py'),str(destination)]
    return generation,scoring


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--describe',action='store_true')
    args = parser.parse_args()
    plan = dict(stages=stages(),new_normal_videos=60,paired_control_videos=64,
        reuse_first40_videos_and_scores=True,official_native_baseline_regenerated=False,
        all600=False,formal_training_submitted=False)
    if args.describe:
        print(json.dumps(plan,ensure_ascii=False));return
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    gpu_guard()
    import torch
    from analysis.r20it8_source_adaptation_20261125.infer import checkpoint_config
    record = torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    cfg = checkpoint_config(record)
    evaluation = cfg['evaluation']
    if (evaluation['controls'] != list(CONTROLS)
            or not all(evaluation[name] is True for name in ('primary40','complete60','paired16'))
            or evaluation['full600_and_hard180_required'] is not False):
        raise ValueError('Checkpoint evaluation request differs from this actual pipeline')
    del record,cfg
    args.output.mkdir(parents=True,exist_ok=True)
    logs = args.output/'logs';logs.mkdir(exist_ok=True)
    score_python,score_env = scoring_environment()
    for stage in plan['stages']:
        if stage['name'] == 'videophy60':
            reuse_first40(args.output)
        generation,scoring = commands(args.checkpoint,args.output,stage,score_python)
        for kind,command,environment in (('generation',generation,None),('scoring',scoring,score_env)):
            name = stage['name'].replace('/','_')+'_'+kind
            save_json(args.output/'pipeline_status.json',dict(stage=name,goal_achieved=False))
            print(name,flush=True)
            with (logs/f'{name}.log').open('a') as stream:
                subprocess.run(command,cwd=ROOT,env=environment,stdout=stream,
                               stderr=subprocess.STDOUT,check=True)
    normal = json.loads((args.output/'videophy40/scores.json').read_text())['cases']
    controls = {mode:json.loads((args.output/f'controls/{mode}/scores.json').read_text())['cases']
                for mode in CONTROLS}
    save_json(args.output/'paired16_scores.json',paired_scores(normal,controls))
    save_json(args.output/'pipeline_status.json',dict(
        status='requested_scores_complete_visual_review_pending',all600=False,goal_achieved=False))


if __name__ == '__main__':
    main()
