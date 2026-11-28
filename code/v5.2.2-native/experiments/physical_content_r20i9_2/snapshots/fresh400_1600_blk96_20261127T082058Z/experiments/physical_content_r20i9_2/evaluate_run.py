"""Matched original/expanded40/60 and declared physical controls on fixed16."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i7.evaluate_run import reuse_first40, scoring_environment, paired_scores
from experiments.physical_content_r20i7.evaluation_inputs import PAIRED
from experiments.physical_content_r20i7.runtime import gpu_guard
from experiments.physical_content_r20i7.infer import save_json

CONTROLS = ('off', 'reasoning_swapped', 'physical_temporal_evidence_off',
            'physical_content_enhancement_off', 'semantic_physical_fusion_off',
            'physical_value_off', 'phys_law_off', 'reasoning_swapped_no_law')


def stages():
    result=[]
    for suite in ('videophy40','videophy60'):
        for variant,prefix in (('expanded',''),('original','original_prompts/')):
            result.append(dict(name=prefix+suite,suite=suite,mode='normal',cases=None,
                prompt_variant=variant,context_prefix=prefix))
    for mode in CONTROLS:
        for variant,prefix in (('expanded',''),('original','original_prompts/')):
            result.append(dict(name=prefix+f'controls/{mode}',suite='videophy40',mode=mode,
                cases=list(PAIRED),prompt_variant=variant,context_prefix=prefix))
    return result


def commands(checkpoint, output, stage, score_python):
    destination = output / stage['name']
    generation = [sys.executable, '-B', '-u', str(HERE / 'infer.py'),
        '--checkpoint', str(checkpoint), '--output', str(destination),
        '--suite', stage['suite'], '--mode', stage['mode'],
        '--prompt-variant',stage['prompt_variant']]
    if stage['cases']:
        generation += ['--cases', *stage['cases']]
    scoring = [score_python, '-I', '-B', '-u', str(HERE / 'evaluate.py'), str(destination)]
    return generation, scoring


def validate_native_reference(existing, expected):
    """Compare the actual native experiment, independent of project schemas.

    The reused reference loads official Wan alone. Its old physics schema and
    project source paths are metadata for a branch that was never executed.
    Native prompts, inputs, noise, sampler, scoring and foundation must match.
    """
    if (expected.get('generation_prompt_variant')=='original'
            and existing.get('variant')=='native_want2v'):
        if (existing.get('source_checkpoint')!='official Wan2.2-TI2V-5B'
                or existing.get('training_experiment_id') is not None
                or existing.get('training_source') is not None
                or existing.get('task')!='t2v' or existing.get('first_frame_used') is not False
                or existing.get('known_latent_frames')!=0):
            raise ValueError('The legacy reference is not official, image-free native T2V')
        policy=expected['sampling'];settings=existing['sampler']
        for key,value in dict(steps=policy['steps'],shift=policy['shift'],guidance=policy['cfg'],
                seed=policy['seed'],fps=24,frames=81,width=832,height=480).items():
            if settings.get(key)!=value:raise ValueError('Legacy native sampler mismatch: '+key)
        evaluation={k:v for k,v in existing['evaluation'].items() if k!='batch_size'}
        if evaluation!=expected['evaluation']:raise ValueError('Legacy official scoring protocol differs')
        def identity(case):
            return {key:case.get(key) for key in ('id','caption','initial_noise','geometry','generation_seed')}
        if [identity(case) for case in existing['cases']]!=[identity(case) for case in expected['cases']]:
            raise ValueError('Legacy native cases, actual prompts or persisted noise differ')
        if any(case['generation_caption']!=case['caption'] for case in expected['cases']):
            raise ValueError('Do not reuse short-prompt native videos for expanded generation')
        return
    fields = ('cases', 'suite', 'checkpoint', 'source_checkpoint', 'checkpoint_step',
        'revision', 'mode', 'task', 'fps', 'scope', 'training_source', 'sampling',
        'evaluation', 'model', 'source_protocol', 'noise_policy', 'conditioning',
        'physical_source_encoding_enabled', 'metaquery_enhancement_enabled',
        'phys_law_enabled', 'phys_law_training_enabled', 'qwen_weight_updates',
        'native_caption_adaptation', 'generation_prompt_source',
        'generation_prompt_reference', 'generation_prompt_field', 'scoring_prompt_field',
        'all_controls_share_generation_caption', 'learned_project_weights_loaded')
    mismatch = [key for key in fields if existing.get(key) != expected.get(key)]
    if mismatch:
        raise ValueError('The existing native reference differs in actual inputs/protocol: ' + ', '.join(mismatch))
    if (existing['mode'] != 'native_reference' or existing['checkpoint_step'] != 0
            or existing['learned_project_weights_loaded']
            or existing['physical_source_encoding_enabled'] or existing['phys_law_enabled']):
        raise ValueError('Reuse only the matched official foundation without learned project weights')


def native_reference(checkpoint, output, cfg, variant):
    from experiments.physical_content_r20i9_2.evaluation_inputs import protocol, make_plan
    folder = Path(cfg['evaluation']['native_reference_dirs'][variant])
    reference, cases = protocol('videophy40',prompt_variant=variant)
    expected = make_plan(cfg, reference, cases, checkpoint, 'videophy40',
                         'native_reference', use_phys_law=False,prompt_variant=variant)
    validate_native_reference(json.loads((folder / 'manifest.json').read_text()), expected)
    rows = json.loads((folder / 'scores.json').read_text())['cases']
    if len(rows) != 40 or {row['id'] for row in rows} != {case['id'] for case in cases}:
        raise ValueError('The reused native reference must have all40 official scores')
    for case in cases:
        case_folder = folder / 'cases' / case['id']
        if not all((case_folder / name).is_file() for name in
                ('planned.mp4', 'planned.json', 'planned.sa.json', 'planned.pc.json')):
            raise ValueError('The reused native reference is incomplete: ' + case['id'])
    link = output / 'native_reference40'
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or link.resolve() != folder.resolve():
            raise ValueError('Preserve an existing different native reference')
    else:
        link.symlink_to(folder.resolve(), target_is_directory=True)
    save_json(output/'native_reference_reuse.json',dict(prompt_variant=variant,
        reference=str(folder.resolve()),actual_native_inputs_and_scoring_verified=True,
        legacy_header_normalized=variant=='original',native_videos_regenerated=False))
    print(f'Matched {variant} official native40 reused; no native videos regenerated.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(dict(stages=stages(), normal_videos=120, control_videos=16*len(CONTROLS)*2,
            native40_reused=True, all600=False), ensure_ascii=False))
        return
    gpu_guard()
    import torch
    from experiments.physical_content_r20i9_2.infer import checkpoint_config
    record = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    cfg = checkpoint_config(record)
    del record
    evaluation = cfg['evaluation']
    if (evaluation['controls'] != list(CONTROLS)
            or evaluation['knowledge_settings'] != ['with_phys_law']
            or evaluation['prompt_variants'] != ['expanded','original']
            or not all(evaluation[name] is True for name in ('primary40', 'complete60', 'paired16'))
            or evaluation['full600_and_hard180_required'] is not False):
        raise ValueError('The checkpoint must declare both matched prompt protocols and controls')
    args.output.mkdir(parents=True, exist_ok=True)
    logs = args.output / 'logs'
    logs.mkdir(exist_ok=True)
    native_reference(args.checkpoint,args.output,cfg,'expanded')
    original=args.output/'original_prompts';original.mkdir(exist_ok=True)
    native_reference(args.checkpoint,original,cfg,'original')
    score_python, score_env = scoring_environment()
    for stage in stages():
        if stage['suite']=='videophy60':
            reuse_first40(args.output/stage['context_prefix'])
        generation, scoring = commands(args.checkpoint, args.output, stage, score_python)
        for kind, command, environment in (('generation', generation, None),
                                           ('scoring', scoring, score_env)):
            name = stage['name'].replace('/', '_') + '_' + kind
            save_json(args.output / 'pipeline_status.json', dict(stage=name, goal_achieved=False))
            print(name, flush=True)
            with (logs / f'{name}.log').open('a') as stream:
                subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
    for variant,folder in (('expanded',args.output),('original',original)):
        normal=json.loads((folder/'videophy40/scores.json').read_text())['cases']
        controls={mode:json.loads((folder/f'controls/{mode}/scores.json').read_text())['cases']
                  for mode in CONTROLS}
        result=paired_scores(normal,controls)
        result['prompt_variant']=variant
        result['reasoning_without_law']=paired_scores(controls['phys_law_off'],
            {'reasoning_swapped_no_law':controls['reasoning_swapped_no_law']})
        result['reasoning_intervention']=('Complete R changes in both semantic and physical views, '
            'reencoded under target request. Target caption/noise/times held; no donor request features. '
            'R effects are reported with target law and without law.')
        save_json(folder/'paired16_scores.json',result)
    save_json(args.output / 'pipeline_status.json', dict(
        status='requested_scores_complete_visual_review_pending', all600=False, goal_achieved=False))


if __name__ == '__main__':
    main()
