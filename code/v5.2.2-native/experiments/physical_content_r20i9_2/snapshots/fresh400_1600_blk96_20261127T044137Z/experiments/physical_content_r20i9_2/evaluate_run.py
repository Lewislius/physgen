"""IT9.2 fixed40, reuse to60, and six matched physical controls on fixed16."""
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

CONTROLS = ('off', 'reasoning_swapped', 'physical_feedback_off',
            'physical_value_off', 'phys_law_off', 'reasoning_swapped_no_law')


def stages():
    return [dict(name='videophy40', suite='videophy40', mode='normal', cases=None),
            dict(name='videophy60', suite='videophy60', mode='normal', cases=None),
            *[dict(name=f'controls/{mode}', suite='videophy40', mode=mode,
                   cases=list(PAIRED)) for mode in CONTROLS]]


def commands(checkpoint, output, stage, score_python):
    destination = output / stage['name']
    generation = [sys.executable, '-B', '-u', str(HERE / 'infer.py'),
        '--checkpoint', str(checkpoint), '--output', str(destination),
        '--suite', stage['suite'], '--mode', stage['mode']]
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


def native_reference(checkpoint, output, cfg):
    from experiments.physical_content_r20i9_2.evaluation_inputs import protocol, make_plan
    folder = Path(cfg['evaluation']['native_reference_dir'])
    reference, cases = protocol('videophy40')
    expected = make_plan(cfg, reference, cases, checkpoint, 'videophy40',
                         'native_reference', use_phys_law=False)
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
    print('Matched official native40 reused; no native videos regenerated.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    if args.describe:
        print(json.dumps(dict(stages=stages(), normal_videos=60, control_videos=96,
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
            or not all(evaluation[name] is True for name in ('primary40', 'complete60', 'paired16'))
            or evaluation['full600_and_hard180_required'] is not False):
        raise ValueError('The checkpoint must declare the same fixed40/60/six16 schedule')
    args.output.mkdir(parents=True, exist_ok=True)
    logs = args.output / 'logs'
    logs.mkdir(exist_ok=True)
    native_reference(args.checkpoint, args.output, cfg)
    score_python, score_env = scoring_environment()
    for stage in stages():
        if stage['name'] == 'videophy60':
            reuse_first40(args.output)
        generation, scoring = commands(args.checkpoint, args.output, stage, score_python)
        for kind, command, environment in (('generation', generation, None),
                                           ('scoring', scoring, score_env)):
            name = stage['name'].replace('/', '_') + '_' + kind
            save_json(args.output / 'pipeline_status.json', dict(stage=name, goal_achieved=False))
            print(name, flush=True)
            with (logs / f'{name}.log').open('a') as stream:
                subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
    normal = json.loads((args.output / 'videophy40/scores.json').read_text())['cases']
    controls = {mode: json.loads((args.output / f'controls/{mode}/scores.json').read_text())['cases']
                for mode in CONTROLS}
    result = paired_scores(normal, controls)
    result['reasoning_without_law'] = paired_scores(controls['phys_law_off'],
        {'reasoning_swapped_no_law': controls['reasoning_swapped_no_law']})
    result['reasoning_intervention'] = ('Target semantic MQ, caption, times and noise held; '
        'only the complete physical R and matching native R anchors change. '
        'Report R effects both with target law and without law.')
    save_json(args.output / 'paired16_scores.json', result)
    save_json(args.output / 'pipeline_status.json', dict(
        status='requested_scores_complete_visual_review_pending', all600=False, goal_achieved=False))


if __name__ == '__main__':
    main()
