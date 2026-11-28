"""Same-checkpoint PWCA-only evaluation: fixed40 + extra20 + fixed16 on ada-48g.

This is an inference-only ablation of the existing R20IT2 step0400 checkpoint.
It zeroes every physical_blocks.*.query_update.weight and key_update.weight
after loading, so the source-valued C read no longer reaches the physical Q/K.
PWCA, the native Wan path, the video LoRA and all other parameters are kept.
No training and no checkpoint change; output goes to a sibling directory so
the normal results remain untouched.
"""
from pathlib import Path
import argparse
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap
from benchmark_inputs import reference
from c_ablation import gpu_guard_ada
from physical_content.common import atomic_json, load_config, sha256_file
from pipeline import evaluator_environment, run_stage

ROOT = Path(__file__).resolve().parent
PAIRED = ['VP002', 'VP004', 'VP005', 'VP009', 'VP010', 'VP013', 'VP015', 'VP016',
          'VP017', 'VP018', 'VP024', 'VP025', 'VP026', 'VP027', 'VP034', 'VP038']
OUTPUT_NAME = 'step0400_seed42_pwca_only'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    parser.add_argument('--skip-generation', action='store_true')
    parser.add_argument('--skip-scoring', action='store_true')
    args = parser.parse_args()

    cfg = load_config(args.config, require_paths=True)
    run = Path(cfg['paths']['run_dir'])
    checkpoint = run / 'step0400.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    workspace = run.parent.parent
    output = workspace / 'inference_outputs' / run.name / OUTPUT_NAME
    normal_root = workspace / 'inference_outputs' / run.name / 'step0400_seed42'
    protocol = reference()
    extra = protocol['extra_ids']
    main_ids = [case['id'] for case in protocol['cases']
                if case['id'] not in extra]
    if sorted(main_ids + extra) != [f'VP{i:03d}' for i in range(1, 61)]:
        raise ValueError('Fixed protocol must contain VP001-VP060 exactly once')

    plan = dict(
        candidate='R20IT2-PWCA-only', task='t2v', source=str(ROOT),
        checkpoint=str(checkpoint),
        checkpoint_sha256=None,
        updates=400, stages=cfg['stages'], training_samples=1600,
        main_cases=main_ids, extra_cases=extra, paired_cases=PAIRED,
        output=str(output), normal_reference=str(normal_root),
        intervention='same checkpoint; zero every physical_blocks.*.'
                     'query_update.weight and key_update.weight after model '
                     'weight loading; PWCA path and all other parameters unchanged',
        zeroed_parameters=['query_update.weight', 'key_update.weight'],
        automatic_next_candidate=False, automatic_cross_benchmark=False,
        cross_benchmark_requires='not applicable: this is an inference ablation, '
                                 'not a new candidate',
        catastrophic_visual_failure_allowed=False,
    )
    if args.describe:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    normal40 = normal_root / 'videophy40' / 'scores.json'
    normal60 = normal_root / 'full60' / 'videophy60' / 'scores.json'
    if not normal40.is_file() or not normal60.is_file():
        raise FileNotFoundError(
            'The same-checkpoint normal 40/60 scores are required for the paired report')

    job = workspace / 'reports/jobs' / os.getenv('DET_EXPERIMENT_ID', 'local')
    job.mkdir(parents=True, exist_ok=True)
    gpu_guard_ada(job)
    plan['checkpoint_sha256'] = sha256_file(checkpoint)
    atomic_json(plan, job / 'plan.json')
    atomic_json(plan, output / 'ablation_plan.json')
    python = [sys.executable, '-I', '-B', '-u']

    def stage(name, command, env=None):
        atomic_json(dict(status=name, **plan), job / 'status.json')
        run_stage(command, job / f'{name}.log', env)

    if not args.skip_generation:
        stage('original40_generation', [
            *python, str(ROOT / 'infer.py'), '--checkpoint', str(checkpoint),
            '--output', str(output), '--suite', 'videophy40',
            '--cases', *main_ids, '--c-off',
        ])
        stage('extra20_generation', [
            *python, str(ROOT / 'infer.py'), '--checkpoint', str(checkpoint),
            '--output', str(output), '--suite', 'videophy60',
            '--cases', *extra, '--c-off',
        ])
        stage('paired16_generation', [
            *python, str(ROOT / 'infer.py'), '--checkpoint', str(checkpoint),
            '--output', str(output / 'paired16'), '--suite', 'videophy40',
            '--cases', *PAIRED, '--c-off',
        ])

    def score(name, folder):
        stage(name, [
            '/home/liuzhirui/miniconda3/envs/physvid/bin/python',
            '-I', '-B', '-u',
            str(bootstrap.BASE / 'tools/evaluate_videophy2.py'), str(folder),
        ], evaluator_environment())

    if not args.skip_scoring:
        score('original40_scoring', output / 'videophy40')
        score('extra20_scoring', output / 'videophy60')
        score('paired16_scoring', output / 'paired16' / 'videophy40')

    merge = job / 'merge.json'
    atomic_json(dict(
        checkpoint=str(checkpoint),
        completed_part=str(output / 'videophy40'),
        additional_part=str(output / 'videophy60'),
        merge_target=str(output / 'full60' / 'videophy60'),
        seed=42, gamma=5, c_off=True,
    ), merge)
    stage('merge60', [*python, str(ROOT / 'merge60.py'), str(merge)])
    stage('main_report', [
        *python, str(ROOT / 'reports.py'),
        '--output', str(output / 'main_scores.json'),
        '--folders', str(output / 'videophy40'),
        str(output / 'full60' / 'videophy60'),
    ])
    stage('pwca_only_report', [
        *python, str(ROOT / 'summarize_pwca_only.py'),
        '--root', str(output), '--normal-root', str(normal_root),
        '--output', str(output / 'pwca_only_summary.json'),
    ])
    stage('visual_review_material', [
        *python, str(ROOT / 'visual_review.py'), '--root', str(output),
    ])
    atomic_json(dict(
        status='pending_actual_video_review', eligible=False,
        reason='Inference ablation only; no WMB or Physics-IQ submission '
               'without independent gains and visual acceptance',
    ), output / 'cross_benchmark_gate.json')
    atomic_json(dict(status='pwca_only_evaluation_completed', **plan),
                job / 'status.json')


if __name__ == '__main__':
    main()
