"""R20 training and fixed VideoPhy2 40/60 and paired no-C 16 evaluation."""
from pathlib import Path
import argparse
import json
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap
from benchmark_inputs import reference
from physical_content.common import atomic_json, data_ready, gpu_guard, load_config
from pipeline import evaluator_environment, run_stage
from pwca_ablation import gpu_guard_ada

ROOT = Path(__file__).resolve().parent
PAIRED = ['VP002','VP004','VP005','VP009','VP010','VP013','VP015','VP016',
          'VP017','VP018','VP024','VP025','VP026','VP027','VP034','VP038']
CONTROLS = ['no_c']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    parser.add_argument('--skip-train', action='store_true')
    parser.add_argument('--checkpoint-step', type=int,
                        help='Evaluate a saved optimizer step without training')
    args = parser.parse_args()
    cfg = load_config(args.config, require_paths=True)
    controls = CONTROLS
    run = Path(cfg['paths']['run_dir'])
    total = cfg['train']['max_updates']
    saved_step = args.checkpoint_step
    step = total if saved_step is None else saved_step
    if not 1 <= step <= total:
        parser.error(f'--checkpoint-step must be between 1 and {total}')
    checkpoint = run / f'step{step:04d}.pt'
    if saved_step is not None and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    # Output stays in the workspace, including when the code lives in a snapshot.
    workspace = run.parent.parent
    output = workspace / 'inference_outputs' / run.name / f'{checkpoint.stem}_seed42'
    protocol = reference()
    extra = protocol['extra_ids']
    primary = [case['id'] for case in protocol['cases'] if case['id'] not in extra]
    if (len(set(primary)), len(set(extra)), len(set(PAIRED))) != (40, 20, 16) or (
            set(primary) & set(extra) or not set(PAIRED) <= set(primary)):
        raise ValueError('Invalid fixed VideoPhy2 40/60/16 case selection')
    interface_steps = min(step, cfg['stages']['interface'])
    plan = dict(candidate=cfg['variant_id'], task=cfg['task'], source=str(ROOT),
                checkpoint=str(checkpoint), updates=step,
                stages=dict(interface=interface_steps, joint=step - interface_steps),
                training_samples=step * cfg['train']['effective_global_batch'],
                evaluation_only=args.skip_train or saved_step is not None,
                main_cases=primary, extra_cases=extra,
                paired_cases=PAIRED, controls=controls, output=str(output),
                automatic_next_candidate=False, automatic_cross_benchmark=False,
                cross_benchmark_requires='I2V40+60 gains over best matched references AND actual-video acceptance',
                catastrophic_visual_failure_allowed=False)
    if args.describe:
        print(json.dumps(plan, ensure_ascii=False, indent=2)); return
    job = workspace / 'reports/jobs' / os.getenv('DET_EXPERIMENT_ID', 'local')
    job.mkdir(parents=True, exist_ok=True)
    if saved_step is not None and os.getenv('GPU_POLICY') == 'ada-48g':
        gpu_guard_ada(job)
    else:
        gpu_guard(job)
    if cfg['status'] != 'ready_for_training':
        raise ValueError('Formal training requires the finalized configuration')
    atomic_json(plan, job / 'plan.json')
    python = [sys.executable, '-I', '-B', '-u']

    def stage(name, command, env=None):
        atomic_json(dict(status=name, **plan), job / 'status.json')
        run_stage(command, job / f'{name}.log', env)

    if saved_step is None:
        if not Path(cfg['paths']['interface']).is_file():
            stage('fit_interface', [*python, str(ROOT/'fit_interface.py'), '--config', str(args.config)])
        stage('prepare_inputs', [*python, str(ROOT/'prepare_inputs.py'), '--config', str(args.config)])
        data_ready(cfg)
        if not checkpoint.exists() and not args.skip_train:
            if not (run/'latest.pt').exists():
                stage('full_model_gradient_check', [*python, str(ROOT/'check_full_model.py'),
                      '--config', str(args.config), '--output', str(job/'full_model_check.json')])
            command = [*python, str(ROOT/'train.py'), '--config', str(args.config)]
            if (run/'latest.pt').exists():
                command += ['--resume', str(run/'latest.pt')]
            stage(f'train{total}', command)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    def score(name, folder):
        stage(name, ['/home/liuzhirui/miniconda3/envs/physvid/bin/python', '-I', '-B', '-u',
                     str(bootstrap.BASE/'tools/evaluate_videophy2.py'), str(folder)],
              evaluator_environment())

    infer = [*python, str(ROOT/'infer.py'), '--checkpoint', str(checkpoint),
             '--output', str(output)]
    if saved_step is not None:
        infer += ['--checkpoint-step', str(saved_step)]
    for name, suite, ids in [('original40','videophy40',primary), ('extra20','videophy60',extra)]:
        stage(name+'_generation', [*infer, '--suite', suite, '--cases', *ids])
        score(name+'_scoring', output/suite)
    # Preserve the extra20 separately; do not present it as full60.
    merge = job/'merge.json'
    atomic_json(dict(checkpoint=str(checkpoint), completed_part=str(output/'videophy40'),
                     additional_part=str(output/'videophy60'),
                     merge_target=str(output/'full60/videophy60'), seed=42, gamma=5), merge)
    stage('merge60', [*python, str(ROOT/'merge60.py'), str(merge)])
    stage('main_report', [*python, str(ROOT/'reports.py'), '--output', str(output/'main_scores.json'),
                         '--folders', str(output/'videophy40'), str(output/'full60/videophy60')])
    stage('visual_review_material', [*python, str(ROOT/'visual_review.py'), '--root', str(output)])
    atomic_json(dict(status='pending_actual_video_review', eligible=False,
                     reason='No WMB or Physics-IQ submission without both40/60 gains and visual acceptance'),
                output/'cross_benchmark_gate.json')
    atomic_json(dict(normal=str(output/'videophy40'), checkpoint=str(checkpoint),
                     task=cfg['task'], cases=PAIRED), output/'plan.json')
    control_args = (['--control-cache', cfg['paths']['control_cache']]
                    if cfg['task']=='i2v' else [])
    for mode in controls:
        stage(mode+'_generation', [*infer, '--suite', 'videophy40',
                                  '--controls', mode, '--cases', *PAIRED, *control_args])
        score(mode+'_scoring', output/'controls'/mode/'videophy40')
        stage('paired16_report', [*python, str(ROOT/'summarize_controls.py'), '--root', str(output)])
    atomic_json(dict(status='declared_videophy_evaluation_completed', **plan), job/'status.json')


if __name__ == '__main__':
    main()
