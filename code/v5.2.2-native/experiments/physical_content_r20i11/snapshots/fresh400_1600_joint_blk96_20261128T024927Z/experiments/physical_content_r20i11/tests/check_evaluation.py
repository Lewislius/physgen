"""Check actual score reuse and inference-resume metadata without GPU work."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i11 import infer
from experiments.physical_content_r20i11.evaluate import completed_rows
from experiments.physical_content_r20i7.evaluate import aggregate


def main():
    folder = ROOT / 'experiments/physical_content_r20i11'
    cfg = json.loads((folder / 'configs/candidate.json').read_text())
    existing = ROOT / ('experiments/physical_content_r20i10/runs/'
        'fresh400_1600_joint_blk96_20261127T185145Z/evaluation/controls/off')
    plan = json.loads((existing / 'manifest.json').read_text())
    rows = completed_rows(existing, plan)
    expected = json.loads((existing / 'scores.json').read_text())['summary']
    actual = aggregate(rows, plan['evaluation']['joint_threshold'])
    assert all(actual[key] == expected[key] for key in actual)
    reference, cases = infer.protocol('videophy40', ['VP002', 'VP004'])
    built = []
    previous_build, previous_argv = infer.build_runtime, sys.argv

    def forbidden_build(*args, **kwargs):
        built.append(True)
        raise AssertionError('Complete generation must not reload foundations')

    try:
        infer.build_runtime = forbidden_build
        with tempfile.TemporaryDirectory(prefix='it11_eval_resume_') as tmp:
            tmp = Path(tmp)
            checkpoint = tmp / 'fixture.pt'
            # A clearly labeled header fixture exercises only config and
            # resume metadata. It contains NO trained model parameters.
            torch.save(dict(model=dict(model_recipe=dict(runtime_configuration=cfg)),
                train=cfg['train'], loss=cfg['loss'], update=400, cursor=1600,
                test_fixture_only=True), checkpoint)
            for mode in ('normal', 'reasoning_swapped'):
                output = tmp / mode
                manifest = infer.make_plan(cfg, reference, cases, checkpoint,
                                           'videophy40', mode, checkpoint_step=400)
                output.mkdir()
                (output / 'manifest.json').write_text(json.dumps(manifest))
                for index, case in enumerate(cases):
                    donor = cases[(index + 1) % len(cases)] if mode == 'reasoning_swapped' else None
                    target = output / 'cases' / case['id']
                    target.mkdir(parents=True)
                    # Existing real videos are linked as filesystem fixtures;
                    # these are not represented as IT11-generated samples.
                    (target / 'planned.mp4').symlink_to(
                        existing / 'cases' / case['id'] / 'planned.mp4')
                    (target / 'planned.json').write_text(json.dumps(
                        infer.case_identity(manifest, case, donor)))
                sys.argv = ['infer.py', '--checkpoint', str(checkpoint),
                    '--output', str(output), '--suite', 'videophy40', '--mode', mode,
                    '--cases', 'VP002', 'VP004']
                infer.main()
                status = json.loads((output / 'generation_status.json').read_text())
                assert status['reused_complete_generation'] and not status['model_loaded']
                path = output / 'cases/VP002/planned.mp4'
                wrong = copy.deepcopy(infer.case_identity(manifest, cases[0],
                    cases[1] if mode == 'reasoning_swapped' else None))
                wrong['sampling'] = dict(wrong['sampling'], cfg=99.)
                try:
                    infer.completed_video(path, wrong)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Changed sampling cannot reuse a saved video')
    finally:
        infer.build_runtime, sys.argv = previous_build, previous_argv
    assert not built
    report = dict(status='passed_existing_score_and_generation_resume_integration',
        actual_existing_score_count=len(rows), same_official_summary=True,
        normal_and_swap_complete_generation_skip_foundation_loading=True,
        changed_sampling_rejected=True, fixture_checkpoint_has_no_model_parameters=True,
        new_videos_generated=0, full_size_checked=False, formal_training_submitted=False,
        quality_or_metric_improvement_proven=False)
    (folder / 'reports/evaluation_resume_check.json').write_text(
        json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
