"""Check actual entry imports, existing official scores and generation recovery."""
import ast
import copy
import importlib
import json
from pathlib import Path
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.physical_content_r20i12 import infer
from experiments.physical_content_r20i12.evaluate_run import CONTROLS, stages, release_generation_gpu
from experiments.physical_content_r20i11.evaluate import completed_rows
from experiments.physical_content_r20i7.evaluate import aggregate


def main():
    folder = ROOT/'experiments/physical_content_r20i12'
    for name in ('train', 'run_candidate', 'check_full_model', 'infer',
                 'evaluate_run', 'evaluate', 'quality_preview', 'evaluation_inputs'):
        path = folder/(name+'.py')
        ast.parse(path.read_text(), filename=str(path))
        importlib.import_module('experiments.physical_content_r20i12.'+name)
    cfg = json.loads((folder/'configs/candidate.json').read_text())
    infer.validate_config(cfg)
    assert list(CONTROLS) == cfg['evaluation']['controls']
    assert len(stages()) == 7 and sum(s['mode'] != 'normal' for s in stages()) == 5
    existing = ROOT/('experiments/physical_content_r20i10/runs/'
        'fresh400_1600_joint_blk96_20261127T185145Z/evaluation/controls/off')
    previous_plan = json.loads((existing/'manifest.json').read_text())
    rows = completed_rows(existing, previous_plan)
    expected = json.loads((existing/'scores.json').read_text())['summary']
    actual = aggregate(rows, previous_plan['evaluation']['joint_threshold'])
    assert all(actual[key] == expected[key] for key in actual)
    reference, cases = infer.protocol('videophy40', ['VP002', 'VP004'])
    old_build = infer.build_runtime

    def forbidden_build(*args, **kwargs):
        raise AssertionError('A complete generation must not reload foundations')

    try:
        infer.build_runtime = forbidden_build
        with tempfile.TemporaryDirectory(prefix='it12_evaluation_recovery_') as tmp:
            tmp = Path(tmp)
            checkpoint = tmp/'header_fixture.pt'
            # Header-only fixture. It is not presented as a trained checkpoint
            # and cannot generate any new frames.
            record = dict(model=dict(model_recipe=dict(runtime_configuration=cfg)),
                train=cfg['train'], loss=cfg['loss'], update=400, cursor=1600,
                test_fixture_only=True)
            torch.save(record, checkpoint)
            wrong = copy.deepcopy(record)
            wrong['cursor'] = 1596
            try:
                infer.checkpoint_config(wrong)
            except ValueError:
                pass
            else:
                raise AssertionError('Reject an incomplete training cursor')
            for mode in ('normal', 'reasoning_swapped'):
                destination = tmp/mode
                plan = infer.make_plan(cfg, reference, cases, checkpoint,
                    'videophy40', mode, checkpoint_step=400)
                destination.mkdir()
                (destination/'manifest.json').write_text(json.dumps(plan))
                assert plan['revision'] == cfg['version']
                assert plan['native_caption_evaluation_view'] == 'original_complete_evaluation_prompt'
                for index, case in enumerate(cases):
                    donor = cases[(index + 1) % len(cases)] if mode == 'reasoning_swapped' else None
                    target = destination/'cases'/case['id']
                    target.mkdir(parents=True)
                    # Real historical videos are filesystem-recovery fixtures,
                    # not falsely labeled as actual generated IT12 evidence.
                    (target/'planned.mp4').symlink_to(existing/'cases'/case['id']/'planned.mp4')
                    identity = infer.case_identity(plan, case, donor)
                    (target/'planned.json').write_text(json.dumps(identity))
                owners = infer.generate_checkpoint(checkpoint, destination,
                    'videophy40', mode, ['VP002', 'VP004'])
                assert owners == (None, None, None)
                status = json.loads((destination/'generation_status.json').read_text())
                assert status['reused_complete_generation'] and not status['model_loaded']
                identity['sampling'] = dict(identity['sampling'], cfg=99.)
                try:
                    infer.completed_video(target/'planned.mp4', identity)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Do not reuse another sampling condition')
    finally:
        infer.build_runtime = old_build
    # The CPU fixture checks normal/error ownership and dtype preservation.
    # Actual CUDA moves and full-size decoder memory remain GPU validation.
    model, decoder = torch.nn.Linear(3, 4).float(), torch.nn.Linear(4, 2).bfloat16()
    before = [(p.detach().clone(), p.dtype, p.device) for m in (model, decoder) for p in m.parameters()]
    for fail in (False, True):
        try:
            with release_generation_gpu(model, decoder):
                if fail:
                    raise RuntimeError('Fixture scorer failure')
        except RuntimeError:
            assert fail
        for (value, dtype, device), parameter in zip(before,
                [p for m in (model, decoder) for p in m.parameters()]):
            assert parameter.dtype == dtype and parameter.device == device
            torch.testing.assert_close(value, parameter, atol=0, rtol=0)
    report = dict(status='passed_actual_entry_and_existing_evaluation_recovery',
        model_schema=cfg['version'], production_imports=8, unchanged_official_score_summary=True,
        actual_existing_case_scores=len(rows), completed_normal_and_swap_skip_foundations=True,
        corrupted_cursor_and_changed_sampling_rejected=True,
        source_model_path_correct=True, normal_videos=60, control_videos=80,
        native_dtype_preserved_in_CPU_owner_fixture=True,
        actual_GPU_offload_checked=False, header_fixture_only=True,
        new_generated_videos=0, formal_training_submitted=False, efficacy_proven=False)
    (folder/'reports/pipeline_integration_check.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
