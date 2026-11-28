"""Verify the selected protocol against the actual historical submission."""
import ast
import json
import math
from pathlib import Path

from training_protocol import condition_schedule, lr_multiplier, select_conditions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run():
    arms = condition_schedule()
    assert len(arms) == 1600 and arms.count('joint') == 1520 and arms.count('joint_null') == 80
    assert set(arms[:800]) == {'joint'}
    assert arms == condition_schedule()
    own, empty = {'relations': ['A material responds to a force.']}, {'relations': ['']}
    caption, null_caption = object(), object()
    assert select_conditions('joint', own, caption, empty, null_caption) == (own, caption)
    assert select_conditions('joint_null', own, caption, empty, null_caption) == (empty, null_caption)
    try:
        select_conditions('text_only', own, caption, empty, null_caption)
    except ValueError:
        pass
    else:
        raise AssertionError('Obsolete text-only arm was silently accepted')

    historical = ROOT/'experiments/physical_content_r20i7/submissions/fresh400_1600_blk96_20261124T114241Z/source/experiments/physical_content_r20i7/physical_content/training.py'
    tree = ast.parse(historical.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'lr_multiplier')
    module = ast.Module(body=[function], type_ignores=[])
    scope = {'math': math}
    exec(compile(module, str(historical), 'exec'), scope)
    cfg = json.loads((ROOT/'experiments/physical_content_r20i7/runs/fresh400_1600_blk96_20261124T114241Z/config.json').read_text())
    largest = 0.
    for update in range(1, 401):
        for native, role in ((True, 'wan_video_lora'), (False, 'physics_write')):
            actual = lr_multiplier(update, native_lora=native)
            expected = scope['lr_multiplier'](cfg['train'], role, update)
            largest = max(largest, abs(actual-expected))
    assert largest == 0.
    report = {'status': 'candidate_protocol_checked',
              'scope': 'Condition selection and learning-rate contracts; not completed training',
              'dataset_count': 1600, 'effective_batch': 4, 'updates': 400,
              'stages': {'physical_only': [1, 200], 'joint': [201, 400]},
              'conditions': {'joint': 1520, 'joint_null': 80, 'text_only': 0, 'reasoning_only': 0},
              'null_examples_only_when_native_lora_can_train': True,
              'matches_original1600_it7_lr_schedule_max_error': largest,
              'two_step_rollout_in_active_protocol': False,
              'first_step_joint_training_in_active_protocol': False,
              'new_training_submitted': False}
    (HERE/'protocol_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
