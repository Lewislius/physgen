"""Original fixed prompts and unchanged, persisted whole-video inputs."""
from pathlib import Path

from experiments.physical_content_r20i11.evaluation_inputs import (
    PAIRED, protocol, load_case, make_plan as previous_plan)


def make_plan(cfg, reference, cases, checkpoint, suite, mode, *, checkpoint_step=400):
    plan = previous_plan(cfg, reference, cases, checkpoint, suite, mode,
                         checkpoint_step=checkpoint_step)
    plan['conditioning'] = (
        'Complete reasoning read separately; scene-grounded visual FFN change '
        'enters the same native block before its video attention.')
    plan['model']['source'] = str(Path(__file__).resolve().parent)
    plan['native_caption_training_views'] = cfg['train']['native_caption_views']['variants']
    plan['native_caption_evaluation_view'] = 'original_complete_evaluation_prompt'
    plan['raw_reasoning_read_added_to_hidden'] = False
    return plan
