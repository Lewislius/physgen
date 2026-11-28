"""Reuse original fixed prompts, native inputs and persisted noise."""
from pathlib import Path
import json
from experiments.physical_content_r20i7.evaluation_inputs import (
    PAIRED, protocol, load_case as existing_case, make_plan as existing_plan)
from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition


def load_case(case, cfg, *, device='cuda'):
    record = json.loads((Path(case['prepared_inputs'])/'input.json').read_text())
    if record['prompt'] != case['caption'] or record['frames'] != 81 or record['fps'] != 24:
        raise ValueError('Actual cached native input differs from the original prompt/protocol')
    loaded = existing_case(case, cfg, device=device)
    loaded['evidence'] = source_condition(loaded['evidence'])
    loaded['null_evidence'] = source_condition(loaded['null_evidence'])
    return loaded


def make_plan(cfg, reference, cases, checkpoint, suite, mode, *, checkpoint_step=400):
    result = existing_plan(cfg, reference, cases, checkpoint, suite, mode)
    result.update(checkpoint_step=checkpoint_step,
        conditioning='complete original reasoning; online frozen Qwen; independent physical processing before the same native block',
        reasoning_encoding_context='reasoning only; no target or donor request features',
        swap_scope=('complete donor reasoning and matching native reasoning values; target caption/noise retained'
                    if mode == 'reasoning_swapped' else None),
        generation_prompt_variant='original', scoring_prompt_field='caption',
        phys_law_enabled=False, qwen_weight_updates=False,
        physical_source_encoding_enabled=mode != 'off')
    result['model']['source'] = str(Path(__file__).resolve().parent)
    return result
