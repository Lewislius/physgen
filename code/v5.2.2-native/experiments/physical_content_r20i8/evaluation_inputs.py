"""Existing fixed protocol with explicit online R-only condition provenance.

This is an unsubmitted integration entry, not a new evaluation request. The
current MQ run continues to use its own immutable inputs and manifests.
"""
from pathlib import Path

from experiments.physical_content_r20i7.evaluation_inputs import (
    PAIRED, protocol, sampling_policy, load_case as load_existing_case,
    make_plan as make_existing_plan)
from experiments.physical_content_r20i8.physical_content.conditions import source_condition
from experiments.physical_content_r20i8.physical_content.model import SourcePhysicalWan
from experiments.physical_content_r20i8.physical_content.source_encoder import SOURCE_SCHEMA


def load_case(case, cfg, *, device='cuda'):
    loaded = load_existing_case(case, cfg, device=device)
    loaded['evidence'] = source_condition(loaded['evidence'])
    loaded['null_evidence'] = source_condition(loaded['null_evidence'])
    return loaded


def make_plan(cfg, reference, cases, checkpoint, suite, mode):
    if cfg['version'] != SourcePhysicalWan.schema:
        raise ValueError('The evaluation must load the actual complete-source model recipe')
    if mode not in (*SourcePhysicalWan.modes, 'reasoning_swapped'):
        raise ValueError('Use an actual complete-source inference intervention')
    plan = make_existing_plan(cfg, reference, cases, checkpoint, suite, mode)
    plan['model']['source'] = str(Path(__file__).resolve().parent)
    plan['conditioning'] = (
        'original native caption plus complete unchanged reasoning; '
        'online pretrained word queries, no cached Qwen/request feature input')
    plan['reasoning_encoding_context'] = (
        'complete reasoning body with the saved source reading task/template; '
        'no target or donor caption in the physical language input')
    plan['physical_source_schema'] = SOURCE_SCHEMA
    plan['physical_source_encoding_enabled'] = mode != 'off'
    plan['reading_instruction_enabled'] = mode not in ('off', 'reading_instruction_off')
    plan['source_adapters_enabled'] = mode not in ('off', 'physical_source_adapters_off')
    plan['native_caption_adapters_enabled'] = mode != 'caption_adapters_off'
    plan['native_caption_adaptation'] = dict(targets=['q','k'],rank=16,alpha=16,
                                             value_output_frozen=True)
    plan['cached_Qwen_feature_values_used'] = False
    plan['swap_scope'] = (
        'complete donor reasoning text and corresponding native reasoning-word anchors; '
        'target native caption, persisted noise and video times unchanged; '
        'no cached donor-request representations'
        if mode == 'reasoning_swapped' else None)
    return plan
