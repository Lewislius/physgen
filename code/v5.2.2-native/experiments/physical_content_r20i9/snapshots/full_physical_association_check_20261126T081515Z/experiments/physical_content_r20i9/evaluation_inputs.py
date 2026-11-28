"""Existing fixed protocol with explicit online R-only condition provenance.

This is an unsubmitted integration entry, not a new evaluation request. The
current MQ run continues to use its own immutable inputs and manifests.
"""
from pathlib import Path

from experiments.physical_content_r20i7.evaluation_inputs import (
    PAIRED, protocol, sampling_policy, load_case as load_existing_case,
    make_plan as make_existing_plan)
from experiments.physical_content_r20i9.physical_content.conditions import source_condition
from experiments.physical_content_r20i9.physical_content.model import SourcePhysicalWan
from experiments.physical_content_r20i9.physical_content.source_encoder import SOURCE_SCHEMA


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
        'frozen Qwen with shared64 MQ and independent physical enhancement; '
        'no cached Qwen/request feature values')
    plan['reasoning_encoding_context'] = (
        'current target request and actual target timestamp interval with full R; '
        'only actual reasoning word rows become values, no independent request values')
    plan['physical_source_schema'] = SOURCE_SCHEMA
    plan['physical_source_encoding_enabled'] = mode != 'off'
    plan['metaquery_enhancement_enabled'] = mode not in ('off', 'metaquery_off')
    plan['qwen_weight_updates'] = False
    plan['native_caption_adaptation'] = None
    plan['physical_reader_value_output'] = ('restored same-depth official initialization'
        if mode == 'physical_vo_initial' else 'learned independent full-width V/O')
    plan['cached_Qwen_feature_values_used'] = False
    plan['swap_scope'] = (
        'complete donor reasoning text and corresponding native reasoning-word anchors; '
        're-encoded under the same target request and target timestamp interval; '
        'target native caption, persisted noise and video times unchanged; '
        'no cached donor-request representations'
        if mode == 'reasoning_swapped' else None)
    return plan
