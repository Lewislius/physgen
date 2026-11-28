"""Read actual persisted evaluation inputs; no model, video generation or score.

Checks the R-only interface against the unchanged native text/noise/time and
official scoring protocol, including a real complete-source donor swap.
"""
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.physical_content_r20i8.physical_content.conditions import (
    SourceConditionTokenizer, swap_reasoning)
from experiments.physical_content_r20i8.evaluation_inputs import (
    protocol, load_case, make_plan)
from experiments.physical_content_r20i8.physical_content.model import SourcePhysicalWan
from experiments.physical_content_r20i7.evaluation_inputs import load_case as old_load_case


def main():
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    cfg = json.loads((ROOT/'analysis/r20it7_parallel_ffn_20261125/candidate.json').read_text())
    # An in-memory input/manifest fixture, not a new formal training config.
    cfg['version'] = SourcePhysicalWan.schema
    reference, cases = protocol('videophy40', selected=['VP002', 'VP004'])
    target, donor = [load_case(case, cfg, device='cpu') for case in cases]
    unchanged = old_load_case(cases[0], cfg, device='cpu')
    for name in ('text', 'null_text', 'noise', 'video_times'):
        torch.testing.assert_close(target[name], unchanged[name], atol=0, rtol=0)
    assert target['noise'].shape == (1, 48, 21, 30, 52)
    forbidden = {'caption', 'words', 'request_words', 'request_word_strings',
                 'reasoning_encoding_caption', 'reasoning_encoding_duration'}
    assert not forbidden.intersection(target['evidence'])
    assert not forbidden.intersection(donor['evidence'])
    assert target['evidence']['relations'] == unchanged['evidence']['relations']
    torch.testing.assert_close(target['evidence']['native_condition'],
        unchanged['evidence']['native_condition'], atol=0, rtol=0)
    assert not any(str(line).strip() for line in target['null_evidence']['relations'])

    tokenizer = AutoTokenizer.from_pretrained(
        cfg['paths']['qwen_checkpoint'], local_files_only=True)
    encode = SourceConditionTokenizer(tokenizer, device='cpu')
    original_text, original_times, original_noise = (
        target[name].clone() for name in ('text', 'video_times', 'noise'))
    swapped = swap_reasoning(target['evidence'], donor['evidence'])
    assert swapped['relations'] == donor['evidence']['relations']
    assert swapped['source_sample'] == 'VP004'
    assert swapped['reasoning_source_sample'] == 'VP004'
    assert not forbidden.intersection(swapped)
    torch.testing.assert_close(swapped['native_condition'],
        donor['evidence']['native_condition'], atol=0, rtol=0)
    swapped_tokens, donor_tokens = encode(swapped), encode(donor['evidence'])
    torch.testing.assert_close(swapped_tokens.input_ids, donor_tokens.input_ids, atol=0, rtol=0)
    torch.testing.assert_close(swapped_tokens.word_indices, donor_tokens.word_indices, atol=0, rtol=0)
    for name, before in (('text', original_text), ('video_times', original_times),
                         ('noise', original_noise)):
        torch.testing.assert_close(target[name], before, atol=0, rtol=0)
    assert encode(target['null_evidence']) is None
    try:
        swap_reasoning(target['evidence'], target['null_evidence'])
    except ValueError:
        pass
    else:
        raise AssertionError('A pure R swap silently became a null-condition comparison')

    checkpoint = HERE/'NOT_SUBMITTED'/'step0400.pt'
    for mode in (*SourcePhysicalWan.modes, 'reasoning_swapped'):
        plan = make_plan(cfg, reference, cases, checkpoint, 'videophy40', mode)
        assert plan['fps'] == 24 and plan['checkpoint_step'] == 400
        assert plan['sampling']['cfg'] == 5 and plan['sampling']['steps'] == 50
        assert plan['sampling']['shift'] == 5 and plan['sampling']['best_of_n'] == 1
        assert plan['evaluation'] == reference['evaluation']
        assert plan['cached_Qwen_feature_values_used'] is False
        assert plan['physical_source_encoding_enabled'] == (mode != 'off')
        assert plan['source_adapters_enabled'] == (mode not in ('off', 'physical_source_adapters_off'))
        assert plan['native_caption_adapters_enabled'] == (mode != 'caption_adapters_off')
        assert plan['native_caption_adaptation'] == dict(targets=['q','k'],rank=16,
                                                       alpha=16,value_output_frozen=True)
        assert plan['model']['source'] == str(HERE)
        if mode == 'reasoning_swapped':
            assert 'no cached donor-request representations' in plan['swap_scope']
        else:
            assert plan['swap_scope'] is None
    report = dict(status='passed_actual_cached_evaluation_input_interface',
        cases=['VP002', 'VP004'], native_text_noise_and_times_bitwise_unchanged=True,
        complete_R_and_native_word_anchors_unchanged=True,
        cached_Qwen_and_request_fields_absent_at_physical_input=True,
        pure_R_swap_uses_actual_donor_text_and_native_words=True,
        donor_identity_metadata_matches_actual_swapped_source=True,
        target_caption_noise_and_video_times_unchanged_after_swap=True,
        null_donor_swap_rejected=True, original_IT6_two_pass_CFG5_policy=True,
        original_official_evaluator_protocol_unchanged=True,
        all_source_mode_manifest_semantics_checked=True,
        new_formal_configuration_or_training_created=False,
        model_or_new_features_loaded=False, new_videos_or_scores_generated=False,
        quality_or_PC_SA_gain_proven=False)
    (HERE/'reports/evaluation_input_checks.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
