"""Necessary source-encoder ownership/precision checks, not a quality test.

Uses the actual installed Qwen3-VL text implementation with a small random
configuration on CPU, including BF16 base weights and checkpointed backward.
No foundation checkpoint, training cache or GPU job is modified.
"""
import copy
from dataclasses import replace
import io
import json
from pathlib import Path
import sys

import torch
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextConfig, Qwen3VLTextModel)

sys.path.insert(0, str(Path(__file__).resolve().parent))
HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from experiments.physical_content_r20i8.physical_content.source_encoder import (ReasoningPhysicalExtractor, PhysicalLanguageAdapter,
                            FrozenProjection, ReasoningTokenizer, ReasoningTokens,
                            SOURCE_SCHEMA)


def foundation(vocab_size=128):
    config = Qwen3VLTextConfig(hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, vocab_size=vocab_size, attention_dropout=0., use_cache=False,
        rope_scaling={'rope_type': 'default', 'mrope_section': [1, 1, 2],
                      'mrope_interleaved': True})
    config._attn_implementation = 'sdpa'
    return Qwen3VLTextModel(config).to(dtype=torch.bfloat16)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(112508)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    original = foundation()
    frozen_state = {n:p.detach().clone() for n,p in original.named_parameters()}
    extractor = ReasoningPhysicalExtractor(original, tail_layers=2, rank=4, alpha=4,
                                           reading_instruction='',
                                           chat_template=tokenizer.chat_template)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    word_indices = torch.tensor([1, 2, 4, 6, 7])
    tokens = ReasoningTokens(ids, word_indices, torch.ones(8, dtype=torch.bool), '',
                             tokenizer.chat_template, 'Complete source reasoning fixture.')
    extractor.eval()
    with torch.no_grad():
        unadapted = extractor(tokens, adapters_enabled=False)
        outputs = extractor(tokens)
        empty_instruction_control = extractor(tokens, reading_instruction_enabled=False)
    for actual, reference in zip(outputs, unadapted):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        assert actual.shape == (1, 5, 32) and actual.dtype == torch.float32
    for actual, reference in zip(outputs, empty_instruction_control):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    for tail in extractor.tails:
        for j, layer in enumerate(tail):
            source = original.layers[extractor.prefix_layers+j]
            assert layer.self_attn.q_proj.base.weight is source.self_attn.q_proj.weight
    assert len({id(t[0].self_attn.q_proj.lora_b) for t in extractor.tails}) == 5

    # A lone bank's loss must never update a different bank, including during
    # checkpoint recomputation. The bridge models the sole zero content entry.
    extractor.train()
    bridge = nn.Linear(32, 24, bias=False)
    nn.init.zeros_(bridge.weight)
    optimizer = torch.optim.SGD([p for p in extractor.parameters() if p.requires_grad]
                               + list(bridge.parameters()), lr=.025)
    target = torch.randn(1, 5, 24)
    gradient_records = []
    for step in (1, 2, 3):
        optimizer.zero_grad(set_to_none=True)
        words = extractor(tokens)
        prediction = bridge(words[2])
        if step == 1:
            assert torch.count_nonzero(prediction) == 0
        (prediction-target).square().mean().backward()
        bank_gradients = []
        for tail in extractor.tails:
            values = [p.grad.square().sum() for p in tail.parameters()
                      if p.requires_grad and p.grad is not None]
            bank_gradients.append(float(torch.stack(values).sum().sqrt()) if values else 0.)
        assert all(value == 0 for i,value in enumerate(bank_gradients) if i != 2)
        assert float(bridge.weight.grad.norm()) > 0
        if step == 1: assert bank_gradients[2] == 0
        else: assert bank_gradients[2] > 0
        gradient_records.append(dict(step=step, private_banks=bank_gradients,
                                     source_entry=float(bridge.weight.grad.norm())))
        optimizer.step()
    extractor.eval()
    with torch.no_grad():
        changed = extractor(tokens)
        reference = extractor(tokens, adapters_enabled=False)
    actual_changes = [float((a-b).abs().max()) for a,b in zip(changed, outputs)]
    assert actual_changes[2] > 0 and all(v == 0 for i,v in enumerate(actual_changes) if i != 2)
    for original_output, current in zip(unadapted, reference):
        torch.testing.assert_close(original_output, current, atol=0, rtol=0)
    for name, param in original.named_parameters():
        assert not param.requires_grad and param.grad is None
        torch.testing.assert_close(param, frozen_state[name], atol=0, rtol=0)

    # Save/restore only actual learned state; aliases of immutable foundations
    # do not hide or merge the independently trained adapter banks.
    buffer = io.BytesIO()
    torch.save(extractor.learned_checkpoint(), buffer)
    buffer.seek(0)
    learned = torch.load(buffer, map_location='cpu', weights_only=True)
    second_base = foundation(); second_base.load_state_dict(frozen_state)
    restored = ReasoningPhysicalExtractor(second_base, tail_layers=2, rank=4, alpha=4,
                                          reading_instruction='',
                                          chat_template=tokenizer.chat_template).eval()
    restored.load_learned_checkpoint(learned)
    with torch.no_grad():
        replay = restored(tokens)
    for expected, actual in zip(changed, replay):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # A weights-only load must not silently reuse weights with a different
    # reading task, tokenizer format, or missing private depth. Validate before
    # copying, so rejection leaves the existing learned state intact.
    bad_recipe = copy.deepcopy(learned)
    bad_recipe['source_recipe']['reading_instruction'] = 'different task'
    bad_bank = copy.deepcopy(learned)
    bad_bank['parameters'].pop(next(iter(bad_bank['parameters'])))
    bad_tensor = copy.deepcopy(learned)
    bad_tensor['parameters'][next(iter(bad_tensor['parameters']))] = torch.full((1,), float('nan'))
    for invalid in (bad_recipe, bad_bank, bad_tensor):
        try:
            restored.load_learned_checkpoint(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('A mismatched source checkpoint was accepted')
    for name, parameter in restored.named_parameters():
        if parameter.requires_grad:
            torch.testing.assert_close(parameter, learned['parameters'][name], atol=0, rtol=0)

    # All word queries need the entire explanation, including later clauses.
    # The frozen prefix's earlier-word state stays causal and unchanged.
    captured_inputs = []
    def capture_prefix(module, args, kwargs):
        captured_inputs.append(args[0][:, :ids.shape[1]].detach().clone())
        actual_positions = kwargs['position_ids']
        assert torch.equal(actual_positions,
                           torch.arange(ids.shape[1]+word_indices.numel())[None])
    handle = extractor.tails[0][0].register_forward_pre_hook(capture_prefix, with_kwargs=True)
    future_ids = ids.clone(); future_ids[0, -1] = 29
    with torch.no_grad():
        contextual_before = extractor(tokens)
        contextual_after = extractor(replace(tokens, input_ids=future_ids))
    handle.remove()
    torch.testing.assert_close(captured_inputs[0][:, :7], captured_inputs[1][:, :7], atol=0, rtol=0)
    future_context_change = float((contextual_before[0][:, 0]-contextual_after[0][:, 0]).abs().max())
    assert future_context_change > 0

    # A query cannot become another query's shortcut value. Perturb only one
    # query's initial state; original memory and all other queries must agree.
    prefix_outputs = []
    def capture_memory(module, args, output):
        prefix_outputs.append(output[:, :ids.shape[1]].detach().clone())
    last = extractor.tails[0][-1].register_forward_hook(capture_memory)
    with torch.no_grad():
        clean_query_outputs = extractor(tokens)
    def change_one_query(module, args):
        value = args[0].clone()
        value[:, ids.shape[1]] += torch.linspace(-.2, .2, value.shape[-1])
        return (value, *args[1:])
    first = extractor.tails[0][0].register_forward_pre_hook(change_one_query)
    with torch.no_grad():
        perturbed_query_outputs = extractor(tokens)
    first.remove(); last.remove()
    torch.testing.assert_close(prefix_outputs[0], prefix_outputs[1], atol=0, rtol=0)
    assert float((clean_query_outputs[0][:, 0]-perturbed_query_outputs[0][:, 0]).abs().max()) > 0
    torch.testing.assert_close(clean_query_outputs[0][:, 1:], perturbed_query_outputs[0][:, 1:],
                               atol=0, rtol=0)
    for bank in range(1, 5):
        torch.testing.assert_close(clean_query_outputs[bank], perturbed_query_outputs[bank],
                                   atol=0, rtol=0)
    body_mask = torch.tensor([False, False, True, True, True, True, True, True])
    scope = extractor.source_query_mask(body_mask, word_indices.numel())
    assert not bool(torch.isfinite(scope[0, 0, 8:, :2]).any())
    assert bool(torch.isfinite(scope[0, 0, 8:, 2:8]).all())
    assert not bool(torch.isfinite(scope[0, 0, 8:, 8:]).any())
    try: extractor(replace(tokens, reading_instruction='A different unsaved task'))
    except ValueError: pass
    else: raise AssertionError('Train/inference source instruction drift was accepted')
    try: extractor(replace(tokens, chat_template='A different unsaved chat template'))
    except ValueError: pass
    else: raise AssertionError('Train/inference tokenizer-template drift was accepted')

    native = nn.Linear(2, 2, bias=False).to(dtype=torch.bfloat16)
    with torch.no_grad(): native.weight.fill_(1.)
    precise = PhysicalLanguageAdapter(native, rank=2, alpha=2)
    with torch.no_grad():
        precise.lora_a.fill_(1.); precise.lora_b.fill_(1e-5)
    x = torch.ones(1, 2, dtype=torch.bfloat16)
    with torch.autocast('cpu', dtype=torch.bfloat16): actual = precise(x)
    native_output = FrozenProjection(native)(x)
    assert float((actual-native_output).detach().abs().max()) > 0
    assert torch.equal(actual.to(torch.bfloat16), native_output.to(torch.bfloat16))

    # Use the installed local tokenizer as well: retain the entire supplied
    # reasoning and ignore a caption-field perturbation by construction.
    tokenize = ReasoningTokenizer(tokenizer, device='cpu')
    relations = ['The ball contacts the floor.', 'Elastic deformation precedes rebound.']
    sample = dict(relations=relations, word_strings=' '.join(relations).split(),
                  caption='A red ball in a room')
    actual_tokens = tokenize(sample)
    changed_caption = copy.deepcopy(sample); changed_caption['caption'] = 'Unrelated underwater scene'
    same_tokens = tokenize(changed_caption)
    for field in ('input_ids', 'word_indices', 'reasoning_mask'):
        assert torch.equal(getattr(actual_tokens, field), getattr(same_tokens, field))
    assert actual_tokens.word_indices.numel() == len(sample['word_strings'])
    assert bool(actual_tokens.reasoning_mask[actual_tokens.word_indices].all())
    assert int((~actual_tokens.reasoning_mask).sum()) > 0
    decoded = tokenizer.decode(actual_tokens.input_ids[0], skip_special_tokens=False)
    assert '<|im_start|>system' in decoded and '<|im_start|>user' in decoded
    assert decoded.endswith('<|im_start|>assistant\n')
    # Neither template footer nor role rows can become direct source keys.
    footer = tokenize.tokenizer.apply_chat_template(
        [dict(role='system', content=tokenize.reading_instruction),
         dict(role='user', content='\x00')],
        tokenize=False, add_generation_prompt=True).partition('\x00')[-1]
    raw = tokenizer(decoded, add_special_tokens=False, return_offsets_mapping=True)
    body_end = len(decoded)-len(footer)
    body_start = decoded.index('\n'.join(relations))
    for enabled, (start, end) in zip(actual_tokens.reasoning_mask, raw['offset_mapping']):
        if bool(enabled): assert start < body_end and end > body_start
    for role_token in ('<|im_start|>', '<|im_end|>'):
        role_id = tokenizer.convert_tokens_to_ids(role_token)
        assert not bool(actual_tokens.reasoning_mask[
            actual_tokens.input_ids[0] == role_id].any())
    actual_scope = extractor.source_query_mask(actual_tokens.reasoning_mask,
                                               actual_tokens.word_indices.numel())
    source_length = actual_tokens.input_ids.shape[1]
    assert not bool(torch.isfinite(actual_scope[0, 0, source_length:,
        :source_length][:, ~actual_tokens.reasoning_mask]).any())
    without_instruction = ReasoningTokenizer(tokenizer, device='cpu', reading_instruction='')(sample)
    blank_decoded = tokenizer.decode(without_instruction.input_ids[0], skip_special_tokens=False)
    assert blank_decoded.startswith('<|im_start|>system\n<|im_end|>')
    assert blank_decoded.endswith('<|im_start|>assistant\n')
    assert without_instruction.word_indices.numel() == actual_tokens.word_indices.numel()
    report = dict(status='passed_source_module_checks_only', formal_training_submitted=False,
        schema=SOURCE_SCHEMA,
        actual_full_size_gpu_check=False, video_quality_or_PC_SA_evidence=False,
        private_bank_changes=actual_changes, three_step_gradients=gradient_records,
        frozen_foundation_unchanged=True, checkpoint_recomputation_bank_safe=True,
        actual_BF16_tiny_increment_preserved=float((actual-native_output).detach().abs().max()),
        future_R_affects_earlier_word_query=future_context_change,
        queries_cannot_change_other_queries_or_source=True,
        reading_instruction_recipe_checked=True,
        official_chat_template_recipe_checked=True,
        source_body_excludes_role_and_assistant_prefix=True,
        instruction_off_keeps_same_role_wrapper=True,
        learned_checkpoint_weights_only_roundtrip=True,
        mismatched_recipe_or_private_state_rejected_without_mutation=True,
        source_tokenizer_request_invariant=True,
        learned_source_parameters=sum(p.numel() for p in extractor.parameters() if p.requires_grad))
    output = HERE/'reports/source_encoder_checks.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))

    # Verify the new source-body offsets against a small existing-data sample,
    # including all three already approved repairs; no feature recomputation.
    project = ROOT
    sys.path.insert(0, str(project))
    from experiments.physical_content_r20i7.physical_content.data import TrainingData, CachedReasoning
    registry = json.loads((project/'analysis/r20it7_parallel_ffn_20261125/submissions/latest_formal.json').read_text())
    cfg = json.loads(Path(registry['config']).read_text())
    data, cache = TrainingData(cfg), CachedReasoning(cfg, device='cpu')
    selected = {data.rows[i]['id'] for i in (0,1,2,3,4,5,6,7,255,511,767,1023,1279,1535,1599)}
    selected |= cache.reviewed_samples
    rows = []
    for row in data.rows:
        if row['id'] not in selected: continue
        evidence = cache.input(row)
        source = tokenize(evidence)
        assert source.word_indices.numel() == evidence['native_condition'].shape[0]
        assert bool(source.reasoning_mask[source.word_indices].all())
        unchanged = tokenize(dict(evidence, caption='A changed caption only'))
        assert torch.equal(source.input_ids, unchanged.input_ids)
        rows.append(dict(sample=row['id'], words=source.word_indices.numel(),
                         tokens=source.input_ids.numel(), reviewed=row['id'] in cache.reviewed_samples))
    null = cache.input(data.rows[0], drop=True)
    try: tokenize(null)
    except ValueError: pass
    else: raise AssertionError('Do not execute an instruction-only source on joint-null')
    alignment = dict(status='passed_read_only_text_alignment', schema=extractor.source_recipe['schema'],
        samples=len(rows), rows=rows, all_reviewed3_included=True, features_reencoded=False,
        api_calls=0, cache_modified=False, formal_training_submitted=False)
    (HERE/'reports/source_alignment_checks.json').write_text(
        json.dumps(alignment, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in alignment.items() if k != 'rows'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
