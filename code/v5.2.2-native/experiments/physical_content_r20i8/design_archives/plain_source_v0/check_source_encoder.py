"""Necessary source-encoder ownership/precision checks, not a quality test.

Uses the actual installed Qwen3-VL text implementation with a small random
configuration on CPU, including BF16 base weights and checkpointed backward.
No foundation checkpoint, training cache or GPU job is modified.
"""
import copy
import json
from pathlib import Path
import sys

import torch
from torch import nn
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextConfig, Qwen3VLTextModel)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from source_encoder import (ReasoningPhysicalExtractor, PhysicalLanguageAdapter,
                            FrozenProjection, ReasoningTokenizer)


def foundation():
    config = Qwen3VLTextConfig(hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, vocab_size=128, attention_dropout=0., use_cache=False,
        rope_scaling={'rope_type': 'default', 'mrope_section': [1, 1, 2],
                      'mrope_interleaved': True})
    config._attn_implementation = 'sdpa'
    return Qwen3VLTextModel(config).to(dtype=torch.bfloat16)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(112508)
    original = foundation()
    frozen_state = {n:p.detach().clone() for n,p in original.named_parameters()}
    extractor = ReasoningPhysicalExtractor(original, tail_layers=2, rank=4, alpha=4)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    word_indices = torch.tensor([1, 2, 4, 6, 7])
    extractor.eval()
    with torch.no_grad():
        unadapted = extractor(ids, word_indices, adapters_enabled=False)
        outputs = extractor(ids, word_indices)
    for actual, reference in zip(outputs, unadapted):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        assert actual.shape == (1, 5, 32) and actual.dtype == torch.float32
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
        words = extractor(ids, word_indices)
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
        changed = extractor(ids, word_indices)
        reference = extractor(ids, word_indices, adapters_enabled=False)
    actual_changes = [float((a-b).abs().max()) for a,b in zip(changed, outputs)]
    assert actual_changes[2] > 0 and all(v == 0 for i,v in enumerate(actual_changes) if i != 2)
    for original_output, current in zip(unadapted, reference):
        torch.testing.assert_close(original_output, current, atol=0, rtol=0)
    for name, param in original.named_parameters():
        assert not param.requires_grad and param.grad is None
        torch.testing.assert_close(param, frozen_state[name], atol=0, rtol=0)

    # Save/restore only actual learned state; aliases of immutable foundations
    # do not hide or merge the independently trained adapter banks.
    learned = {n:p.detach().clone() for n,p in extractor.named_parameters() if p.requires_grad}
    second_base = foundation(); second_base.load_state_dict(frozen_state)
    restored = ReasoningPhysicalExtractor(second_base, tail_layers=2, rank=4, alpha=4).eval()
    names = dict(restored.named_parameters())
    assert set(learned) == {n for n,p in names.items() if p.requires_grad}
    with torch.no_grad():
        for name,value in learned.items(): names[name].copy_(value)
        replay = restored(ids, word_indices)
    for expected, actual in zip(changed, replay):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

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
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    tokenize = ReasoningTokenizer(tokenizer, device='cpu')
    relations = ['The ball contacts the floor.', 'Elastic deformation precedes rebound.']
    sample = dict(relations=relations, word_strings=' '.join(relations).split(),
                  caption='A red ball in a room')
    token_ids, actual_indices = tokenize(sample)
    changed_caption = copy.deepcopy(sample); changed_caption['caption'] = 'Unrelated underwater scene'
    same_ids, same_indices = tokenize(changed_caption)
    assert torch.equal(token_ids, same_ids) and torch.equal(actual_indices, same_indices)
    assert actual_indices.numel() == len(sample['word_strings'])
    report = dict(status='passed_source_module_checks_only', formal_training_submitted=False,
        actual_full_size_gpu_check=False, video_quality_or_PC_SA_evidence=False,
        private_bank_changes=actual_changes, three_step_gradients=gradient_records,
        frozen_foundation_unchanged=True, checkpoint_recomputation_bank_safe=True,
        actual_BF16_tiny_increment_preserved=float((actual-native_output).detach().abs().max()),
        source_tokenizer_request_invariant=True,
        learned_source_parameters=sum(p.numel() for p in extractor.parameters() if p.requires_grad))
    output = Path(__file__).with_name('source_encoder_checks.json')
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
