"""Decision-relevant actual Qwen3 text-transformer query/interface checks."""
import copy
import json
from pathlib import Path
import sys
import types

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel
from metaqueries import FrozenMetaQueries, SourceRelationEnhancement, reasoning_prefix

wan_package = types.ModuleType('wan')
wan_package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan_package
from wan.modules.model import WanAttentionBlock
from parallel_ffn import ParallelPhysicalFFN, native_and_physical_ffn
from source_word_interaction import SourceWordInteraction


def tiny_qwen():
    config = Qwen3VLTextConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=128,
        rope_scaling={'rope_type': 'default', 'mrope_section': [1, 1, 2], 'mrope_interleaved': True},
        attention_dropout=0., use_cache=False)
    config._attn_implementation = 'sdpa'
    return Qwen3VLTextModel(config)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(112526)
    extractor = FrozenMetaQueries(tiny_qwen(), sites=5, queries_per_site=4).train()
    prefix = torch.tensor([[1, 2, 3, 4, 5, 6]])
    initial_backbone = {n: p.detach().clone() for n, p in extractor.backbone.named_parameters()}
    outputs = extractor(prefix)
    assert len(outputs) == 5 and all(o.shape == (1, 4, 32) for o in outputs)
    # Combined groups must equal five truly separate transformer forwards.
    with torch.no_grad():
        prefix_embeddings = extractor.backbone.get_input_embeddings()(prefix)
        separate_errors = []
        for bank, actual in zip(extractor.queries, outputs):
            individual = torch.cat((prefix_embeddings, bank[None]), 1)
            expected = extractor.backbone(inputs_embeds=individual, use_cache=False,
                                          return_dict=True).last_hidden_state[:, -4:]
            separate_errors.append(float((actual-expected).abs().max()))
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    outputs[2].square().sum().backward()
    bank_grads = [float(q.grad.norm()) if q.grad is not None else 0. for q in extractor.queries]
    assert bank_grads[2] > 0 and all(v == 0 for i, v in enumerate(bank_grads) if i != 2)
    assert all(p.grad is None and not p.requires_grad for p in extractor.backbone.parameters())
    # No different site's trainable query can alter another site's output.
    with torch.no_grad():
        extractor.queries[0].add_(.1*torch.randn_like(extractor.queries[0]))
        changed = extractor(prefix)
        assert float((changed[0]-outputs[0]).abs().max()) > 0
        for i in range(1, 5):
            torch.testing.assert_close(changed[i], outputs[i], atol=0, rtol=0)

    native = WanAttentionBlock(dim=24, ffn_dim=56, num_heads=3).requires_grad_(False)
    expert, reader = ParallelPhysicalFFN(native), SourceWordInteraction(native, 32)
    enhancement = SourceRelationEnhancement(32, heads=4)
    h, words, nwords = torch.randn(1, 9, 24), torch.randn(1, 7, 32), torch.randn(1, 7, 24)
    shift, scale, gate = [torch.randn(1, 1, 24) for _ in range(3)]
    target = torch.randn_like(h)
    learned = [p for m in (extractor, enhancement, reader, expert) for p in m.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(learned, lr=.05)
    updates = []
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        meta = extractor(prefix)[2]
        enhanced = enhancement(words, meta)
        read = reader(h, enhanced, nwords)
        result, baseline, delta = native_and_physical_ffn(native, expert, h, read, shift, scale, gate)
        if step == 1:
            torch.testing.assert_close(result, baseline, atol=0, rtol=0)
        (result-target).square().mean().backward()
        gradients = dict(query=float(extractor.queries[2].grad.norm()),
            content=float(reader.content.weight.grad.norm()),
            connector=float(enhancement.query_to_source.weight.grad.norm()),
            physical_ffn=float(expert.up.weight.grad.norm()))
        assert gradients['content'] > 0
        if step == 2:
            assert all(value > 0 for value in gradients.values())
        assert all(p.grad is None for p in extractor.backbone.parameters())
        updates.append(dict(step=step, gradients=gradients))
        optimizer.step()
    for name, p in extractor.backbone.named_parameters():
        torch.testing.assert_close(p, initial_backbone[name], atol=0, rtol=0)

    with torch.no_grad():
        zero = enhancement(torch.zeros_like(words), extractor(prefix)[2])
        torch.testing.assert_close(zero, torch.zeros_like(zero), atol=0, rtol=0)
        opposite = enhancement(words, extractor(prefix.flip(1))[2])
        original = enhancement(words, extractor(prefix)[2])
        prefix_sensitivity = float((opposite-original).norm())
        assert prefix_sensitivity > 0
    # Checkpoint recomputation must preserve frozen-LM input gradients.
    noncheckpointed = copy.deepcopy(extractor)
    noncheckpointed.backbone.gradient_checkpointing_disable()
    noncheckpointed.checkpointing = False
    noncheckpointed.eval()
    extractor.zero_grad(set_to_none=True)
    noncheckpointed.zero_grad(set_to_none=True)
    p, q = extractor(prefix)[1], noncheckpointed(prefix)[1]
    torch.testing.assert_close(p, q, atol=0, rtol=0)
    p.square().mean().backward(); q.square().mean().backward()
    for x, y in zip(extractor.queries, noncheckpointed.queries):
        torch.testing.assert_close(x.grad, y.grad, atol=0, rtol=0)
    example = dict(caption='A ball contacts the ground.', duration=3.333, relations=[
        'The ball falls.', 'Contact changes its subsequent motion.'])
    text = reasoning_prefix(example)
    assert all(s in text for s in example['relations']) and example['caption'] in text
    report = dict(status='frozen_query_and_physical_execution_chain_checked',
        scope='Actual two-layer Qwen3-VL text architecture and actual small Wan FFN, random weights/inputs; not pretrained quality evidence',
        separate_forward_max_error=max(separate_errors), private_query_bank_gradients=bank_grads,
        frozen_backbone_unchanged=True, complete_source_rows=words.shape[1],
        query_vector_cannot_write_without_source_words=True,
        generation_gradient_reaches_frozen_MLLM_queries=updates,
        checkpoint_recomputation_equal=True, prefix_sensitivity=prefix_sensitivity,
        physical_causality_or_PC_SA_improvement_proven=False,
        full_size_memory_and_pretrained_effect_unchecked=True, formal_training_submitted=False)
    (HERE/'metaquery_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
