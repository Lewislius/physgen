"""Check actual whole-model integration of the unsubmitted IT12 candidate."""
import copy
import json
from pathlib import Path
import sys
import warnings

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.tests.foundations import foundation, cpu_attention, wm
from experiments.physical_content_r20i9_2.physical_content.native_reference import NativeWanReference
from experiments.physical_content_r20i12.physical_content.model import SceneGroundedPhysicalWan
from experiments.physical_content_r20i11.physical_content.source import ReasoningTokenizer


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(1128112)
    wm.flash_attention = cpu_attention
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    native = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=64,
        ffn_dim=128, freq_dim=16, text_dim=32, num_heads=4, num_layers=30, text_len=12)
    with torch.no_grad():
        native.head.head.weight.normal_(0, .1)
    language = foundation(vocab_size=max(tokenizer.get_vocab().values()) + 1)
    model = SceneGroundedPhysicalWan(copy.deepcopy(native), language,
                                  chat_template=tokenizer.chat_template, rank=8)
    for depth, site in zip(model.sites, model.physical_sites):
        copied = dict(site.block.named_parameters())
        assert not any(name.endswith(('.lora_a', '.lora_b')) for name in copied)
        for name, parameter in native.blocks[depth].named_parameters():
            torch.testing.assert_close(copied[name], parameter, atol=0, rtol=0)
    tokenize = ReasoningTokenizer(tokenizer, 'cpu')
    relations = ['The flexible rod bends without breaking under an applied force.',
                 'When the force is removed, elastic recovery restores its shape.']
    evidence = dict(relations=relations, word_strings='\n'.join(relations).split(),
                    native_condition=torch.randn(len('\n'.join(relations).split()), 64))
    text, noisy = torch.randn(7, 32), torch.randn(1, 48, 4, 4, 4)
    times = torch.tensor([[0., .2, .4, .6]])
    reference = NativeWanReference(copy.deepcopy(native))
    initial = {}
    model.eval()
    for bf16 in (False, True):
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16,
                                            cache_enabled=False):
            condition = model.prepare_content(evidence, text, video_times=times,
                        target_request='A person bends a rod.', source_tokens=tokenize(evidence))
            normal = model(noisy, .6, condition)
            expected = reference(noisy, .6, reference.prepare_content({}, text,
                        video_times=times, target_request='A person bends a rod.'))
            torch.testing.assert_close(normal, expected, atol=0, rtol=0)
        initial['bf16' if bf16 else 'fp32'] = True
    del reference
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=1e-4, weight_decay=0.)
    target = torch.randn_like(noisy)
    first = {}
    for step in range(1, 4):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cpu', dtype=torch.bfloat16, cache_enabled=False):
            condition = model.prepare_content(evidence, text, video_times=times,
                        target_request='A person bends a rod.', source_tokens=tokenize(evidence))
            output = model(noisy, .6, condition)
            loss = (output - target).square().mean()
        loss.backward()
        for name, params in [('source', model.extractor.enhancement.parameters()),
                            *[(f'physical_{i}', s.block.parameters())
                              for i, s in enumerate(model.physical_sites)]]:
            gradients = [p.grad for p in params if p.grad is not None]
            assert all(torch.isfinite(g).all() for g in gradients)
            if any(g.norm() > 0 for g in gradients): first.setdefault(name, step)
        for site in model.physical_sites:
            assert site.content.weight.grad.norm() > 0 and site.address.weight.grad.norm() > 0
        assert all(p.grad is None for p in language.parameters())
        optimizer.step()
    assert first == {'source': 2, **{f'physical_{i}': 1 for i in range(5)}}, first
    assert all(not p.requires_grad and p.grad is None for site in model.physical_sites
               for p in site.native_reasoning_reference.parameters())
    assert all(not p.requires_grad for b in model.wan.blocks for p in b.cross_attn.parameters())
    assert not any(p.requires_grad and not n.endswith(('.lora_a', '.lora_b'))
                   for n, p in model.wan.named_parameters())
    model.eval()
    events, handles = [], []
    for depth, site in zip(model.sites, model.physical_sites):
        handles.append(site.register_forward_hook(
            lambda module, args, output, d=depth: events.append((d, 'physical_done'))))
        handles.append(model.wan.blocks[depth].self_attn.register_forward_pre_hook(
            lambda module, args, d=depth: events.append((d, 'native_attention'))))
    with torch.no_grad():
        condition = model.prepare_content(evidence, text, video_times=times,
                    target_request='A person bends a rod.', source_tokens=tokenize(evidence))
        normal = model(noisy, .6, condition)
    for h in handles: h.remove()
    assert events == [(d, e) for d in model.sites for e in ['physical_done', 'native_attention']], events
    effects = {}
    with torch.no_grad():
        for mode in ('off', 'source_mean_values', 'physical_video_context_off', 'caption_grounding_off'):
            condition = model.prepare_content(evidence, text, video_times=times,
                        target_request='A person bends a rod.', source_tokens=tokenize(evidence), mode=mode)
            value = model(noisy, .6, condition)
            effects[mode] = float((value - normal).square().mean().sqrt())
            assert torch.isfinite(value).all() and effects[mode] > 0
        saved = model.learned_checkpoint()
        restored = SceneGroundedPhysicalWan(copy.deepcopy(native), copy.deepcopy(language),
                                          chat_template=tokenizer.chat_template, rank=8)
        restored.load_learned_checkpoint(saved)
        restored.eval()
        condition = restored.prepare_content(evidence, text, video_times=times,
                    target_request='A person bends a rod.', source_tokens=tokenize(evidence))
        torch.testing.assert_close(restored(noisy, .6, condition), normal, atol=0, rtol=0)
    report = dict(status='passed_actual_small_whole_model_prototype', native_initial_equality=initial,
        physical_before_same_native_attention=events, first_generation_gradients=first,
        controls_rms=effects, saved_model_reload_equal=True, original_foundations_frozen=True,
        actual_small_updates=3, training_session_checked=False, full_size_checked=False,
        formal_training_submitted=False, efficacy_proven=False)
    path = Path(__file__).resolve().parents[1] / 'reports/model_prototype_check.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
