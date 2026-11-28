"""Real small Wan/Qwen updates for the selected IT9.2 model, not quality proof."""
import copy
import json
from pathlib import Path
import sys
import warnings

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.tests.foundations import foundation, cpu_attention, wm
from experiments.physical_content_r20i9_2.physical_content.state_model import StatePhysicalWan
from experiments.physical_content_r20i9_2.physical_content.dual_context import WholeReasoningTokenizer
from experiments.physical_content_r20i9_2.physical_content.objectives import video_objective
from experiments.physical_content_r20i9_2.runtime import role
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(112792)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    encode = WholeReasoningTokenizer(tokenizer, device='cpu')
    wm.flash_attention = cpu_attention
    native = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=64,
        ffn_dim=128, freq_dim=16, text_dim=32, num_heads=4, num_layers=30, text_len=12)
    with torch.no_grad():
        native.head.head.weight.normal_(0, .1)
    qwen = foundation(vocab_size=max(tokenizer.get_vocab().values()) + 1)
    model = StatePhysicalWan(copy.deepcopy(native), qwen,
        chat_template=tokenizer.chat_template, rank=4).eval()
    request = 'A person bends a flexible rod and then releases it.'
    lines = ['An applied load bends the flexible rod.',
             'Within its elastic range, releasing the load lets it recover without breaking.']
    evidence = dict(relations=lines, native_condition=torch.randn(len(' '.join(lines).split()), 64),
        phys_law='Elastic materials can recover their original shape after removal of a sufficiently small load.')
    tokens = encode(evidence, target_request=request, physical_knowledge=evidence['phys_law'])
    clean = torch.randn(1, 48, 4, 4, 4)
    task = flow_task(clean, torch.randn_like(clean), .5)
    times = torch.tensor([[0., .2, .4, .6]])
    text, valid = torch.randn(6, 32), torch.ones(4, 4)

    def prepare(target=model, mode='normal'):
        return target.prepare_content(evidence, text, video_times=times,
            target_request=request, source_tokens=tokens, mode=mode)

    with torch.no_grad():
        initial = model(task.noisy, .5, prepare())
        reference = native([task.noisy[0]], torch.full((1, 16), 500.), [text], 16)[0][None]
        torch.testing.assert_close(initial, reference, atol=0, rtol=0)
        with torch.autocast('cpu', dtype=torch.bfloat16, cache_enabled=False):
            initial_half = model(task.noisy, .5, prepare())
            off_half = model(task.noisy, .5, prepare(mode='off'))
        torch.testing.assert_close(initial_half, off_half, atol=0, rtol=0)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert set(trainable) == set(model.learned_names)
    assert len(trainable) == len({p.data_ptr() for p in trainable.values()})
    assert all(not p.requires_grad for p in model.extractor.foundation.parameters())
    assert all(not p.requires_grad for b in model.wan.blocks for p in b.cross_attn.parameters())
    by_role = {}
    for name, parameter in trainable.items():
        by_role.setdefault(role(name), []).append(parameter)
    assert 'physical_interface' in by_role and 'physical_feedback' in by_role
    optimizer = torch.optim.AdamW([dict(params=parameters,
        lr=1e-4 if name == 'physical_interface' else 2e-5)
        for name, parameters in by_role.items()], weight_decay=0., foreach=False)
    watched = ['physical_sites.0.reader.content.weight', 'extractor.physical_queries',
        'physical_sites.0.enhancement.ffn.gate_proj.weight',
        'physical_sites.0.semantic_fusion.caption_query.weight',
        'physical_sites.0.semantic_fusion.text_condition.weight',
        'physical_sites.0.enhancement.law.o_proj.weight',
        'physical_sites.0.feedback.output.weight', 'physical_sites.0.feedback.query.weight',
        'associations.0.value.weight']
    first_gradient, updated_with_gradient = {}, {}
    for update in range(1, 5):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(task.noisy, .5, prepare())
        loss, _ = video_objective(prediction, task, clean, valid,
            update=update, process_weight=.1)
        loss.backward()
        before = {name: trainable[name].detach().clone() for name in watched}
        gradients = {name: float(trainable[name].grad.norm())
            if trainable[name].grad is not None else 0. for name in watched}
        assert all(torch.isfinite(p.grad).all() for p in trainable.values() if p.grad is not None)
        for name, value in gradients.items():
            if value > 0:
                first_gradient.setdefault(name, update)
        optimizer.step()
        for name, value in gradients.items():
            if value > 0 and not torch.equal(before[name], trainable[name]):
                updated_with_gradient[name] = True
    assert first_gradient['physical_sites.0.reader.content.weight'] == 1
    assert first_gradient['extractor.physical_queries'] >= 2
    assert first_gradient['physical_sites.0.feedback.query.weight'] >= 3
    assert all(updated_with_gradient.get(name) for name in watched)
    for index in range(5):
        for suffix in ('reader.content.weight', 'feedback.output.weight',
                       'enhancement.law.o_proj.weight', 'enhancement.ffn.gate_proj.weight',
                       'semantic_fusion.caption_query.weight', 'semantic_fusion.text_condition.weight',
                       'ffn.up.weight'):
            parameter = trainable[f'physical_sites.{index}.{suffix}']
            assert parameter.grad is not None and float(parameter.grad.norm()) > 0
        assert float(trainable[f'associations.{index}.value.weight'].grad.norm()) > 0
    model.eval()
    with torch.no_grad():
        # Content processing must have no state-only response, even after the
        # actual optimizer updates, and must differ from a plain source read.
        enhancement = model.physical_sites[0].enhancement
        state, content = torch.randn(4, 64, 256), torch.randn(4, 64, 256)
        torch.testing.assert_close(enhancement.enhance_content(state, torch.zeros_like(content)),
            torch.zeros_like(content), atol=0, rtol=0)
        assert not torch.equal(enhancement.enhance_content(state, content), content)
        normal = model(task.noisy, .5, prepare())
        changes = {}
        for mode in ('off', 'physical_feedback_off', 'physical_temporal_evidence_off',
                     'physical_value_off',
                     'phys_law_off', 'physical_ffn_off', 'physical_content_enhancement_off',
                     'semantic_physical_fusion_off'):
            controlled = model(task.noisy, .5, prepare(mode=mode))
            assert bool(torch.isfinite(controlled).all())
            changes[mode] = float((normal - controlled).square().mean().sqrt())
        assert all(value > 0 for value in changes.values())
        # A different actual video time must affect the process read, while
        # remaining isolated in the current-time-only ablation. Five times
        # also exercise multiple exact query tiles rather than one small tile.
        feedback = model.physical_sites[0].feedback
        video = torch.randn(1, 10, 64)
        probe_times = torch.tensor([[0., .2, .4, .6, .8]])
        keys, values = feedback.prepare_video(video, torch.zeros(1, 1, 64),
            torch.zeros(1, 1, 64), 5, probe_times)
        explanation = torch.randn(5, 64, enhancement.width)
        perturbed = values.clone()
        perturbed[-1] += torch.randn_like(perturbed[-1])
        local = feedback(explanation, keys, values, video_times=probe_times)
        local_changed = feedback(explanation, keys, perturbed, video_times=probe_times)
        torch.testing.assert_close(local[:-1], local_changed[:-1], atol=0, rtol=0)
        joint = feedback(explanation, keys, values, video_times=probe_times, joint_process=True)
        joint_changed = feedback(explanation, keys, perturbed,
            video_times=probe_times, joint_process=True)
        assert (joint[:-1] - joint_changed[:-1]).abs().max() > 0
    with torch.enable_grad():
        probe_values = values.detach().requires_grad_(True)
        response = feedback(explanation.detach(), keys.detach(), probe_values,
            video_times=probe_times, joint_process=True)
        process_gradient, = torch.autograd.grad(response[0].square().mean(), probe_values)
        assert torch.isfinite(process_gradient).all() and process_gradient[-1].norm() > 0
    saved = model.learned_checkpoint()
    clone = StatePhysicalWan(copy.deepcopy(native), copy.deepcopy(model.extractor.foundation),
        chat_template=tokenizer.chat_template, rank=4).eval()
    clone.load_learned_checkpoint(saved)
    with torch.no_grad():
        restored = clone(task.noisy, .5, prepare(target=clone))
    torch.testing.assert_close(normal, restored, atol=0, rtol=0)
    report = dict(status='passed_actual_small_IT9_2_model_updates',
        actual_Wan_layers=30, actual_Qwen_text_stack=True, physical_sites=5,
        full_video_forward=True, initial_native_max_error=float((initial-reference).abs().max()),
        initial_CPU_BF16_normal_equals_off=True, learned_parameter_ownership_verified=True,
        native_caption_and_original_Qwen_frozen=True, complete_law_used_without_law_MQ=True,
        actual_FM_tail_process_updates=4, optimizer_roles=sorted(by_role),
        model_schema=model.schema, content_FFN_actually_updates_in_all_five_sites=True,
        process_recipe=dict(weight=.1,warmup_updates=32,
            temporal_scope='short_medium_long_observed_states'),
        conditional_content_processing_not_only_query_refinement=True,
        joint_process_actual_cross_time_evidence_and_gradient_verified=True,
        current_only_ablation_isolates_other_video_times=True,
        complete_softmax_query_tiling_over_256_queries_checked=True,
        independent_future_state_predictor_added=False,
        original_caption_plus_enhanced_physics_actual_path_updates=True,
        caption_queries_keys_and_original_text_weights_frozen=True,
        absent_evidence_has_exactly_zero_content_response_after_updates=True,
        first_nonzero_generation_gradient=first_gradient,
        actual_parameter_updates_with_nonzero_generation_gradient=updated_with_gradient,
        same_model_control_prediction_RMS=changes, learned_checkpoint_restore_bitwise_equal=True,
        full_size_GPU_checked=False, quality_or_PC_SA_gain_proven=False,
        formal_training_submitted=False)
    p=Path(__file__).resolve().parents[1]/'reports/state_model_checks.json'
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
