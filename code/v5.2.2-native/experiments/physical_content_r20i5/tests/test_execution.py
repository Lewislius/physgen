"""Exercise the IT5 normal entry points with the actual small Wan architecture."""
import copy
from functools import partial as bind_execution
import importlib
import json
from pathlib import Path
import sys
import tempfile
import warnings

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap
from physical_content.checkpointing import load_model_state, restore_checkpoint, save_checkpoint
from physical_content.common import load_config
from physical_content.grounded_physics import native_block_with_read_state
from physical_content.model import PhysicalModel
from physical_content.schedule import route_coefficient
from physical_content.objectives import backward_micro
from physical_content.process_supervision import (
    ordered_state_loss, state_match_log_probabilities,
    normalized_execution_target)
from physical_content.wan_loader import ensure_wan_namespace


def main():
    torch.set_num_threads(2)
    torch.manual_seed(73)
    warnings.filterwarnings("ignore", message="User provided device_type of.*")
    ensure_wan_namespace({"paths": {"wan_code": "/home/liuzhirui/model/Wan2.2"}})
    wan = importlib.import_module("wan.modules.model")
    wan.flash_attention = lambda q, k, v, **kw: F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(),
        v.transpose(1, 2).float()).transpose(1, 2)
    base = wan.WanModel(model_type="t2v", dim=128, ffn_dim=256, num_heads=4,
                       num_layers=30, text_len=12, text_dim=64, freq_dim=16,
                       in_dim=4, out_dim=4, patch_size=(1, 2, 2)).eval()
    nn.init.normal_(base.head.head.weight, std=.04)
    cfg = load_config(ROOT/"configs/r20it5.yaml")
    cfg["model"].update(width=128, ffn_width=256, native_heads=4, qwen_width=32,
                        q_tokens=8, q_heads=4, grounded_heads=2, process_width=128)
    interface = dict(mean=torch.zeros(32), scale=torch.tensor(1.), native_scale=1.3)
    model = PhysicalModel(cfg, device="cpu", wan=copy.deepcopy(base), interface=interface)
    state, modulation = torch.randn(1, 30, 128), torch.randn(1, 30, 6, 128)*.05
    lengths, grid = torch.tensor([30]), torch.tensor([[3, 2, 5]])
    context = torch.randn(1, 7, 128)
    with torch.no_grad():
        for site, physical in zip(model.injection_layers, model.physical_blocks):
            expected = base.blocks[site](state, modulation, lengths, grid, base.freqs, context, None)
            exposed, _, text_delta = native_block_with_read_state(
                base.blocks[site], state, modulation, lengths, grid, base.freqs, context)
            torch.testing.assert_close(exposed, expected, rtol=0, atol=0)
            reference, _ = physical._execute(
                state, modulation, lengths, grid, base.freqs, text_delta,
                native_attention=base.blocks[site].cross_attn,
                native_norm=base.blocks[site].norm3, context=context)
            torch.testing.assert_close(reference, expected, rtol=0, atol=0)
            for name, value in physical.native.named_parameters():
                torch.testing.assert_close(value, dict(base.blocks[site].named_parameters())[name],
                                           rtol=0, atol=0)
            assert physical.process_value.in_features == physical.process_value.out_features == 128
            for name, p in physical.native.cross_attn.named_parameters():
                original = dict(model.wan.blocks[site].cross_attn.named_parameters())[name]
                assert p.requires_grad and not original.requires_grad
                assert p.data_ptr() != original.data_ptr()
            assert physical.native.norm3 is not model.wan.blocks[site].norm3
            for other in model.physical_blocks:
                if other is not physical:
                    assert physical.native is not other.native

    evidence = dict(words=torch.randn(6, 32), request_words=torch.randn(5, 32),
                    native_condition=torch.randn(6, 128)*.1,
                    word_groups=torch.tensor([0, 0, 0, 1, 1, 1]))
    sample = dict(latent=torch.randn(1, 4, 3, 4, 10), valid=torch.ones(4, 10),
                  times=torch.arange(3)[None]/6, text=torch.randn(1, 7, 64))
    sigma, noise = torch.tensor(.7), torch.randn_like(sample["latent"])
    noisy = (1-sigma)*sample["latent"]+sigma*noise
    # Observe real runtime wiring independently of the construction loop.
    # Correct copied weights alone do not prove the correct depth/state is used.
    runtime_sites, main_inputs, native_reads, placement_hooks = [], {}, {}, []
    for site, physical in zip((0, 7, 14, 21, 28), model.physical_blocks):
        def capture_input(module, args, site=site):
            main_inputs[site] = args[0].detach().clone()
        def capture_read(module, args, output, site=site):
            native_reads[site] = output.detach().clone()
        def check_call(module, args, site=site):
            torch.testing.assert_close(args[0], main_inputs[site], atol=0, rtol=0)
            torch.testing.assert_close(args[1], native_reads[site], atol=0, rtol=0)
            assert args[9] is model.wan.blocks[site].cross_attn
            assert args[10] is model.wan.blocks[site].norm3
            assert args[5].tolist() == [[3, 2, 5]]
            assert args[6] is model.wan.freqs
            runtime_sites.append(site)
        placement_hooks.extend((
            model.wan.blocks[site].norm1.register_forward_pre_hook(capture_input),
            model.wan.blocks[site].norm3.register_forward_hook(capture_read),
            physical.register_forward_pre_hook(check_call)))
    with torch.no_grad():
        content, groups = model.prepare_content(evidence, sample["text"])
        plain, _ = model.velocity(noisy, None, sample["text"], sigma, content, groups,
                                   sample["times"], physical_mode="off")
        executed_conditions = []
        hook = model.physical_blocks[2].condition_value.register_forward_pre_hook(
            lambda module, args: executed_conditions.append(args[0].clone()))
        initial, process = model.velocity(noisy, None, sample["text"], sigma, content, groups,
                                         sample["times"], return_process=True)
        for placement_hook in placement_hooks:
            placement_hook.remove()
        assert runtime_sites == [0, 7, 14, 21, 28]
        hook.remove()
        torch.testing.assert_close(plain, initial, atol=0, rtol=0)
        assert process.shape == (1, 128, 3, 2, 5)
        assert len(executed_conditions) == 1
        torch.testing.assert_close(
            process.permute(0, 2, 3, 4, 1).reshape(1, 30, 128),
            executed_conditions[0], rtol=0, atol=0)
        # Masked padding must not affect the associated physical read.
        physical = model.physical_blocks[0]
        execute = bind_execution(physical._execute, native_attention=model.wan.blocks[0].cross_attn,
                          native_norm=model.wan.blocks[0].norm3, context=context)
        args = (state, content["routing"], content["execution"], base.blocks[0].cross_attn)
        a = physical.conditioning(*args, content["context"], content["text_mask"], groups)
        replaced = content["context"].clone()
        replaced[:, 7:] = torch.randn_like(replaced[:, 7:])*100
        b = physical.conditioning(*args, replaced, content["text_mask"], groups)
        torch.testing.assert_close(a[2], b[2], atol=1e-6, rtol=1e-5)
        # A common source cannot directly encode different temporal states.
        common = torch.randn(1, 1, 128).expand_as(state)
        _, p = execute(state, modulation, lengths, grid, base.freqs,
                                 torch.zeros_like(state), torch.zeros_like(state), common)
        torch.testing.assert_close(p, p[:, :1].expand_as(p), atol=2e-6, rtol=1e-5)
        # Native RoPE keeps the actual asymmetric frame/row/column order.
        probe = torch.randn(1, 30, 4, 32)
        rotated = wan.rope_apply(probe, grid, base.freqs)
        expected = torch.empty_like(probe)
        tables = base.freqs.split([6, 5, 5], dim=1)
        for index in range(30):
            t, y, x = index//10, (index//5)%2, index%5
            phase = torch.cat((tables[0][t], tables[1][y], tables[2][x]))
            v = torch.view_as_complex(probe[0, index].double().reshape(4, 16, 2))
            expected[0, index] = torch.view_as_real(v*phase).flatten(-2).float()
        torch.testing.assert_close(rotated, expected, atol=0, rtol=0)

    # Artificially open the write on disposable tensors: process and direct
    # execution must reach output independently of a change to Q or K.
    physical = model.physical_blocks[0]
    with torch.no_grad():
        physical.value_output.weight.normal_(std=.02)
        native_out, _ = execute(state, modulation, lengths, grid, base.freqs,
                                          torch.zeros_like(state))
        active, process = execute(state, modulation, lengths, grid, base.freqs,
                                            torch.zeros_like(state), None, state)
        local, _ = execute(state, modulation, lengths, grid, base.freqs,
                                     torch.zeros_like(state), None, state, process_enabled=False)
        assert (active-native_out).abs().max() > 1e-6
        assert (active-local).abs().max() > 1e-6
        common_condition = state[:, :1].expand_as(state)
        common_on, common_field = execute(
            state, modulation, lengths, grid, base.freqs, torch.zeros_like(state),
            None, common_condition)
        common_off, _ = execute(
            state, modulation, lengths, grid, base.freqs, torch.zeros_like(state),
            None, common_condition, process_enabled=False)
        torch.testing.assert_close(common_field, physical.condition_norm(common_condition),
                                   rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(common_on, common_off, rtol=1e-5, atol=2e-6)
        # Hold the destination's visual state and direct condition fixed.
        # A remote condition can affect it through P, but not through the
        # destination-only execution path with P disabled.
        remote_condition = state.clone()
        remote_condition[:, -1] += torch.randn_like(remote_condition[:, -1])*3
        remote_on, _ = execute(
            state, modulation, lengths, grid, base.freqs, torch.zeros_like(state),
            None, remote_condition)
        remote_off, _ = execute(
            state, modulation, lengths, grid, base.freqs, torch.zeros_like(state),
            None, remote_condition, process_enabled=False)
        torch.testing.assert_close(remote_off[:, 0], local[:, 0], rtol=0, atol=0)
        nonlocal_condition_effect = float((remote_on[:, 0]-active[:, 0]).abs().max())
        assert nonlocal_condition_effect > 1e-6
        # The private trainable text path must respond to each physical state.
        # Reusing the original output removes that response, not merely weights.
        text_inputs = []
        handle = physical.native.cross_attn.register_forward_pre_hook(
            lambda module, args: text_inputs.append(args[0].clone()))
        execute(state, modulation, lengths, grid, base.freqs, torch.zeros_like(state))
        execute(state, modulation, lengths, grid, base.freqs, torch.zeros_like(state), None, state)
        handle.remove()
        assert len(text_inputs) == 2
        text_state_effect = float((text_inputs[0]-text_inputs[1]).abs().max())
        assert text_state_effect > 1e-6
        physical.value_output.weight.zero_()

    # State matching respects observed order, static video and valid support.
    real = torch.randn(1, 4, 6, 8, 10)
    valid = torch.ones(8, 10)
    torch.testing.assert_close(ordered_state_loss(real, real, valid, 4), torch.tensor(0.))
    normalized_real = normalized_execution_target(real)
    normalized_affine = normalized_execution_target(2*real+3)
    assert ordered_state_loss(normalized_affine, normalized_real, valid, 4).abs() < 1e-6
    assert ordered_state_loss(2*real+3, real, valid, 4) > .01
    reversed_video = torch.cat((real[:, :, :1], real[:, :, 1:].flip(2)), dim=2)
    assert ordered_state_loss(reversed_video, real, valid, 4) > 0
    static = real[:, :, :1].expand_as(real)
    assert ordered_state_loss(static.flip(2), static, valid, 4).abs() < 1e-6
    partial = valid.clone()
    partial[:, 8:] = 0
    changed = real.clone()
    changed[:, :, :, :, 8:] = 1000
    assert ordered_state_loss(changed, real, partial, 4).abs() < 1e-6
    # Relative matching equals squared-distance softmax; identical static
    # states stay uniform, and scaling the representation does not sharpen it.
    keys, queries = torch.randn(3, 6, 128), torch.randn(3, 6, 128)
    pred_log, true_log = state_match_log_probabilities(queries, keys)
    scale = ((keys-keys.mean(1, keepdim=True)).square().mean((1, 2), keepdim=True)
             +.02*keys.square().mean((1, 2), keepdim=True))
    distances = (queries[:, :, None]-keys[:, None]).square().mean(-1)
    torch.testing.assert_close(pred_log, (-distances/scale).log_softmax(-1),
                               rtol=1e-5, atol=1e-6)
    scaled_log, _ = state_match_log_probabilities(queries*10, keys*10)
    torch.testing.assert_close(pred_log, scaled_log, rtol=1e-5, atol=1e-6)
    static_keys = keys[:, :1].expand_as(keys)
    static_pred, static_true = state_match_log_probabilities(queries, static_keys)
    torch.testing.assert_close(static_pred, static_true, rtol=0, atol=1e-6)

    before = model.base_bank.hashes(full=True)
    private_text_before = model.physical_blocks[0].native.cross_attn.q.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.optim_groups())
    for group in optimizer.param_groups:
        group["lr"] = 1e-3
    reached = {}
    records = []
    for step in (0, 1, 2, 128):
        model.set_phase(step)
        optimizer.zero_grad(set_to_none=True)
        record = backward_micro(model, evidence, sample, sample["text"],
                                sigma, noise, route_coefficient(step+1, cfg), 1)
        records.append(record)
        if step < 128:
            assert all(p.grad is None for p in model.wan.parameters())
        else:
            assert model.wan.blocks[0].self_attn.q.lora_b.grad is not None
        for name, p in model.named_parameters():
            if p.grad is not None:
                reached[name] = max(reached.get(name, 0.), float(p.grad.norm()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    for name in ("enhancement.seed", "enhancement.route_update.weight",
                 "enhancement.execute_update.weight", "physical_blocks.0.query_update.weight",
                 "physical_blocks.4.key_update.weight", "physical_blocks.0.value_output.weight",
                 "physical_blocks.4.value_output.weight", "physical_blocks.0.condition_value.weight",
                 "physical_blocks.2.process_value.weight", "physical_blocks.4.process_value.weight",
                 "physical_blocks.0.spatial_value.weight", "physical_blocks.0.native.self_attn.v.weight",
                 "physical_blocks.0.conditioning.specific_key.weight",
                 "physical_blocks.0.conditioning.specific_value.weight",
                 "physical_blocks.0.conditioning.video_to_content.weight"):
        assert reached.get(name, 0.) > 0, (name, reached.get(name))
    model.assert_base_unchanged(before, full=True)
    assert all(not p.requires_grad for n, p in model.wan.named_parameters() if ".cross_attn." in n)
    assert not torch.equal(private_text_before, model.physical_blocks[0].native.cross_attn.q.weight)

    # Verify actual generation alone can train the new process/write paths.
    optimizer.zero_grad(set_to_none=True)
    ordered = cfg["loss"]["order_weight"]
    cfg["loss"]["order_weight"] = 0.
    backward_micro(model, evidence, sample, sample["text"], sigma, noise, 0., 1)
    required_generation = ["physical_blocks.2.process_value.weight",
                           "physical_blocks.2.value_output.weight", "enhancement.seed"]
    required_generation += [f"physical_blocks.{i}.native.cross_attn.{projection}.weight"
                            for i in range(5) for projection in ('q', 'k', 'v', 'o')]
    required_generation += [f"physical_blocks.{i}.native.norm3.weight" for i in range(5)]
    for name in required_generation:
        parameter = dict(model.named_parameters())[name]
        assert parameter.grad is not None and parameter.grad.norm() > 0, name
    # Independently compute IT3's explicit semantic anchor. Adding it must
    # change the routing gradient by exactly this amount in the training entry.
    route_param = model.enhancement.route_update.weight
    generation_gradient = route_param.grad.clone()
    raw = model.prepare_content(evidence, sample["text"])[0]["raw"]
    route_mean = raw["route"].float().mean(1)
    source_mean = raw["native"].detach().float().mean(1)
    route_loss = (route_mean-source_mean).square().mean()/model.enhancement.source_scale.square()
    coefficient = route_coefficient(32, cfg)
    assert coefficient == .03 and route_coefficient(400, cfg) == .015
    expected_delta = torch.autograd.grad(coefficient*route_loss, route_param)[0]
    assert expected_delta.norm() > 0
    optimizer.zero_grad(set_to_none=True)
    anchor_record = backward_micro(model, evidence, sample, sample["text"],
                                   sigma, noise, coefficient, 1)
    torch.testing.assert_close(torch.tensor(anchor_record["weighted_route"]),
                               (coefficient*route_loss).detach(), rtol=2e-5, atol=1e-8)
    torch.testing.assert_close(route_param.grad-generation_gradient, expected_delta,
                               rtol=4e-4, atol=2e-9)
    cfg["loss"]["order_weight"] = ordered

    model.eval()
    with torch.no_grad():
        c, g = model.prepare_content(evidence, sample["text"])
        active, _ = model.velocity(noisy, None, sample["text"], sigma, c, g, sample["times"])
        empty, eg = model.prepare_content(dict(evidence, relations=[""]), sample["text"])
        empty_out, _ = model.velocity(noisy, None, sample["text"], sigma, empty, eg, sample["times"])
        plain, _ = model.velocity(noisy, None, sample["text"], sigma, c, g, sample["times"],
                                   physical_mode="off")
        torch.testing.assert_close(plain, empty_out, atol=0, rtol=0)
        for mode in ("value_off", "process_off", "request_off", "text_reuse", "text_frozen"):
            control, _ = model.velocity(noisy, None, sample["text"], sigma, c, g, sample["times"],
                                         physical_mode=mode)
            assert (control-active).abs().max() > 1e-6
    with tempfile.TemporaryDirectory() as folder:
        saved = save_checkpoint(model, optimizer, cfg, folder, 400, 1600)
        restored = PhysicalModel(cfg, device="cpu", wan=copy.deepcopy(base), interface=interface)
        opt = torch.optim.AdamW(restored.optim_groups())
        restore_checkpoint(restored, opt, saved, cfg)
        restored.eval()
        with torch.no_grad():
            c, g = restored.prepare_content(evidence, sample["text"])
            actual, _ = restored.velocity(noisy, None, sample["text"], sigma, c, g, sample["times"])
            torch.testing.assert_close(actual, active, atol=0, rtol=0)
        payload = torch.load(saved, map_location='cpu', weights_only=False)
        bad_constants = dict(payload, constants={})
        bad_layers = dict(payload, physical_source_layers=[0, 1, 2, 3, 4])
        bad_shape = dict(payload, model=dict(payload['model']))
        field = next(n for n, v in payload['model'].items() if v.ndim == 2 and v.shape[0] > 1)
        bad_shape['model'][field] = payload['model'][field][:1]  # copy_ would broadcast this.
        for broken in (bad_constants, bad_layers, bad_shape):
            try:
                load_model_state(restored, broken)
            except ValueError:
                pass
            else:
                raise AssertionError('Malformed checkpoint silently accepted')
    report = dict(passed=True, task="actual small Wan implementation validation",
                          schema_version=cfg['schema_version'],
                          checkpoint_roundtrip=True, fixed_source_depths=list(model.injection_layers),
                          actual_runtime_source_states_and_text_modules_verified=runtime_sites,
                          inference_and_resume_share_exact_loader=True,
                          missing_constants_wrong_source_and_broadcast_weights_rejected=True,
                          full_width_process=True, all_video_tokens_preserved=True,
                          supervised_field_equals_executed_normalized_condition=True,
                          it3_slot_mean_route_gradient_verified=True,
                          generation_alone_reaches_process_and_C=True,
                          uniform_condition_preserved_without_duplicate_update=True,
                          private_text_QKVO_and_norm_trainable=True,
                          all_five_private_text_paths_receive_generation_gradients=True,
                          original_text_frozen_and_unaliased=True,
                          private_text_updated_by_optimizer=True,
                          frozen_text_control_changes_output=True,
                          physical_text_state_difference=text_state_effect,
                          nonlocal_condition_effect_with_process=nonlocal_condition_effect,
                          nonlocal_condition_effect_without_process=0.,
                          records=records, quality_improvement_proven=False)
    destination = ROOT/"reports/implementation_checks.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}))


if __name__ == "__main__":
    main()
