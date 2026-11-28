"""Exercise the IT5 normal entry points with the actual small Wan architecture."""
import copy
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
from physical_content.checkpointing import restore_checkpoint, save_checkpoint
from physical_content.common import load_config
from physical_content.grounded_physics import native_block_with_read_state
from physical_content.model import PhysicalModel
from physical_content.objectives import backward_micro
from physical_content.process_supervision import (
    ordered_state_loss, spatial_structure_loss, state_match_log_probabilities)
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
            reference, _ = physical._execute(state, modulation, lengths, grid, base.freqs, text_delta)
            torch.testing.assert_close(reference, expected, rtol=0, atol=0)
            for name, value in physical.native.named_parameters():
                torch.testing.assert_close(value, dict(base.blocks[site].named_parameters())[name],
                                           rtol=0, atol=0)
            assert physical.process_value.in_features == physical.process_value.out_features == 128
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
    with torch.no_grad():
        content, groups = model.prepare_content(evidence, sample["text"])
        plain, _ = model.velocity(noisy, None, sample["text"], sigma, content, groups,
                                   sample["times"], physical_mode="off")
        initial, process = model.velocity(noisy, None, sample["text"], sigma, content, groups,
                                         sample["times"], return_process=True)
        torch.testing.assert_close(plain, initial, atol=0, rtol=0)
        assert process.shape == (1, 128, 3, 2, 5)
        # Masked padding must not affect the associated physical read.
        physical = model.physical_blocks[0]
        args = (state, content["routing"], content["execution"], base.blocks[0].cross_attn)
        a = physical.conditioning(*args, content["context"], content["text_mask"], groups)
        replaced = content["context"].clone()
        replaced[:, 7:] = torch.randn_like(replaced[:, 7:])*100
        b = physical.conditioning(*args, replaced, content["text_mask"], groups)
        torch.testing.assert_close(a[2], b[2], atol=1e-6, rtol=1e-5)
        # A common source cannot directly encode different temporal states.
        common = torch.randn(1, 1, 128).expand_as(state)
        _, p = physical._execute(state, modulation, lengths, grid, base.freqs,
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
        native_out, _ = physical._execute(state, modulation, lengths, grid, base.freqs,
                                          torch.zeros_like(state))
        active, process = physical._execute(state, modulation, lengths, grid, base.freqs,
                                            torch.zeros_like(state), None, state)
        local, _ = physical._execute(state, modulation, lengths, grid, base.freqs,
                                     torch.zeros_like(state), None, state, process_enabled=False)
        assert (active-native_out).abs().max() > 1e-6
        assert (active-local).abs().max() > 1e-6
        physical.value_output.weight.zero_()

    # Losses respond to observed order and signed detail and leave static
    # real states valid. Padded regions carry no supervision.
    real = torch.randn(1, 4, 6, 8, 10)
    valid = torch.ones(8, 10)
    torch.testing.assert_close(ordered_state_loss(real, real, valid, 4), torch.tensor(0.))
    torch.testing.assert_close(spatial_structure_loss(real, real, valid), torch.tensor(0.))
    reversed_video = torch.cat((real[:, :, :1], real[:, :, 1:].flip(2)), dim=2)
    assert ordered_state_loss(reversed_video, real, valid, 4) > 0
    static = real[:, :, :1].expand_as(real)
    assert ordered_state_loss(static.flip(2), static, valid, 4).abs() < 1e-6
    low = F.avg_pool3d(real, (1, 2, 2)).repeat_interleave(2, -2).repeat_interleave(2, -1)
    assert spatial_structure_loss(2*low-real, real, valid) > 0
    partial = valid.clone()
    partial[:, 8:] = 0
    changed = real.clone()
    changed[:, :, :, :, 8:] = 1000
    assert spatial_structure_loss(changed, real, partial).abs() < 1e-6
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
    optimizer = torch.optim.AdamW(model.optim_groups())
    for group in optimizer.param_groups:
        group["lr"] = 1e-3
    reached = {}
    records = []
    for step in (0, 1, 2, 128):
        model.set_phase(step)
        optimizer.zero_grad(set_to_none=True)
        record = backward_micro(model, evidence, sample, sample["text"],
                                sigma, noise, 0., 1)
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

    # Verify actual generation alone can train the new process/write paths.
    optimizer.zero_grad(set_to_none=True)
    ordered, structure = cfg["loss"]["order_weight"], cfg["loss"]["structure_weight"]
    cfg["loss"].update(order_weight=0., structure_weight=0.)
    backward_micro(model, evidence, sample, sample["text"], sigma, noise, 0., 1)
    for name in ("physical_blocks.2.process_value.weight",
                 "physical_blocks.2.value_output.weight", "enhancement.seed"):
        parameter = dict(model.named_parameters())[name]
        assert parameter.grad is not None and parameter.grad.norm() > 0, name
    cfg["loss"].update(order_weight=ordered, structure_weight=structure)

    model.eval()
    with torch.no_grad():
        c, g = model.prepare_content(evidence, sample["text"])
        active, _ = model.velocity(noisy, None, sample["text"], sigma, c, g, sample["times"])
        empty, eg = model.prepare_content(dict(evidence, relations=[""]), sample["text"])
        empty_out, _ = model.velocity(noisy, None, sample["text"], sigma, empty, eg, sample["times"])
        plain, _ = model.velocity(noisy, None, sample["text"], sigma, c, g, sample["times"],
                                   physical_mode="off")
        torch.testing.assert_close(plain, empty_out, atol=0, rtol=0)
        for mode in ("value_off", "process_off", "request_off"):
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
    report = dict(passed=True, task="actual small Wan implementation validation",
                          checkpoint_roundtrip=True, fixed_source_depths=list(model.injection_layers),
                          full_width_process=True, all_video_tokens_preserved=True,
                          generation_alone_reaches_process_and_C=True,
                          records=records, quality_improvement_proven=False)
    destination = ROOT/"reports/implementation_checks.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}))


if __name__ == "__main__":
    main()
