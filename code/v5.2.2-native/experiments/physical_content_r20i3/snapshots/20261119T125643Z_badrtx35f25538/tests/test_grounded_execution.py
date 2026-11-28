"""Actual small Wan: R20IT3 shared/specific C, full Q/K/V execution, depth map."""
import copy
import importlib
from pathlib import Path
import sys
import warnings
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap
from physical_content.common import load_config
from physical_content.model import PhysicalModel
from physical_content.wan_loader import ensure_wan_namespace
from physical_content.objectives import backward_micro
from physical_content.checkpointing import save_checkpoint, restore_checkpoint
from physical_content.grounded_physics import native_block_with_read_state


def main():
    torch.set_num_threads(2)
    torch.manual_seed(73)
    warnings.filterwarnings('ignore', message='User provided device_type of.*')
    ensure_wan_namespace({'paths': {'wan_code': '/home/liuzhirui/model/Wan2.2'}})
    native = importlib.import_module('wan.modules.model')
    native.flash_attention = lambda q, k, v, **kw: F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(),
        v.transpose(1, 2).float()).transpose(1, 2)
    base = native.WanModel(model_type='t2v', dim=128, ffn_dim=256, num_heads=4,
                           num_layers=30, text_len=12, text_dim=64, freq_dim=16,
                           in_dim=4, out_dim=4, patch_size=(1, 2, 2)).eval()
    nn.init.normal_(base.head.head.weight, std=.04)
    cfg = load_config(ROOT / 'configs/r20it3.yaml')
    cfg['model'].update(width=128, ffn_width=256, native_heads=4, qwen_width=32,
                        q_tokens=8, q_heads=4, grounded_heads=2)
    interface = dict(mean=torch.zeros(32), scale=torch.tensor(1.), native_scale=1.3)
    model = PhysicalModel(cfg, device='cpu', wan=copy.deepcopy(base), interface=interface)

    # The exposed read state must not change the official Wan computation.
    bs = torch.randn(1, 30, 128); bm = torch.randn(1, 30, 6, 128) * .05
    bl = torch.tensor([30]); bg = torch.tensor([[3, 2, 5]]); bc = torch.randn(1, 7, 128)
    with torch.no_grad():
        for site in model.injection_layers:
            original = base.blocks[site](bs, bm, bl, bg, base.freqs, bc, None)
            exposed, _ = native_block_with_read_state(
                base.blocks[site], bs, bm, bl, bg, base.freqs, bc)
            torch.testing.assert_close(original, exposed, atol=0, rtol=0)
        # The physical execution path must itself be exactly the native block
        # when no C read is supplied, not merely cancel in a difference.
        for site, physical in zip(model.injection_layers, model.physical_blocks):
            expected = base.blocks[site](bs, bm, bl, bg, base.freqs, bc, None)
            actual = physical._execute(bs, bm, bl, bg, base.freqs, bc, None, 'normal')
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            zero = torch.zeros_like(bs)
            actual = physical._execute(bs, bm, bl, bg, base.freqs, bc, zero, 'normal')
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    evidence = dict(words=torch.randn(6, 32), request_words=torch.randn(5, 32),
                    native_condition=torch.randn(6, 128) * .1,
                    word_groups=torch.tensor([0, 0, 0, 1, 1, 1]))
    sample = dict(latent=torch.randn(1, 4, 3, 4, 10), valid=torch.ones(4, 10),
                  times=torch.arange(3)[None] / 6, text=torch.randn(1, 7, 64))
    sigma, noise = torch.tensor(.7), torch.randn_like(sample['latent'])
    noisy = (1 - sigma) * sample['latent'] + sigma * noise

    with torch.no_grad():
        c, g = model.prepare_content(evidence, sample['text'])
        raw = c['raw']
        # R20FT C anchor: both source-C addresses start from the native input.
        torch.testing.assert_close(c['routing'], raw['native'], atol=0, rtol=0)
        torch.testing.assert_close(c['execution'], raw['native'], atol=0, rtol=0)
        assert 'word_memory' not in c and 'source_details' not in raw
        # The shared/specific split is exact and the specific mean is zero.
        torch.testing.assert_close(
            raw['route_shared'] + raw['route_specific'], raw['route'],
            atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            raw['execute_shared'] + raw['execute_specific'], raw['execute'],
            atol=1e-6, rtol=1e-5)
        assert raw['route_specific'].mean(1).abs().max() < 1e-5
        assert raw['execute_specific'].mean(1).abs().max() < 1e-5
        native_y, _ = model.velocity(noisy, None, sample['text'], sigma, c, g,
                                     sample['times'], physical_mode='off')
        initial_y, _ = model.velocity(noisy, None, sample['text'], sigma, c, g,
                                      sample['times'])
        torch.testing.assert_close(initial_y, native_y, atol=0, rtol=0)
        # The value path is also exactly closed at step 0 and only acts on V.
        physical = model.physical_blocks[0]
        read_c = physical.conditioning(
            torch.randn(1, 30, 128), c['routing'], c['execution'], specific=True)
        read_c = physical.read_norm(read_c)
        reference = physical._execute(bs, bm, bl, bg, base.freqs, bc, None, 'normal')
        off_value = physical._execute(bs, bm, bl, bg, base.freqs, bc, read_c, 'value_off')
        torch.testing.assert_close(off_value, reference, atol=0, rtol=0)
        # Specific path is closed at zero and can be opened by its own weights.
        base_read = physical.conditioning(
            bs, c['routing'], c['execution'], specific=False)
        closed = physical.conditioning(
            bs, c['routing'], c['execution'], specific=True)
        torch.testing.assert_close(closed, base_read, atol=0, rtol=0)
        with torch.no_grad():
            physical.conditioning.specific_key.weight.normal_(std=.02)
            physical.conditioning.specific_value.weight.normal_(std=.02)
        opened = physical.conditioning(
            bs, c['routing'], c['execution'], specific=True)
        assert (opened - base_read).abs().max() > 1e-6
        with torch.no_grad():
            physical.conditioning.specific_key.weight.zero_()
            physical.conditioning.specific_value.weight.zero_()
        # V update is closed at zero and changes the value only when opened.
        assert not physical.value_update.weight.any()
        with torch.no_grad():
            physical.value_update.weight.normal_(std=.02)
        changed = physical._execute(bs, bm, bl, bg, base.freqs, bc, read_c, 'normal')
        assert (changed - reference).abs().max() > 1e-6
        off = physical._execute(bs, bm, bl, bg, base.freqs, bc, read_c, 'value_off')
        torch.testing.assert_close(off, reference, atol=0, rtol=0)
        with torch.no_grad():
            physical.value_update.weight.zero_()
            physical.query_update.weight.normal_(std=.02)
            physical.key_update.weight.normal_(std=.02)
        # The write gain is an exact multiplier of the whole physical response.
        with torch.no_grad():
            physical.write_gain.fill_(1.0)
        one = physical.forward(bs, bs, bm, bl, bg, base.freqs, bc,
                               c['routing'], c['execution'], mode='normal')
        with torch.no_grad():
            physical.write_gain.fill_(2.0)
        two = physical.forward(bs, bs, bm, bl, bg, base.freqs, bc,
                               c['routing'], c['execution'], mode='normal')
        torch.testing.assert_close(two, one * 2, atol=1e-6, rtol=1e-5)
        with torch.no_grad():
            physical.write_gain.fill_(float(cfg['model']['write_gain_init']))
            physical.query_update.weight.zero_()
            physical.key_update.weight.zero_()

    # Verify every copied parameter belongs to the corresponding native depth.
    assert tuple(model.injection_layers) == (0, 7, 14, 21, 28)
    for site, physical in zip(model.injection_layers, model.physical_blocks):
        source = {name: value for name, value in
                  base.blocks[site].named_parameters() if 'lora' not in name}
        copied = dict(physical.native.named_parameters())
        assert set(source) == set(copied), (site, set(source) ^ set(copied))
        for name, value in source.items():
            torch.testing.assert_close(value.float(), copied[name].float(),
                                       atol=0, rtol=0)
        text = base.blocks[site].cross_attn
        torch.testing.assert_close(physical.conditioning.query.weight,
                                   text.q.weight.float(), atol=0, rtol=0)
        torch.testing.assert_close(physical.conditioning.key.weight,
                                   text.k.weight.float(), atol=0, rtol=0)
        torch.testing.assert_close(physical.conditioning.value.weight,
                                   text.v.weight.float(), atol=0, rtol=0)
        assert not physical.conditioning.video_to_content.weight.any()
        assert not physical.conditioning.specific_key.weight.any()
        assert not physical.conditioning.specific_value.weight.any()
        assert not physical.value_update.weight.any()
        assert not physical.query_update.weight.any()
        assert not physical.key_update.weight.any()
        assert abs(float(physical.write_gain) - 1.5) < 1e-6

    # Per-depth, independently owned modules: no multi-layer sharing.
    modules = ('conditioning', 'native', 'output', 'query_update', 'key_update',
               'value_update', 'read_norm', 'write_gain')
    for left in range(5):
        for right in range(left + 1, 5):
            for name in modules:
                assert getattr(model.physical_blocks[left], name) is not \
                    getattr(model.physical_blocks[right], name), (left, right, name)
    for left in range(5):
        for right in range(left + 1, 5):
            assert not torch.equal(model.physical_blocks[left].conditioning.key.weight,
                                   model.physical_blocks[right].conditioning.key.weight)
    for name in model.learned_names:
        model._role(name)

    before = model.base_bank.hashes(full=True)
    opt = torch.optim.AdamW(model.optim_groups(), lr=1e-3)
    for group in opt.param_groups:
        group['lr'] = 1e-3
    norms = {}
    for step in (0, 1, 2, 128):
        phase = model.set_phase(step)
        opt.zero_grad(set_to_none=True)
        values = backward_micro(model, evidence, sample, sample['text'],
                                sigma, noise, .03, 1)
        if step < 128:
            assert all(p.grad is None for p in model.wan.parameters())
        else:
            assert model.wan.blocks[0].self_attn.q.lora_b.grad is not None
        for name, parameter in model.named_parameters():
            if parameter.grad is not None:
                norms[name] = max(norms.get(name, 0.), float(parameter.grad.norm()))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    required = [
        'enhancement.seed', 'enhancement.route_update.weight',
        'enhancement.execute_update.weight', 'enhancement.block.ffn.0.weight',
        'physical_blocks.0.conditioning.query.weight',
        'physical_blocks.0.conditioning.key.weight',
        'physical_blocks.0.conditioning.value.weight',
        'physical_blocks.0.conditioning.video_to_content.weight',
        'physical_blocks.0.conditioning.specific_key.weight',
        'physical_blocks.0.conditioning.specific_value.weight',
        'physical_blocks.0.query_update.weight', 'physical_blocks.4.key_update.weight',
        'physical_blocks.0.value_update.weight', 'physical_blocks.4.value_update.weight',
        'physical_blocks.0.read_norm.weight',
        'physical_blocks.0.native.self_attn.v.weight',
        'physical_blocks.0.native.cross_attn.k.weight',
        'physical_blocks.0.native.ffn.0.weight', 'physical_blocks.4.output.weight',
        'physical_blocks.0.write_gain',
    ]
    for name in required:
        assert norms.get(name, 0.) > 0, (name, norms.get(name, 0.))
    model.assert_base_unchanged(before, full=True)
    assert all(not p.requires_grad for n, p in model.wan.named_parameters()
               if '.cross_attn.' in n)

    with torch.no_grad():
        c, g = model.prepare_content(evidence, sample['text'])
        plain, _ = model.velocity(noisy, None, sample['text'], sigma, c, g,
                                  sample['times'], physical_mode='off')
        empty, eg = model.prepare_content(dict(evidence, relations=['']), sample['text'])
        assert empty['raw']['route_shared'].abs().max() == 0
        assert empty['raw']['execute_shared'].abs().max() == 0
        no_condition, _ = model.velocity(noisy, None, sample['text'], sigma, empty, eg,
                                         sample['times'])
        torch.testing.assert_close(plain, no_condition, atol=0, rtol=0)
        active, _ = model.velocity(noisy, None, sample['text'], sigma, c, g,
                                   sample['times'])
        assert (active - plain).abs().max() > 1e-6

    # Route fidelity constrains only the shared mean, not slot-specific content.
    raw = c['raw']
    loss = model.enhancement.routing_fidelity(raw)
    shifted_specific = dict(raw, route_specific=raw['route_specific'] + 1.)
    torch.testing.assert_close(loss, model.enhancement.routing_fidelity(shifted_specific),
                               atol=0, rtol=0)
    shifted_shared = dict(raw, route_shared=raw['route_shared'] * 1.1)
    assert model.enhancement.routing_fidelity(shifted_shared) > loss

    # Asymmetric T/H/W RoPE coordinate test.
    probe = torch.randn(1, 30, 4, 32)
    rotated = native.rope_apply(probe, bg, base.freqs)
    expected = torch.empty_like(probe)
    split = [6, 5, 5]
    table = base.freqs.split(split, dim=1)
    for index in range(30):
        t = index // 10; h = (index // 5) % 2; windex = index % 5
        phase = torch.cat((table[0][t], table[1][h], table[2][windex]))
        value = torch.view_as_complex(probe[0, index].double().reshape(4, 16, 2))
        expected[0, index] = torch.view_as_real(value * phase).flatten(-2).float()
    torch.testing.assert_close(rotated, expected, atol=0, rtol=0)

    # Real serialization/restore path.
    with tempfile.TemporaryDirectory() as folder:
        path = save_checkpoint(model, opt, cfg, folder, 400, 1600)
        saved = torch.load(path, map_location='cpu', weights_only=False)
        assert saved['physical_source_layers'] == list(model.injection_layers)
        for name in ('conditioning.specific_key.weight',
                     'conditioning.specific_value.weight',
                     'value_update.weight', 'read_norm.weight', 'write_gain'):
            assert any(name in key for key in saved['model']), name
        restored = PhysicalModel(cfg, device='cpu', wan=copy.deepcopy(base),
                                 interface=interface)
        restored_opt = torch.optim.AdamW(restored.optim_groups(), lr=1e-3)
        restore_checkpoint(restored, restored_opt, path, cfg)
        with torch.no_grad():
            restored_c, restored_g = restored.prepare_content(evidence, sample['text'])
            restored_y, _ = restored.velocity(
                noisy, None, sample['text'], sigma, restored_c, restored_g,
                sample['times'])
            torch.testing.assert_close(restored_y, active, atol=0, rtol=0)

    print('PASS actual small Wan R20IT3: native start; exact 0/7/14/21/28 copies; '
          'R20FT C anchor; shared/specific split; zero-init K/V/Q specific and value '
          'paths; trainable write gain; no PWCA; gradients; serialization; empty '
          'condition; shared-only route fidelity; asymmetric RoPE. Quality is unproven.')


if __name__ == '__main__':
    main()
