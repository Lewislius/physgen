"""CPU integration audit of a selected IT6 source tree; no trained weights saved."""
import argparse
import copy
import importlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

import torch
from torch.nn import functional as F


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--expect-legacy-negative', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    import bootstrap
    from physical_content.model import PhysicalModel
    from physical_content.objectives import objective_terms
    from physical_content.process_supervision import process_loss
    from physical_content.grounded_physics import native_block_with_semantic_state
    from train import lr_multiplier

    torch.set_num_threads(2)
    torch.manual_seed(62111)
    package = types.ModuleType('wan')
    package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
    package.__package__ = 'wan'
    sys.modules.setdefault('wan', package)
    with patch.object(torch.cuda, 'current_device', lambda: 0):
        wan_module = importlib.import_module('wan.modules.model')
    wan_module.flash_attention = lambda q, k, v, **kw: F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(),
        v.transpose(1, 2).float()).transpose(1, 2)
    base = wan_module.WanModel(model_type='t2v', dim=128, ffn_dim=256,
        num_heads=4, num_layers=30, text_len=12, text_dim=64, freq_dim=16,
        in_dim=4, out_dim=4, patch_size=(1, 2, 2)).eval()
    torch.nn.init.normal_(base.head.head.weight, std=.04)
    cfg = json.loads((args.source/'configs/r20it6.json').read_text())
    cfg['model'].update(qwen_width=32, q_heads=4, q_tokens=5)
    cfg['loss']['state_cell'] = 2
    interface = dict(mean=torch.zeros(32), scale=torch.tensor(1.))
    model = PhysicalModel(cfg, device='cpu', wan=copy.deepcopy(base), interface=interface)
    model.set_phase(129)
    with torch.no_grad():
        model.enhancement.word_update.weight.normal_(std=.003)
        for block in model.physical_blocks:
            for layer in (block.query_update, block.key_update, block.ffn_update):
                layer.weight.normal_(std=.003)
        for name, parameter in model.wan.named_parameters():
            if name.endswith('lora_b'):
                parameter.normal_(std=.001)

    own = dict(words=torch.randn(9, 32), request_words=torch.randn(6, 32),
               native_condition=torch.randn(9, 128), relations=['own reasoning'])
    donor = dict(words=torch.randn(7, 32), request_words=torch.randn(4, 32),
                 native_condition=torch.randn(7, 128), relations=['other reasoning'])
    caption = torch.randn(1, 7, 64)
    target = torch.randn(1, 4, 5, 6, 10)
    noise = torch.randn_like(target)
    sigma = torch.tensor(.5)
    noisy = (1-sigma)*target+sigma*noise
    valid = torch.ones(6, 10)
    valid[:, -1] = 0
    sample = dict(latent=target, valid=valid)
    report = dict(source=str(args.source), scope='actual small Wan CPU execution and production objectives',
                  saved_weights=False, quality_improvement_proven=False)

    requests = []
    handle = model.enhancement.register_forward_pre_hook(
        lambda module, values: requests.append(values[1].detach().clone()))
    content = model.prepare_content(own, caption, donor)
    handle.remove()
    preserved = requests[0].shape == requests[1].shape and torch.equal(requests[0], requests[1])
    report['negative_keeps_current_request'] = preserved
    assert preserved != args.expect_legacy_negative
    assert donor['request_words'].shape[0] == 4, 'Caller donor cache was mutated'
    assert content['memory'].requires_grad and not content['negative_memory'].requires_grad
    if preserved:
        changed = dict(donor, request_words=torch.randn(8, 32))
        alternate = model.prepare_content(own, caption, changed)
        torch.testing.assert_close(content['negative_memory'], alternate['negative_memory'], atol=0, rtol=0)
        report['donor_request_cannot_change_negative_read_memory'] = True
    with torch.no_grad():
        with_negative, _ = model(noisy, sigma, content)
        normal, _ = model(noisy, sigma, model.prepare_content(own, caption))
        torch.testing.assert_close(with_negative, normal, atol=0, rtol=0)
    report['negative_does_not_enter_generation'] = True

    # Compare each actual main-layer helper against the official block itself.
    after_text = {}
    for depth in model.injection_layers:
        block = model.wan.blocks[depth]
        x = torch.randn(1, 75, 128)
        mod = torch.randn(1, 75, 6, 128)*.1
        lengths = torch.tensor([75]); grid = torch.tensor([[5, 3, 5]])
        text = content['context']
        captures = []
        handle = block.norm2.register_forward_pre_hook(
            lambda module, values: captures.append(values[0].detach().clone()))
        expected = block(x, mod, lengths, grid, model.wan.freqs, text, None)
        handle.remove()
        actual, semantic = native_block_with_semantic_state(
            block, x, mod, lengths, grid, model.wan.freqs, text)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(semantic, captures[0], atol=0, rtol=0)
        after_text[str(depth)] = True
    report['official_main_forward_and_posttext_state'] = after_text

    # With nonzero physical writes and main LoRA, recomputation must preserve gradients.
    direct = copy.deepcopy(model); direct.checkpointing = False
    model.checkpointing = True
    first, first_terms = objective_terms(model, own, donor, sample, caption, sigma, noise, 129)
    second, second_terms = objective_terms(direct, own, donor, sample, caption, sigma, noise, 129)
    torch.testing.assert_close(first, second, atol=1e-7, rtol=1e-6)
    first.backward(); second.backward()
    parameters = dict(direct.named_parameters())
    compared = 0
    for name, parameter in model.named_parameters():
        other = parameters[name]
        assert (parameter.grad is None) == (other.grad is None), name
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad, atol=2e-7, rtol=2e-5, msg=name)
            compared += 1
    report['checkpoint_gradient_equivalence_parameters'] = compared
    report['native_text_frozen'] = not any(p.requires_grad for n, p in model.wan.named_parameters()
                                         if '.cross_attn.' in n)
    assert report['native_text_frozen']

    # Serialize real trained parameters and optimizer states, not aliased state dictionaries.
    model.checkpointing = False
    optimizer = torch.optim.AdamW(model.optim_groups(), betas=(.9, .999), eps=1e-8, foreach=False)
    optimizer.step(); optimizer.zero_grad(set_to_none=True)
    stream = io.BytesIO()
    torch.save(dict(config=cfg, model=model.trainable_state(), constants=model.constants(),
        source_layers=list(model.injection_layers), lora_targets=model.video_lora_targets,
        optimizer=optimizer.state_dict()), stream)
    stream.seek(0); saved = torch.load(stream, weights_only=False)
    restored = PhysicalModel(cfg, device='cpu', wan=copy.deepcopy(base), interface=interface)
    restored.restore_weights(saved); restored.set_phase(130); restored.checkpointing = False
    resumed_optimizer = torch.optim.AdamW(restored.optim_groups(), betas=(.9, .999), eps=1e-8, foreach=False)
    resumed_optimizer.load_state_dict(saved['optimizer'])
    for active, optim in [(model, optimizer), (restored, resumed_optimizer)]:
        for group in optim.param_groups:
            group['lr'] = cfg['train']['peak_lrs'][group['role']]*lr_multiplier(cfg, group['role'], 130)
        total, _ = objective_terms(active, own, donor, sample, caption, sigma, noise, 130)
        total.backward(); optim.step()
    named = dict(restored.named_parameters())
    for name in model.learned_names:
        torch.testing.assert_close(dict(model.named_parameters())[name], named[name], atol=0, rtol=0)
    report['nonzero_weights_optimizer_resume_exact'] = True

    # The temporal formula was inherited from the submitted IT5.2, not a new mechanism.
    old_path = Path(bootstrap.BASE)/'experiments/physical_content_r20i5_2/snapshots/20261120T104815Z/physical_content/process_supervision.py'
    spec = importlib.util.spec_from_file_location('it52_process_reference', old_path)
    previous = importlib.util.module_from_spec(spec); spec.loader.exec_module(previous)
    prediction = (target+.1*noise).requires_grad_()
    _, parts = process_loss(prediction, target, valid, cell=2)
    old, _ = previous.observed_state_loss(prediction, target, valid, cell=2)
    torch.testing.assert_close(parts['temporal'], old, atol=1e-7, rtol=1e-5)
    g_new = torch.autograd.grad(parts['temporal'], prediction, retain_graph=True)[0]
    g_old = torch.autograd.grad(old, prediction)[0]
    torch.testing.assert_close(g_new, g_old, atol=1e-7, rtol=1e-5)
    report['temporal_loss_equals_it52_value_and_gradient'] = True
    report['status'] = 'legacy_negative_mismatch_reproduced_other_checks_passed' if args.expect_legacy_negative else 'passed'
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
