"""Bounded CPU audit on actual Wan blocks; no video-quality or GPU claim."""
import copy
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from unittest.mock import patch
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap
from audit_contract import verify_depth_initialization, required_gradient_names
from physical_content.model import PhysicalModel
from physical_content.grounded_physics import time_encoding
from physical_content.process_supervision import ordered_pair_kl, process_loss
from physical_content.objectives import objective_terms, backward_micro
from sampling import sample as sample_video
from runtime import source_contract
from train import lr_multiplier


def main():
    torch.set_num_threads(2)
    torch.manual_seed(6406)
    package = types.ModuleType('wan')
    package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
    package.__package__ = 'wan'
    sys.modules.setdefault('wan', package)
    with patch.object(torch.cuda, 'current_device', lambda: 0):
        wan = importlib.import_module('wan.modules.model')
    wan.flash_attention = lambda q,k,v,**kw: F.scaled_dot_product_attention(
        q.transpose(1,2).float(), k.transpose(1,2).float(), v.transpose(1,2).float()).transpose(1,2)
    base = wan.WanModel(model_type='ti2v', dim=128, ffn_dim=256, num_heads=4,
        num_layers=30, text_len=12, text_dim=64, freq_dim=16, in_dim=4, out_dim=4,
        patch_size=(1,2,2)).eval()
    torch.nn.init.normal_(base.head.head.weight, std=.04)
    cfg = json.loads((ROOT/'configs/r20it6_4.json').read_text())
    cfg['model'].update(qwen_width=32, q_heads=4, local_query_chunk=11)
    cfg['loss']['state_query_chunk'] = 13
    interface = dict(mean=torch.zeros(32), scale=torch.tensor(1.))
    model = PhysicalModel(cfg, device='cpu', wan=copy.deepcopy(base), interface=interface)
    verify_depth_initialization(model)
    positive = dict(words=torch.randn(9,32), request_words=torch.randn(6,32),
                    native_condition=torch.randn(9,128), relations=['one full process'])
    wrong = dict(words=torch.randn(7,32), request_words=positive['request_words'],
                 native_condition=torch.randn(7,128), relations=['different reasoning'])
    empty = dict(positive, relations=[])
    caption = torch.randn(1,7,64)
    real = torch.randn(1,4,9,6,10)
    noise = torch.randn_like(real)
    sigma = torch.tensor(.5)
    noisy = .5*(real+noise)
    times = torch.arange(9, dtype=torch.float32)[None]*4/24
    valid = torch.ones(6,10)
    valid[:1] = 0
    sample = dict(latent=real, valid=valid, times=times)
    checks = {'depth_initialization_and_independence':True}
    model.set_phase(1)
    groups = model.optim_groups()
    named = dict(model.named_parameters())
    owned = [id(p) for g in groups for p in g['params']]
    assert len(owned) == len(set(owned)) == len(model.learned_names)
    assert set(owned) == {id(named[n]) for n in model.learned_names}
    assert not any(p.requires_grad for p in model.wan.parameters())
    for site in model.physical_blocks:
        assert all(p.requires_grad for p in site.parameters())
    checks['optimizer_exact_ownership'] = len(owned)

    observed, handles = {}, []
    for depth, site in zip(model.injection_layers, model.physical_blocks):
        def record(module, args, d=depth):
            observed[d] = args[0].detach().clone()
        def check(module, args, d=depth):
            torch.testing.assert_close(args[2], observed[d], rtol=0, atol=0)
        handles += [model.wan.blocks[depth].self_attn.register_forward_pre_hook(record),
                    site.register_forward_pre_hook(check)]
    with torch.no_grad():
        content = model.prepare_content(positive, caption, video_times=times)
        torch.testing.assert_close(content['memory'][0], positive['native_condition'], rtol=0, atol=0)
        initial, _ = model(noisy, sigma, content)
        off, _ = model(noisy, sigma, content, mode='off')
        expected = base([noisy[0]], sigma[None]*1000, [caption[0]], seq_len=9*3*5)[0][None]
        torch.testing.assert_close(initial, off, rtol=0, atol=0)
        torch.testing.assert_close(off, expected, rtol=1e-6, atol=1e-6)
        checks['initial_native_max_error'] = float((initial-expected).abs().max())
    for handle in handles: handle.remove()
    assert set(observed) == set(model.injection_layers)
    checks['actual_same_depth_feature_inputs'] = True

    interaction = model.physical_blocks[2].interaction
    idx, support = interaction.neighborhood((5,9,9), torch.device('cpu'))
    center = 2*81+4*9+4
    assert support[center].sum() == 205
    assert len(set(idx[center, support[center]].tolist())) == 205
    _, dense = interaction.neighborhood((5,9,9), torch.device('cpu'), extended=False)
    assert dense[center].sum() == 125
    assert support[0].sum() == 42
    checks['3d_neighborhood_counts'] = {'extended_interior':205, 'dense_interior':125, 'corner':42}
    grid = torch.tensor([[9,3,5]])
    a = time_encoding(torch.zeros(1,135,128), grid, times)
    b = time_encoding(torch.zeros(1,135,128), grid, times*2)
    assert (a-b).abs().max() > .1
    assert torch.equal(a[:,0], a[:,14]) and not torch.equal(a[:,0], a[:,15])
    checks['absolute_time_duration_and_spatial_broadcast'] = True

    required = required_gradient_names(model)
    before = {n:named[n].detach().clone() for n in required}
    frozen = {n:p.detach().clone() for n,p in model.wan.named_parameters()}
    optimizer = torch.optim.AdamW(groups, lr=1e-3, foreach=False)
    # Override audit optimizer rates only; production config remains unchanged.
    for group in optimizer.param_groups: group['lr'] = 1e-3
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        total, _ = objective_terms(model, positive, sample, caption, sigma, noise, step+1)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    grads = {n:float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in required}
    changes = {n:float((named[n].detach()-before[n]).norm()) for n in required}
    assert min(grads.values()) > 0, [n for n,g in grads.items() if not g > 0]
    assert min(changes.values()) > 0, [n for n,g in changes.items() if not g > 0]
    for n,p in model.wan.named_parameters():
        torch.testing.assert_close(p, frozen[n], rtol=0, atol=0)
    checks['actual_gradient_norms'] = grads
    checks['actual_parameter_changes'] = changes
    checks['frozen_backbone_unchanged_after_updates'] = True

    probes = ['enhancement.word_update.weight', 'physical_blocks.2.reader.q.weight',
              'physical_blocks.2.reader.v.weight', 'physical_blocks.2.reasoning_output.weight',
              'physical_blocks.2.interaction.q_condition.weight', 'physical_blocks.2.output.weight']
    _, terms = objective_terms(model, positive, sample, caption, sigma, noise, 32)
    checks['objective_gradients'] = {}
    for term in ('generation','weighted_process'):
        values = torch.autograd.grad(terms[term], [named[n] for n in probes],
                                      retain_graph=term=='generation', allow_unused=True)
        values = {n:float(g.norm()) if g is not None else 0. for n,g in zip(probes, values)}
        assert min(values.values()) > 0
        checks['objective_gradients'][term] = values

    with torch.no_grad():
        own, _ = model(noisy, sigma, model.prepare_content(positive, caption, video_times=times))
        alternate, _ = model(noisy, sigma, model.prepare_content(wrong, caption, video_times=times))
        sensitivities = {'changed_reasoning':float((own-alternate).norm())}
        for mode in ('reasoning_output_off','local_execution_off','time_condition_off'):
            result, _ = model(noisy, sigma, model.prepare_content(positive, caption, video_times=times), mode=mode)
            sensitivities[mode] = float((own-result).norm())
        assert min(sensitivities.values()) > 0
        checks['path_sensitivity_not_quality_evidence'] = sensitivities
        zero, _ = model(noisy, sigma, model.prepare_content(empty, caption, video_times=times))
        off, _ = model(noisy, sigma, model.prepare_content(positive, caption, video_times=times), mode='off')
        torch.testing.assert_close(zero, off, rtol=0, atol=0)

    model.zero_grad(set_to_none=True)
    model.set_phase(200)
    backward_micro(model, empty, sample, caption, sigma, noise, 200, 4)
    assert all(p.grad is None for p in model.parameters())
    model.set_phase(201)
    backward_micro(model, empty, sample, caption, sigma, noise, 201, 4)
    assert all(p.grad is not None and p.grad.norm() > 0 for n,p in model.wan.named_parameters() if n.endswith('lora_b'))
    assert all(p.grad is None for n,p in model.named_parameters() if not n.startswith('wan.'))
    lora_before = {n:p.detach().clone() for n,p in model.wan.named_parameters() if n.endswith('lora_b')}
    optimizer.step()
    for n,p in model.wan.named_parameters():
        if n.endswith('lora_b'):
            assert (p.detach()-lora_before[n]).norm() > 0
        elif not n.endswith('lora_a'):
            torch.testing.assert_close(p, frozen[n], rtol=0, atol=0)
    assert not any(p.requires_grad for n,p in model.wan.named_parameters() if '.cross_attn.' in n)
    assert lr_multiplier(cfg,'wan_video_lora',200) == 0
    assert lr_multiplier(cfg,'wan_video_lora',201) > 0
    assert lr_multiplier(cfg,'wan_video_lora',400) == 1
    assert lr_multiplier(cfg,'wan_video_lora',600) == cfg['train']['minimum_lr_ratio']
    assert lr_multiplier(cfg,'physics_write',600) == cfg['train']['minimum_lr_ratio']
    record = dict(config=copy.deepcopy(cfg), model={k:v.clone() for k,v in model.trainable_state().items()},
                  constants=model.constants(), source_layers=list(model.injection_layers),
                  lora_targets=model.video_lora_targets, source_contract=source_contract(cfg))
    restored = PhysicalModel(cfg, device='cpu', wan=copy.deepcopy(base), interface=interface)
    restored.restore_weights(record)
    with torch.no_grad():
        expected, _ = model(noisy, sigma, model.prepare_content(positive, caption, video_times=times))
        actual, _ = restored(noisy, sigma, restored.prepare_content(positive, caption, video_times=times))
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    for corrupted in (dict(record,source_layers=[0,1,2,3,4]), dict(record,source_contract={})):
        try: restored.restore_weights(corrupted)
        except ValueError: pass
        else: raise AssertionError('Invalid checkpoint provenance was accepted')
    checks['stage_text_only_arm_lora_update_and_checkpoint_roundtrip'] = True

    policy = dict(steps=2, shift=5., cfg=5.)
    with torch.no_grad():
        actual = sample_video(restored, noise, positive, empty, caption, torch.zeros_like(caption),
                              policy, video_times=times)
        expected = noise.clone()
        diffusion = torch.tensor([1.,5./6.,0.])
        pc = restored.prepare_content(positive, caption, video_times=times)
        nc = restored.prepare_content(empty, torch.zeros_like(caption), video_times=times)
        for i in range(2):
            vp, _ = restored(expected, diffusion[i], pc)
            vn, _ = restored(expected, diffusion[i], nc)
            expected += (diffusion[i+1]-diffusion[i])*(vn+5*(vp-vn))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    checks['two_arm_sampling_identical_forward'] = True

    spec = importlib.util.spec_from_file_location('pair_reference', ROOT/'design_checks/process_relation_probe.py')
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    target = torch.randn(12,2,2,12)
    estimate = torch.randn_like(target).requires_grad_(True)
    actual = ordered_pair_kl(estimate, target, torch.ones(2,2), chunk=7)
    expected = reference.pair_kl(estimate, target)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    ga, = torch.autograd.grad(actual, estimate, retain_graph=True)
    ge, = torch.autograd.grad(expected, estimate)
    torch.testing.assert_close(ga, ge, rtol=2e-4, atol=2e-6)
    exact, _ = process_loss(real, real, valid, query_chunk=13)
    assert abs(float(exact)) < 1e-6
    checks['production_pair_KL_matches_independent_formula_and_gradient'] = True

    with tempfile.TemporaryDirectory(prefix='it64_held_') as directory:
        held_cfg = json.loads((ROOT/'configs/r20it6_4.json').read_text())
        held_cfg.update(submission_hold=True, status='under_audit')
        held_path = Path(directory)/'held.json'
        held_path.write_text(json.dumps(held_cfg))
        for script, extra in [('train.py', []), ('run_candidate.py', []),
                              ('check_full_model.py',['--output',str(Path(directory)/'must_not_exist.json')])]:
            completed = subprocess.run([sys.executable, str(ROOT/script), '--config', str(held_path), *extra],
                                       text=True, capture_output=True)
            assert completed.returncode != 0
            assert ('held' in completed.stderr or 'not finalized' in completed.stderr or 'not been finalized' in completed.stderr)
    checks['held_entries_reject_before_GPU_or_training'] = True
    checks.update(status='passed', source_contract=source_contract(cfg),
                  scope='CPU actual small Wan with SDPA substitute, synthetic targets; no full-size GPU or quality proof',
                  quality_improvement_proven=False, production_checkpoint_saved=False)
    path = ROOT/'reports/code_integration_audit.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(checks, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in checks.items() if k not in ('source_contract','actual_gradient_norms','actual_parameter_changes','objective_gradients')},ensure_ascii=False))


if __name__ == '__main__':
    main()
