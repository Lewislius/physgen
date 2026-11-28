"""Execution invariants for the IT5 repair; not evidence of generated quality."""
import copy
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap
from physical_content.common import load_config
from physical_content.grounded_physics import spatial_attention, native_block_with_read_state
from physical_content.model import PhysicalModel
from physical_content.objectives import backward_micro
from physical_content.process_supervision import observed_state_loss
from physical_content.conditioning_schedule import condition_mode
from guidance import guided_velocity
from physical_content.checkpointing import save_checkpoint, load_model_state
from physical_content.wan_loader import ensure_wan_namespace


def main():
    torch.set_num_threads(2)
    torch.manual_seed(119)
    ensure_wan_namespace({'paths': {'wan_code': '/home/liuzhirui/model/Wan2.2'}})
    # Official Wan's t5.py evaluates current_device in a class default during
    # import. This CPU-only test never constructs T5 or changes production code.
    current_device = torch.cuda.current_device
    torch.cuda.current_device = lambda: 0
    try:
        wan = importlib.import_module('wan.modules.model')
    finally:
        torch.cuda.current_device = current_device
    wan.flash_attention = lambda q, k, v, **kw: F.scaled_dot_product_attention(
        q.transpose(1, 2).float(), k.transpose(1, 2).float(),
        v.transpose(1, 2).float()).transpose(1, 2)
    # Independent dense masked-attention reference on an asymmetric grid.
    grid = torch.tensor([[3, 2, 5]])
    q, k, v = [torch.randn(1, 30, 4, 16) for _ in range(3)]
    coordinates = torch.cartesian_prod(torch.arange(3), torch.arange(2), torch.arange(5))
    delta = (coordinates[:, None]-coordinates[None]).abs()
    support = (delta[..., 0] == 0) & (delta[..., 1] <= 1) & (delta[..., 2] <= 1)
    reference = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
        v.transpose(1, 2), attn_mask=support).transpose(1, 2).flatten(2)
    got = spatial_attention(q, k, v, grid)
    torch.testing.assert_close(got, reference, rtol=2e-6, atol=5e-7)
    constant = torch.randn(1, 1, 4, 16).expand_as(v)
    change = (spatial_attention(q, k, constant, grid)
              - spatial_attention(q*3, k*.2, constant, grid))
    assert change.abs().max() < 2e-6
    value_changed = v.clone(); value_changed[:, 20:] += 10
    torch.testing.assert_close(spatial_attention(q, k, value_changed, grid)[:, :20], got[:, :20])

    base = wan.WanModel(model_type='t2v', dim=128, ffn_dim=256, num_heads=4,
        num_layers=30, text_len=12, text_dim=64, freq_dim=16,
        in_dim=4, out_dim=4, patch_size=(1, 2, 2)).eval()
    torch.nn.init.normal_(base.head.head.weight, std=.04)
    cfg = load_config(ROOT/'configs/r20it5.yaml')
    cfg['model'].update(width=128, ffn_width=256, native_heads=4, qwen_width=32,
                       q_tokens=8, q_heads=4, grounded_heads=2)
    interface = dict(mean=torch.zeros(32), scale=torch.tensor(1.), native_scale=1.3)
    model = PhysicalModel(cfg, device='cpu', wan=copy.deepcopy(base), interface=interface)
    state, modulation = torch.randn(1, 30, 128), torch.randn(1, 30, 6, 128)*.05
    lengths, context = torch.tensor([30]), torch.randn(1, 7, 128)
    route, execute = torch.randn(1, 8, 128), torch.randn(1, 8, 128)
    groups, text_mask = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]), torch.ones(1, 7, dtype=torch.bool)

    # Actual IT3 code provides an independent reference for the retained global
    # physics calculation. No old trained checkpoint enters the candidate.
    old_path = bootstrap.BASE/'experiments/physical_content_r20i3/physical_content/grounded_physics.py'
    spec = importlib.util.spec_from_file_location('it3_relation_reference', old_path)
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    physical = model.physical_blocks[1]
    with torch.no_grad():
        physical.query_update.weight.normal_(std=.002)
        physical.key_update.weight.normal_(std=.002)
        physical.conditioning.video_to_content.weight.normal_(std=.002)
    old_physical = old.GroundedPhysicalBlock(copy.deepcopy(base.blocks[7]))
    old_state = old_physical.state_dict(); new_state = physical.state_dict()
    for name in old_state:
        if name in new_state:
            old_state[name] = new_state[name].clone()
    old_physical.load_state_dict(old_state)
    with torch.no_grad():
        _, read_state, text_delta = native_block_with_read_state(base.blocks[7], state, modulation,
            lengths, grid, base.freqs, context)
        expected = old_physical(state, read_state, modulation, lengths, grid, base.freqs,
            context, route, execute, mode='value_off')
        actual, unused = physical(state, read_state, text_delta, modulation, lengths, grid,
            base.freqs, context, text_mask, base.blocks[7].cross_attn, base.blocks[7].norm3,
            route, execute, groups)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
        assert unused is None
        retained_error = float((actual-expected).abs().max())

    model = PhysicalModel(cfg, device='cpu', wan=copy.deepcopy(base), interface=interface)
    evidence = dict(words=torch.randn(6, 32), request_words=torch.randn(5, 32),
        native_condition=torch.randn(6, 128)*.1, word_groups=torch.tensor([0, 0, 0, 1, 1, 1]))
    sample = dict(latent=torch.randn(1, 4, 3, 4, 10), valid=torch.ones(4, 10),
        times=torch.arange(3)[None]/6, text=torch.randn(1, 7, 64))
    sigma, noise = torch.tensor(.5), torch.randn_like(sample['latent'])
    noisy = (1-sigma)*sample['latent']+sigma*noise
    before = model.base_bank.hashes(full=False)
    with torch.no_grad():
        content, groups = model.prepare_content(evidence, sample['text'])
        initial, no_process = model.velocity(noisy, None, sample['text'], sigma,
            content, groups, sample['times'])
        native, _ = model.velocity(noisy, None, sample['text'], sigma,
            content, groups, sample['times'], physical_mode='off')
        torch.testing.assert_close(initial, native, rtol=0, atol=0)
        assert no_process is None

    model.set_phase(128)
    optimizer = torch.optim.AdamW(model.optim_groups(), eps=1e-8, foreach=False)
    cfg['loss']['order_weight'] = 0.  # Check actual generation gradients alone.
    histories = []
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        backward_micro(model, evidence, sample, sample['text'], sigma, noise, 0., 1)
        gradients = {f'local_{i}': float(b.local_output.weight.grad.norm())
                     if b.local_output.weight.grad is not None else 0.
                     for i, b in enumerate(model.physical_blocks)}
        if step == 3:
            assert all(g > 0 for g in gradients.values()), gradients
            assert model.enhancement.execute_update.weight.grad.norm() > 0
            assert model.physical_blocks[0].native.self_attn.v.weight.grad.norm() > 0
            assert model.physical_blocks[0].native.ffn[0].weight.grad.norm() > 0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step(); histories.append(gradients)
    model.assert_base_unchanged(before)
    cfg['loss']['order_weight'] = .15
    optimizer.zero_grad(set_to_none=True)
    real_objectives = backward_micro(model, evidence, sample, sample['text'], sigma, noise, .03, 1)
    assert 'ordered_process' not in real_objectives
    # The process loss must correct the executed generator, not an auxiliary
    # representation disconnected from what inference actually uses.
    optimizer.zero_grad(set_to_none=True)
    content, groups = model.prepare_content(evidence, sample['text'])
    velocity, _ = model.velocity(noisy, None, sample['text'], sigma,
                                 content, groups, sample['times'])
    process_loss, _ = observed_state_loss(noisy-sigma*velocity, sample['latent'],
                                         sample['valid'], cell=4)
    process_loss.backward()
    named = dict(model.named_parameters())
    process_names = ['enhancement.execute_update.weight',
                     'physical_blocks.0.query_update.weight',
                     'physical_blocks.0.native.self_attn.v.weight']
    process_names += [f'physical_blocks.{i}.local_output.weight' for i in range(5)]
    process_gradients = {n: float(named[n].grad.norm()) if named[n].grad is not None else 0.
                         for n in process_names}
    assert all(v > 0 for v in process_gradients.values()), process_gradients
    # Check the actual trained small-Wan graph, not a mock branch equation.
    optimizer.zero_grad(set_to_none=True)
    off_report = backward_micro(model, evidence, sample, sample['text'], sigma,
                                noise, .03, 1, physical_off=True)
    assert off_report['write_relative_rms_max'] == 0 and off_report['weighted_route'] == 0
    assert any(p.grad is not None and p.grad.norm() > 0
               for n,p in model.named_parameters() if n.startswith('wan.'))
    assert all(p.grad is None or p.grad.norm() == 0
               for n,p in model.named_parameters() if not n.startswith('wan.'))
    model.set_phase(0)
    try:
        backward_micro(model, evidence, sample, sample['text'], sigma,
                       noise, .03, 1, physical_off=True)
    except ValueError as error:
        assert 'joint phase' in str(error)
    else:
        raise AssertionError('Physical-only dropout ran with a frozen generation path')
    model.set_phase(128)
    with torch.no_grad():
        content, groups = model.prepare_content(evidence, sample['text'])
        null_text = torch.zeros_like(sample['text'])
        null_content, null_groups = model.prepare_content(dict(evidence, relations=[]), null_text)
        vn,_ = model.velocity(noisy,None,null_text,sigma,null_content,null_groups,sample['times'],physical_mode='off')
        v0,_ = model.velocity(noisy,None,sample['text'],sigma,content,groups,sample['times'],physical_mode='off')
        vc,_ = model.velocity(noisy,None,sample['text'],sigma,content,groups,sample['times'])
        args=(model,noisy,None,sample['text'],null_text,sigma,content,groups,null_content,null_groups,sample['times'])
        for scale,expected in [(0.,vn+5*(v0-vn)),(1.,vn+5*(v0-vn)+(vc-v0)),(5.,vn+5*(vc-vn))]:
            got=guided_velocity(*args,physical_scale=scale)
            torch.testing.assert_close(got,expected,rtol=2e-5,atol=2e-6)
        disabled=guided_velocity(*args,physical_mode='off')
        torch.testing.assert_close(disabled,vn+5*(v0-vn),rtol=0,atol=0)
    sequence=json.loads(Path(cfg['train']['sample_sequence']).read_text())
    counts={p:{m:0 for m in ('full','text_only','null')} for p in ('interface','joint')}
    for cursor in range(1600):
        draws=torch.rand(2,generator=torch.Generator().manual_seed(cfg['train']['seed']*1000003+cursor))
        update=cursor//4+1; mode=condition_mode(draws[0],update,cfg)
        assert (mode=='null') == sequence['drop'][cursor]
        phase='interface' if update<=128 else 'joint'
        counts[phase][mode]+=1
    assert counts['interface']['text_only']==0 and counts['joint']['text_only']>0
    # Exercise the production sampler through TWO videos, controls and resume.
    # Only GPU placement and video codec/protocol IO are replaced here; actual
    # small-Wan outputs and the three-arm sampler remain the production code.
    import infer
    assert Path(infer.__file__).resolve().parent == ROOT
    assert Path(sys.modules['guidance'].__file__).resolve().parent == ROOT
    policy = cfg['inference']
    cfg['inference'] = dict(policy, steps=2)
    cases = [dict(id='VP001', caption='first test'), dict(id='VP002', caption='second test')]
    def inputs(case, task):
        text = sample['text'] + (0.1 if case['id']=='VP002' else 0.)
        return dict(text=text, null_text=torch.zeros_like(text), times=sample['times'][0]), dict(
            id=case['id'], duration=1., image=None)
    class Cache:
        def input(self, item, **kw):
            return dict(evidence, relations=[] if kw.get('drop') else ['physical process'])
    def decoder(value):
        return value[0, :3].permute(1, 0, 2, 3)
    with tempfile.TemporaryDirectory() as folder, \
            patch.object(torch.Tensor, 'cuda', lambda self, *a, **kw: self), \
            patch.object(torch, 'autocast', lambda *a, **kw: nullcontext()), \
            patch.object(infer, 'case_input', inputs), \
            patch.object(infer, 'load_noise', lambda case: noise.clone()), \
            patch.object(infer, 'write_video', lambda frames, path: path.write_bytes(b'test')), \
            patch.object(infer, 'verify_video', lambda path: None):
        args = SimpleNamespace(checkpoint=Path('cpu_test_only.pt'), suite='videophy40',
                               output=Path(folder), control_cache=None)
        for mode in ('normal', 'no_c', 'reasoning_swapped', 'coupled_cfg'):
            output = args.output/mode
            infer.generate_selected(model, decoder, Cache(), cfg, {'cases': cases}, cases,
                                    args, 400, cfg['revision'], mode, output)
            assert json.loads((output/'videophy40/summary.json').read_text())['completed_cases']==2
            for case in cases:
                record=json.loads((output/'videophy40/cases'/case['id']/'planned.json').read_text())
                expected_scale=5. if mode=='coupled_cfg' else 1.
                assert record['guidance']['physical_scale']==expected_scale
                assert record['sampler']['physical_scale']==expected_scale
            # Exact same provenance must resume without new model calls.
            with patch.object(model, 'velocity', side_effect=AssertionError('unexpected regeneration')):
                infer.generate_selected(model, decoder, Cache(), cfg, {'cases': cases}, cases,
                                        args, 400, cfg['revision'], mode, output)
    cfg['inference'] = policy
    with tempfile.TemporaryDirectory() as folder:
        path = save_checkpoint(model, optimizer, cfg, folder, 4, 16)
        restored = PhysicalModel(cfg, device='cpu', wan=copy.deepcopy(base), interface=interface)
        saved = torch.load(path, map_location='cpu', weights_only=False)
        load_model_state(restored, saved)
        with torch.no_grad():
            c1, g1 = model.prepare_content(evidence, sample['text'])
            c2, g2 = restored.prepare_content(evidence, sample['text'])
            a, _ = model.velocity(noisy, None, sample['text'], sigma, c1, g1, sample['times'])
            b, _ = restored.velocity(noisy, None, sample['text'], sigma, c2, g2, sample['times'])
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    report = dict(passed=True, independent_dense_local_reference=True,
        constant_visual_value_local_update_max=float(change.abs().max()),
        cross_frame_local_leakage=False, global_IT3_value_off_max_error=retained_error,
        source_and_injection_depths=list(model.injection_layers),
        initial_native_equivalence=True, original_native_weights_unchanged=True,
        generation_gradients=histories, exact_checkpoint_roundtrip=True,
        objectives=['generation FM/tail', 'IT3 route', 'generated-video observed time; no duplicate state MSE'],
        process_only_gradients=process_gradients,
        conditioning_schedule_counts=counts,
        physical_only_dropout_updates_video_lora_only=True,
        three_pass_actual_Wan_endpoints_checked=[0,1,5],
        production_sampler_two_cases_four_modes_and_resume_passed=True,
        objective_check=real_objectives, quality_improvement_proven=False,
        new_training_submitted=False)
    (ROOT/'reports/repair_execution_checks.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == '__main__':
    main()
