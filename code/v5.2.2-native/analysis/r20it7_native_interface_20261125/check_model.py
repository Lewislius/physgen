"""End-to-end small actual Wan checks for the isolated unsubmitted candidate."""
import copy
import json
from pathlib import Path
import sys
import types
import warnings

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
package = types.ModuleType('wan')
package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = package
import wan.modules.model as wan_model
from model import NativeInterfaceVideo
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from process import video_objective
from experiments.physical_content_r20i7.physical_content.source_response import token_noise_levels


def cpu_attention(q, k, v, k_lens=None, **kwargs):
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        raise ValueError('CPU probe only supports complete sequences')
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2)).transpose(1, 2)


def run():
    torch.manual_seed(72526)
    torch.set_num_threads(2)
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    wan_model.flash_attention = cpu_attention
    base = wan_model.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
        ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
    with torch.no_grad():
        base.head.head.weight.normal_(0, .1)
    model = NativeInterfaceVideo(copy.deepcopy(base), {'mean': torch.zeros(32), 'scale': torch.tensor(1.)},
                                source_width=32, source_heads=4, checkpointing=True).train()
    clean, noise = torch.randn(1, 48, 3, 4, 4), torch.randn(1, 48, 3, 4, 4)
    text = torch.randn(5, 32)
    times = torch.tensor([[0., .3, .6]])
    evidence = {'relations': ['The material responds to the interaction.'],
                'words': torch.randn(6, 32), 'native_condition': torch.randn(6, 24)}
    valid = torch.ones(4, 4)
    task = flow_task(clean, noise, .5)
    calls = []
    handles = [p.register_forward_pre_hook(lambda _m, _args, depth=d: calls.append(depth))
               for d, p in zip(model.sites, model.physical_blocks)]
    with torch.no_grad():
        content = model.prepare_content(evidence, text, video_times=times)
        initial = model(task.noisy, task.frame_sigma, content)
        native = base([task.noisy[0]], token_noise_levels(task.frame_sigma, 2, 2)[None]*1000,
                      [text], 12)[0][None]
        torch.testing.assert_close(initial, native, rtol=0, atol=0)
    for h in handles:
        h.remove()
    assert calls == [0, 7, 14, 21, 28], calls

    optimizer = torch.optim.SGD(model.optimizer_parameters(), lr=.05)
    assert {id(p) for group in optimizer.param_groups for p in group['params']} == {
        id(p) for name, p in model.named_parameters() if name in model.learned_names}
    records = []
    for step in (1, 2, 201):
        # Three disposable updates with phase settings 1/2/201; intervening
        # updates are not executed and are not claimed as training progress.
        phase = model.set_phase(step)
        optimizer.zero_grad(set_to_none=True)
        content = model.prepare_content(evidence, text, video_times=times)
        prediction = model(task.noisy, task.frame_sigma, content)
        objective, parts = video_objective(prediction, task, clean, valid, update=step)
        process_gradients = None
        if step == 201:
            names = ('physical_blocks.0.source_update.weight', 'physical_blocks.4.source_update.weight',
                     'physical_blocks.0.q.weight', 'wan.blocks.0.ffn.0.lora_b')
            named = dict(model.named_parameters())
            values = torch.autograd.grad(parts['weighted_process'], [named[n] for n in names], retain_graph=True)
            process_gradients = {n: float(g.norm()) for n, g in zip(names, values)}
            assert all(v>0 for v in process_gradients.values())
        objective.backward()
        chosen = ['physical_blocks.0.source_update.weight', 'physical_blocks.4.source_update.weight',
                  'physical_blocks.0.q.weight', 'source.blocks.0.q.weight',
                  'wan.blocks.0.ffn.0.lora_b', 'wan.blocks.28.ffn.2.lora_b']
        named = dict(model.named_parameters())
        gradients = {n: float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in chosen}
        assert all(named[f'physical_blocks.{j}.source_update.weight'].grad.norm() > 0 for j in range(5))
        if step <= 200:
            assert gradients[chosen[-1]] == 0 and gradients[chosen[-2]] == 0
        else:
            assert all(v > 0 for v in gradients.values())
        if step >= 2:
            assert all(gradients[n] > 0 for n in chosen[:-2])
        records.append({'phase_setting': step, 'phase': phase, 'gradients': gradients,
                        'process_gradients': process_gradients})
        before = named['wan.blocks.0.ffn.0.lora_b'].detach().clone()
        optimizer.step()
        after = named['wan.blocks.0.ffn.0.lora_b'].detach()
        assert torch.equal(before, after) if step <= 200 else not torch.equal(before, after)

    # Compare the same nonzero candidate under recomputation and ordinary
    # forward; a correct forward with the wrong recompute closure is unsafe.
    plain = copy.deepcopy(model)
    values = []
    grads = []
    for m, use in ((model, True), (plain, False)):
        m.zero_grad(set_to_none=True)
        content = m.prepare_content(evidence, text, video_times=times)
        y = m(task.noisy, task.frame_sigma, content, checkpointing=use)
        video_objective(y, task, clean, valid, update=201)[0].backward()
        values.append(y.detach())
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    torch.testing.assert_close(values[0], values[1], rtol=0, atol=0)
    assert grads[0].keys() == grads[1].keys()
    largest = 0.
    for name in grads[0]:
        torch.testing.assert_close(grads[0][name], grads[1][name], rtol=2e-5, atol=2e-7)
        largest = max(largest, float((grads[0][name]-grads[1][name]).abs().max()))

    with torch.no_grad():
        content = model.prepare_content(evidence, text, video_times=times)
        off = model(task.noisy, task.frame_sigma, content, mode='off')
        adapted = model.wan([task.noisy[0]], token_noise_levels(task.frame_sigma, 2, 2)[None]*1000,
                            [text], 12)[0][None]
        torch.testing.assert_close(off, adapted, rtol=0, atol=0)
    # The restored joint-null condition must train only the adapted native
    # path; it must not retain the target caption or a hidden physical source.
    model.zero_grad(set_to_none=True)
    null = model.prepare_content({'relations': ['']}, torch.randn(1, 32), video_times=times)
    assert null['memory'] is None
    unconditional = model(task.noisy, task.frame_sigma, null)
    video_objective(unconditional, task, clean, valid, update=201, physical_present=False)[0].backward()
    assert model.wan.blocks[0].ffn[0].lora_b.grad.norm() > 0
    assert all(p.source_update.weight.grad is None for p in model.physical_blocks)
    report = {'status': 'small_model_integration_passed',
              'scope': 'Actual small 30-layer Wan with CPU attention, synthetic data; not full-size or visual evidence',
              'injection_layers_observed': calls, 'initial_native_error': 0.,
              'phase_policy': {'physical_only': [1, 200], 'joint': [201, 400]},
              'actual_disposable_updates': 3,
              'temporarily_frozen_lora_present_in_optimizer': True,
              'joint_null_trains_native_lora_without_physical_content': True,
              'generation_gradients': records,
              'checkpointing_gradient_max_error': largest,
              'off_matches_current_adapted_native': True,
              'language_reconstruction_loss_removed': True,
              'output_process_supervision_in_backward': True,
              'original_experiment_modified': False, 'training_submitted': False,
              'visual_quality_improved': None, 'reasoning_causal_benefit_proven': False}
    (HERE/'model_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
