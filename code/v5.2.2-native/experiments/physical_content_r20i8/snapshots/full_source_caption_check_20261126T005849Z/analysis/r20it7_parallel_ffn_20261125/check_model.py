"""Whole-video actual small Wan/Qwen generation and process learning checks."""
import copy
import io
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
wan_package = types.ModuleType('wan')
wan_package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan_package
import wan.modules.model as wm
from model import MetaQueryPhysicalWan
from check_metaqueries import tiny_qwen
from objectives import video_objective, normalized_kl
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def cpu_attention(q, k, v, k_lens=None, **kwargs):
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        raise ValueError('The CPU fixture has no attention sequence padding')
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                          v.transpose(1, 2)).transpose(1, 2)


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(112528)
    wm.flash_attention = cpu_attention
    # The normalized KL must match the literal KL away from the small-noise
    # limit, remain finite at the limit, and retain the correct derivative.
    logq = torch.randn(2, 7, dtype=torch.float64).log_softmax(-1)
    direction = torch.randn(2, 7, dtype=torch.float64, requires_grad=True)
    for sigma in (.5, .001):
        actual = normalized_kl(logq, direction, sigma)
        expected = (logq.exp()*(logq-(logq+sigma*direction).log_softmax(-1))).sum(-1)/sigma**2
        torch.testing.assert_close(actual, expected, atol=1e-9, rtol=2e-8)
        g1 = torch.autograd.grad(actual.sum(), direction, retain_graph=True)[0]
        g2 = torch.autograd.grad(expected.sum(), direction, retain_graph=True)[0]
        torch.testing.assert_close(g1, g2, atol=1e-10, rtol=1e-8)
    limit = normalized_kl(logq, direction, 0.)
    centered = direction-(logq.exp()*direction).sum(-1, keepdim=True)
    torch.testing.assert_close(limit, .5*(logq.exp()*centered.square()).sum(-1))
    assert bool(torch.isfinite(normalized_kl(logq, direction*1e6, .5)).all())

    official = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
        ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
    with torch.no_grad():
        official.head.head.weight.normal_(0, .1)
    model = MetaQueryPhysicalWan(copy.deepcopy(official), tiny_qwen(),
        {'mean': torch.zeros(32), 'scale': torch.tensor(1.)}, source_width=32,
        source_heads=4, queries_per_site=4, rank=4).train()
    assert len(model.lora_targets) == 180
    assert all(not p.requires_grad for block in model.wan.blocks for p in block.cross_attn.parameters())
    for depth, site in zip(model.sites, model.physical_sites):
        torch.testing.assert_close(site.ffn.up.weight, official.blocks[depth].ffn[0].weight)
        torch.testing.assert_close(site.ffn.down.weight, official.blocks[depth].ffn[2].weight)
        assert site.ffn.up.weight.data_ptr() != official.blocks[depth].ffn[0].weight.data_ptr()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == len({p.data_ptr() for p in trainable})
    clean = torch.randn(1, 48, 4, 4, 4)
    task = flow_task(clean, torch.randn_like(clean), .5)
    valid, times = torch.ones(4, 4), torch.tensor([[0., .2, .4, .6]])
    evidence = dict(relations=['Whole causal reasoning fixture.'],
        words=torch.randn(6, 32), native_condition=torch.randn(6, 24))
    text, prefix = torch.randn(5, 32), torch.tensor([[1, 2, 3, 4, 5, 6]])
    with torch.no_grad():
        initial = model.prepare_content(evidence, text, video_times=times, prefix_ids=prefix)
        actual = model(task.noisy, .5, initial)
        expected = official([task.noisy[0]], torch.full((1, 16), 500.), [text], 16)[0][None]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    optimizer = torch.optim.SGD(trainable, lr=.02)
    updates = []
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        content = model.prepare_content(evidence, text, video_times=times, prefix_ids=prefix)
        predicted = model(task.noisy, .5, content)
        total, parts = video_objective(predicted, task, clean, valid, update=32)
        total.backward()
        named = dict(model.named_parameters())
        chosen = [f'physical_sites.{i}.reader.content.weight' for i in range(5)]
        chosen += [f'metaquery.queries.{i}' for i in range(5)]
        chosen += ['enhancers.0.query_to_source.weight', 'physical_sites.0.ffn.up.weight',
                   'wan.blocks.0.self_attn.q.lora_b', 'wan.blocks.28.self_attn.v.lora_b',
                   'wan.blocks.21.ffn.0.lora_b']
        gradients = {n: float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in chosen}
        assert all(gradients[n] > 0 for n in chosen[:5])
        assert gradients['wan.blocks.28.self_attn.v.lora_b'] > 0
        if step == 2:
            assert all(v > 0 for v in gradients.values()), gradients
        assert all(p.grad is None and not p.requires_grad for p in model.metaquery.backbone.parameters())
        updates.append(dict(step=step, total=float(total.detach()), gradients=gradients))
        optimizer.step()

    # The process objective must reach the actual extraction/execution/native
    # video paths, not merely an auxiliary state that inference never uses.
    model.zero_grad(set_to_none=True)
    predicted = model(task.noisy, .5, model.prepare_content(evidence, text,
        video_times=times, prefix_ids=prefix))
    _, terms = video_objective(predicted, task, clean, valid, update=32)
    names = ('metaquery.queries.0', 'physical_sites.0.reader.content.weight',
             'physical_sites.0.ffn.up.weight', 'wan.blocks.0.self_attn.v.lora_b')
    named = dict(model.named_parameters())
    gradients = torch.autograd.grad(terms['weighted_process'], [named[n] for n in names])
    process_gradients = {n: float(g.norm()) for n, g in zip(names, gradients)}
    assert all(v > 0 for v in process_gradients.values())
    # Complete checkpoint recomputation must preserve both generators' graphs.
    plain = copy.deepcopy(model)
    plain.checkpointing = False
    plain.metaquery.backbone.gradient_checkpointing_disable()
    plain.metaquery.checkpointing = False
    outputs, gradients = [], []
    for candidate in (model, plain):
        candidate.zero_grad(set_to_none=True)
        content = candidate.prepare_content(evidence, text, video_times=times, prefix_ids=prefix)
        prediction = candidate(task.noisy, .5, content)
        objective, _ = video_objective(prediction, task, clean, valid, update=32)
        objective.backward()
        outputs.append(prediction.detach())
        gradients.append({n: p.grad.detach().clone() for n, p in candidate.named_parameters()
                          if p.requires_grad and p.grad is not None})
    torch.testing.assert_close(*outputs, atol=0, rtol=0)
    assert gradients[0].keys() == gradients[1].keys()
    for name in gradients[0]:
        torch.testing.assert_close(gradients[0][name], gradients[1][name], atol=0, rtol=0)
    # A native empty-string T5 encoding is NONZERO. Zeroing its feature tensor
    # is a different input and must not be substituted for the cached null arm.
    # This small fixture represents a cached empty-string encoding; production
    # must read the existing actual null_text cache used by IT6 sampling.
    model.zero_grad(set_to_none=True)
    null_text = torch.randn_like(text)
    empty = model.prepare_content({'relations': ['']}, null_text, video_times=times)
    prediction = model(task.noisy, .5, empty)
    null_objective, _ = video_objective(prediction, task, clean, valid,
                                      update=32, physical_present=False)
    null_objective.backward()
    assert named['wan.blocks.0.self_attn.v.lora_b'].grad.norm() > 0
    assert all(p.grad is None for site in model.physical_sites for p in site.parameters())
    blob = io.BytesIO()
    torch.save(model.state_dict(), blob)
    blob.seek(0)
    plain.load_state_dict(torch.load(blob, weights_only=True), strict=True)
    changes = {}
    with torch.no_grad():
        baseline = model(task.noisy, .5, model.prepare_content(evidence, text,
            video_times=times, prefix_ids=prefix))
        restored = plain(task.noisy, .5, plain.prepare_content(evidence, text,
            video_times=times, prefix_ids=prefix))
        torch.testing.assert_close(restored, baseline, atol=0, rtol=0)
        for mode in ('off', 'metaquery_off', 'source_mean_values'):
            controlled = model(task.noisy, .5, model.prepare_content(evidence, text,
                video_times=times, prefix_ids=prefix, mode=mode))
            changes[mode] = float((controlled-baseline).norm())
            assert changes[mode] > 0
    report = dict(status='complete_small_Wan_Qwen_path_implemented',
        scope='Actual small 30-layer Wan and two-layer Qwen3 text architectures, random weights/fixtures, two discarded updates',
        initial_native_prediction_max_error=0., actual_native_depths=list(model.sites),
        native_video_ffn_lora_targets=len(model.lora_targets), native_caption_attention_frozen=True,
        physical_FFNs_initialized_from_matching_native_depth=True,
        generation_gradients=updates, process_gradients=process_gradients,
        frozen_MLLM_unchanged=True, private_depth_parameters=True,
        complete_source_memory_retained=True, null_condition_trains_native_video_adapters=True,
        checkpoint_forward_backward_equal=True, checkpoint_roundtrip_equal=True,
        control_prediction_changes=changes, low_sigma_KL_math_checked=True,
        actual_pretrained_generation_and_PC_SA_improvement_proven=False,
        formal_training_submitted=False)
    (HERE/'model_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'generation_gradients'}, indent=2))


if __name__ == '__main__':
    main()
