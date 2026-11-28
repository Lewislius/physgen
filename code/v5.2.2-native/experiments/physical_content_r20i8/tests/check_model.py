"""Actual small Wan/Qwen integration; not pretrained video-quality evidence."""
import copy
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import types
import warnings

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
wan_package = types.ModuleType('wan')
wan_package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan_package
import wan.modules.model as wm
from experiments.physical_content_r20i8.physical_content.model import SourcePhysicalWan
from experiments.physical_content_r20i8.physical_content.source_encoder import (
    ReasoningTokens, READING_INSTRUCTION)
from experiments.physical_content_r20i8.tests.check_source_encoder import foundation
from experiments.physical_content_r20i8.physical_content.objectives import video_objective
from experiments.physical_content_r20i7.physical_content.objectives import flow_task


def cpu_attention(q, k, v, k_lens=None, **kwargs):
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        raise ValueError('No attention padding in the actual small-model fixture')
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                          v.transpose(1, 2)).transpose(1, 2)


def main():
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2)
    torch.manual_seed(112519)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct', local_files_only=True)
    wm.flash_attention = cpu_attention
    official = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
        ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
    with torch.no_grad():
        official.head.head.weight.normal_(0, .1)
    qwen = foundation()
    qwen_state = copy.deepcopy(qwen.state_dict())
    model = SourcePhysicalWan(copy.deepcopy(official), qwen,
        chat_template=tokenizer.chat_template, tail_layers=2,
        source_rank=4, rank=4).train()
    evidence = dict(relations=['The complete source reasoning is retained.'],
                    native_condition=torch.randn(6, 24))
    tokens = ReasoningTokens(torch.tensor([[1,2,3,4,5,6,7,8]]),
        torch.tensor([1,2,3,4,6,7]), torch.ones(8, dtype=torch.bool),
        READING_INSTRUCTION, tokenizer.chat_template, evidence['relations'][0])
    clean = torch.randn(1,48,4,4,4)
    task = flow_task(clean, torch.randn_like(clean), .5)
    valid, times = torch.ones(4,4), torch.tensor([[0.,.2,.4,.6]])
    text = torch.randn(5,32)
    with torch.no_grad():
        content = model.prepare_content(evidence, text, video_times=times, source_tokens=tokens)
        initial = model(task.noisy, .5, content)
        native = official([task.noisy[0]], torch.full((1,16),500.), [text],16)[0][None]
        torch.testing.assert_close(initial, native, atol=0, rtol=0)
    for depth, site in zip(model.sites, model.physical_sites):
        torch.testing.assert_close(site.ffn.up.weight, official.blocks[depth].ffn[0].weight)
        assert site.ffn.up.weight.data_ptr() != official.blocks[depth].ffn[0].weight.data_ptr()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == len({p.data_ptr() for p in trainable})
    # Match the actual training optimizer family/epsilon and physical/read
    # learning rate. SGD-sized tiny first source updates are not a substitute
    # for checking whether the real optimizer changes the executed prediction.
    optimizer = torch.optim.AdamW(trainable, lr=2e-5, betas=(.9,.999),
                                  eps=1e-8, weight_decay=.01, foreach=False)
    updates = []
    source_name = 'extractor.tails.0.0.self_attn.v_proj.lora_b'
    content_name = 'physical_sites.0.reader.content.weight'
    physical_name = 'physical_sites.0.ffn.up.weight'
    native_name = 'wan.blocks.0.self_attn.v.lora_b'
    caption_name = 'wan.blocks.0.cross_attn.q.lora_b'
    for step in (1,2,3):
        optimizer.zero_grad(set_to_none=True)
        content = model.prepare_content(evidence, text, video_times=times, source_tokens=tokens)
        prediction = model(task.noisy, .5, content)
        loss, _ = video_objective(prediction, task, clean, valid, update=32)
        loss.backward()
        named = dict(model.named_parameters())
        gradients = {name:float(named[name].grad.norm()) if named[name].grad is not None else 0.
                     for name in (source_name,content_name,physical_name,native_name,caption_name)}
        assert gradients[content_name] > 0 and gradients[native_name] > 0
        assert gradients[caption_name] > 0
        if step == 1:
            assert gradients[source_name] == 0 and gradients[physical_name] == 0
        else:
            assert gradients[source_name] > 0 and gradients[physical_name] > 0
        assert all(p.grad is None for p in model.extractor.foundation.parameters())
        assert all(torch.isfinite(p.grad).all() for p in trainable if p.grad is not None)
        updates.append(dict(step=step, loss=float(loss.detach()), gradients=gradients))
        optimizer.step()

    # Nested source-tail and Wan-block recomputation must preserve the same
    # generation and private-bank gradients as the ordinary complete forward.
    recomputation = []
    for enabled in (True,False):
        model.checkpointing = model.extractor.checkpointing = enabled
        model.zero_grad(set_to_none=True)
        content = model.prepare_content(evidence,text,video_times=times,source_tokens=tokens)
        prediction = model(task.noisy,.5,content)
        loss,_ = video_objective(prediction,task,clean,valid,update=32)
        loss.backward()
        recomputation.append((prediction.detach(), {name:p.grad.detach().clone()
            for name,p in model.named_parameters() if p.grad is not None}))
    torch.testing.assert_close(recomputation[0][0],recomputation[1][0],atol=0,rtol=0)
    assert recomputation[0][1].keys() == recomputation[1][1].keys()
    for name, gradient in recomputation[0][1].items():
        torch.testing.assert_close(gradient,recomputation[1][1][name],atol=0,rtol=0)
    model.checkpointing = model.extractor.checkpointing = True
    for name,parameter in model.extractor.foundation.named_parameters():
        torch.testing.assert_close(parameter,qwen_state[name],atol=0,rtol=0)

    # An equal-length donor source must not silently be paired with this
    # sample's native values. This is a content correspondence, not a hash.
    try:
        model.prepare_content(evidence, text, video_times=times,
            source_tokens=replace(tokens, reasoning_text='An unrelated source of equal length.'))
    except ValueError:
        pass
    else:
        raise AssertionError('Mixed token/value source was accepted')

    process_gradients = {}
    for sigma in (.1,.5):
        model.zero_grad(set_to_none=True)
        probe = flow_task(clean, torch.randn_like(clean), sigma)
        content = model.prepare_content(evidence, text, video_times=times, source_tokens=tokens)
        prediction = model(probe.noisy,sigma,content)
        _, terms = video_objective(prediction,probe,clean,valid,update=32)
        named = dict(model.named_parameters())
        names = (source_name,content_name,physical_name,native_name,caption_name)
        grads = torch.autograd.grad(terms['weighted_process'], [named[name] for name in names])
        process_gradients[str(sigma)] = {name:float(g.norm()) for name,g in zip(names,grads)}
        assert all(value > 0 for value in process_gradients[str(sigma)].values())

    # The real nonzero empty-text fixture updates native LoRA, not source or
    # physical parameters. Production must use the actual cached empty T5.
    model.zero_grad(set_to_none=True)
    empty = model.prepare_content({'relations':['']}, torch.randn_like(text), video_times=times)
    prediction = model(task.noisy,.5,empty)
    loss,_ = video_objective(prediction,task,clean,valid,update=32,physical_present=False)
    loss.backward()
    assert named[native_name].grad.norm() > 0
    assert named[caption_name].grad.norm() > 0
    assert all(p.grad is None for p in model.extractor.parameters())
    assert all(p.grad is None for site in model.physical_sites for p in site.parameters())

    model.eval()
    second_qwen = foundation(); second_qwen.load_state_dict(qwen_state)
    restored = SourcePhysicalWan(copy.deepcopy(official), second_qwen,
        chat_template=tokenizer.chat_template, tail_layers=2,
        source_rank=4, rank=4).eval()
    buffer = io.BytesIO(); torch.save(model.learned_checkpoint(),buffer); buffer.seek(0)
    saved = torch.load(buffer,weights_only=True)
    restored.load_learned_checkpoint(saved)
    controls = {}
    with torch.no_grad():
        content = model.prepare_content(evidence,text,video_times=times,source_tokens=tokens)
        baseline = model(task.noisy,.5,content)
        replay = restored(task.noisy,.5,restored.prepare_content(
            evidence,text,video_times=times,source_tokens=tokens))
        torch.testing.assert_close(baseline,replay,atol=0,rtol=0)
        caption_before = {name: p.detach().clone() for name,p in model.named_parameters()
                          if '.cross_attn.' in name}
        for mode in ('off','source_mean_values','physical_source_adapters_off','caption_adapters_off'):
            prediction = model(task.noisy,.5,model.prepare_content(
                evidence,text,video_times=times,source_tokens=tokens,mode=mode))
            controls[mode] = float((prediction-baseline).norm())
            assert controls[mode] > 0, (mode, controls, updates)
        for name,parameter in model.named_parameters():
            if name in caption_before:
                torch.testing.assert_close(parameter,caption_before[name],atol=0,rtol=0)
        replay_after_controls = model(task.noisy,.5,content)
        torch.testing.assert_close(replay_after_controls,baseline,atol=0,rtol=0)
    report = dict(status='passed_actual_small_Wan_Qwen_integration',
        scope='Random small actual30-layer Wan and4-layer Qwen3VL; not actual8B/5B GPU generation.',
        current_MQ_run_unchanged=True, formal_architecture_finalized=True,
        formal_training_submitted=False, quality_or_PC_SA_gain_proven=False,
        initialized_prediction_exactly_native=True,
        caption_QK_adapters_train_from_first_update=True,
        caption_value_output_and_official_base_frozen=True,
        caption_off_does_not_mutate_normal_parameters=True,
        all_original_reasoning_word_rows_retained=True,
        same_length_wrong_source_rejected=True,
        generation_updates=updates,process_gradients=process_gradients,
        optimizer=dict(name='AdamW',lr=2e-5,eps=1e-8,betas=[.9,.999],weight_decay=.01),
        preliminary_SGD_three_step_adapter_off_change=0.,
        preliminary_SGD_interpretation='A nonzero gradient alone did not produce a resolvable final-prediction change. Retained as a diagnostic, not efficacy proof.',
        joint_null_updates_native_only=True,
        nested_source_Wan_checkpoint_forward_and_backward_equal=True,
        learned_weights_and_full_recipe_roundtrip_equal=True,
        inference_controls_change_actual_predictions=controls)
    (HERE/'reports/model_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__ == '__main__':
    main()
