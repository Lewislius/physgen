"""Real cache interface and tiny Wan training-path checks, not quality evidence."""
import copy
import json
from pathlib import Path
import re
import sys
import types
import warnings

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
wan_namespace = types.ModuleType('wan')
wan_namespace.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan_namespace
import wan.modules.model as wan_model
from experiments.physical_content_r20i7.physical_content.architecture import PhysicalVideoModel
from experiments.physical_content_r20i7.physical_content.content import SourceMemory, matched_evidence
from experiments.physical_content_r20i7.physical_content.lora import install_video_lora
from experiments.physical_content_r20i7.physical_content.objectives import (
    flow_task, reconstruct_clean, full_video_objective, backward_full_video,
)
from experiments.physical_content_r20i7.physical_content.source_response import token_noise_levels

torch.manual_seed(1711)
torch.set_num_threads(2)
warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')


def cpu_attention(q, k, v, k_lens=None, **kwargs):
    if k_lens is not None:
        assert bool((k_lens == k.shape[1]).all())
    return F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2),
                                          v.transpose(1,2)).transpose(1,2)


wan_model.flash_attention = cpu_attention
report = {'scope': 'Existing cache interfaces plus small actual 30-layer Wan, CPU math attention',
          'not_proven': ['reasoning benefit on real generated videos', 'PC/SA/Joint gains',
                         'visual quality', 'CUDA kernels or full-size runtime/memory',
                         'mixed-noise improvement under normal sampling']}

# Three existing caches: no preprocessing and no model invocation to regenerate them.
cfg = json.loads((ROOT/'experiments/physical_content_r20i6_5/runs/fresh600_amp48_20261123T084411Z/config.json').read_text())
paths = cfg['paths']
actual_interface = torch.load(paths['interface_output'], map_location='cpu', weights_only=True)
report['cache_normalization'] = {k:list(actual_interface[k].shape) for k in ('mean','scale')}
actual_memory = SourceMemory(4096, 3072, 32, actual_interface)
report['source_memory_parameter_count'] = sum(p.numel() for p in actual_memory.parameters())
report['cache_samples'] = []
for sample in ('wisa0016856','source0000336','source0000233'):
    records = {k:torch.load(Path(paths[k+'_cache'])/(sample+'_text.pt'),
                           map_location='cpu', weights_only=True) for k in ('input','words','native_words')}
    evidence = matched_evidence(records['input'], records['words'], records['native_words'])
    assert re.findall(r'\S+', ' '.join(evidence['relations'])) == evidence['word_strings']
    with torch.no_grad():
        keys, values = actual_memory(evidence)
    assert torch.equal(keys[0], evidence['native_condition'].float())
    assert all(torch.equal(value,torch.zeros_like(value)) for value in values)
    report['cache_samples'].append({'sample':sample, 'sources':len(evidence['word_strings']),
        'width':keys.shape[-1], 'source_strings_aligned':True, 'native_key_anchor_exact':True,
        'initial_qwen_execution_value_zero':True})
del actual_memory, records, evidence, keys, values

base = wan_model.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
    ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
with torch.no_grad():
    base.head.head.weight.normal_(0,.1)
base.requires_grad_(False)
model = PhysicalVideoModel(copy.deepcopy(base), {'mean':torch.zeros(32),'scale':torch.tensor(2.)},
    qwen_width=32, q_heads=4)
install_video_lora(model.wan, {'base':{'video_lora_rank':32,'video_lora_alpha':32}})
trainable = [p for p in model.parameters() if p.requires_grad]
adapters = [(n,p) for n,p in model.wan.named_parameters() if n.endswith(('.lora_a','.lora_b'))]
for _,p in adapters:
    p.requires_grad_(False)
optimizer = torch.optim.SGD(trainable,lr=.03)

clean = torch.randn(1,48,3,8,8)
noise = torch.randn_like(clean)
text = torch.randn(5,32)
times = torch.tensor([[0., .3, .6]])
evidence = dict(relations=['A source about material and interaction.'],
    words=torch.randn(6,32), request_words=torch.randn(8,32),
    native_condition=torch.randn(6,24))
valid = torch.ones(8,8)
valid[-1] = 0
report['tasks'] = {}
for kind in ('uniform',):
    task = flow_task(clean,noise,.7,kind)
    assert torch.allclose(reconstruct_clean(task,task.target),clean,atol=5e-7)
    content = model.prepare_content(evidence,text,video_times=times)
    prediction = model(task.noisy,task.frame_sigma,content)
    native = base([task.noisy[0]],token_noise_levels(task.frame_sigma,4,4)[None]*1000,[text],48)[0][None]
    assert torch.equal(prediction,native), (kind,float((prediction-native).detach().abs().max()))
    exact, _ = full_video_objective(task.target,task,valid,fine_tail=True)
    assert float(exact) == 0
    padded_error = task.target.clone()
    padded_error[:,:,:,-1,:] += 100
    ignored, _ = full_video_objective(padded_error,task,valid,fine_tail=True)
    assert float(ignored) == 0
    report['tasks'][kind] = {'levels':task.frame_sigma.tolist(),
        'initial_prediction_error':float((prediction-native).detach().abs().max()),
        'clean_reconstruction_exact_with_target':True,'invalid_canvas_excluded':True}

gradients = []
for step in range(3):
    if step == 2:
        for _,p in adapters:
            p.requires_grad_(True)
    optimizer.zero_grad(set_to_none=True)
    task = flow_task(clean,noise,.7)
    prediction = model(task.noisy,task.frame_sigma,model.prepare_content(evidence,text,video_times=times))
    loss, terms = full_video_objective(prediction,task,valid,fine_tail=True)
    backward_full_video(loss)
    named = dict(model.named_parameters())
    names = ['enhancement.kv.value_updates.0.weight','physical_blocks.0.time_query.weight',
             'enhancement.kv.key_update.weight','physical_blocks.0.q.weight',
             'enhancement.blocks.0.q.weight','wan.blocks.0.ffn.0.lora_b',
             'wan.blocks.0.ffn.2.lora_b']
    values = {n:float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in names}
    if step == 0:
        assert values[names[0]] > 0 and values[names[-1]] == 0
        assert all(p.weight.grad is not None and p.weight.grad.norm()>0 for p in model.enhancement.kv.value_updates)
    if step == 1:
        assert all(values[n] > 0 for n in names[:4])
    if step == 2:
        assert all(v > 0 for v in values.values()), values
    gradients.append(values)
    optimizer.step()
report['actual_generation_gradients_over_physical_then_joint_steps'] = gradients
report['qwen_value_receives_first_step_generation_gradient']=gradients[0]['enhancement.kv.value_updates.0.weight']>0
report['all_depth_values_receive_first_step_generation_gradient']=True
report['schema']='R20IT7-conditioned-native-ffn-v8'
report['enhancement_receives_second_step_generation_gradient']=gradients[1]['enhancement.blocks.0.q.weight']>0
assert report['enhancement_receives_second_step_generation_gradient']

# Phase-two native LoRA must participate in the response as well as the main
# FFN. The no-physics comparator is the current adapted model, not the base.
with torch.no_grad():
    content = model.prepare_content(evidence,text,video_times=times)
    off = model(task.noisy,task.frame_sigma,content,mode='off')
    adapted_native = model.wan([task.noisy[0]],token_noise_levels(task.frame_sigma,4,4)[None]*1000,[text],48)[0][None]
    assert torch.equal(off,adapted_native)
report['off_matches_current_adapted_native'] = True

# Compare checkpoint backward against the same current parameters and task.
plain = copy.deepcopy(model)
plain.checkpointing = False
for module in (model,plain):
    module.zero_grad(set_to_none=True)
    prediction = module(task.noisy,task.frame_sigma,module.prepare_content(evidence,text,video_times=times))
    loss, _ = full_video_objective(prediction,task,valid,fine_tail=True)
    backward_full_video(loss)
plain_parameters = dict(plain.named_parameters())
error = max(float((p.grad-plain_parameters[n].grad).abs().max())
            for n,p in model.named_parameters() if p.requires_grad and p.grad is not None)
assert error < 2e-6, error
report['nested_checkpoint_generation_gradient_max_error'] = error
path = Path(__file__).with_name('learning_review.json')
path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'report':str(path),'cache_samples':report['cache_samples'],
                  'checkpoint_gradient_error':error},ensure_ascii=False))
