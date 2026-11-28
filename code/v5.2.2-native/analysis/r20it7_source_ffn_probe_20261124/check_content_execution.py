"""Targeted execution algebra and ordinary FM checks, not quality claims."""
import copy
import json
import math
from pathlib import Path
import sys
import types
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
package=types.ModuleType('wan')
package.__path__=['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan']=package
from wan.modules.model import WanAttentionBlock
from experiments.physical_content_r20i7.physical_content.source_response import (
    SourceFFNResponse,native_linear_no_bias)
from experiments.physical_content_r20i7.physical_content.objectives import (
    flow_task,reconstruct_clean,full_video_objective)
from experiments.physical_content_r20i7.physical_content.lora import FrozenBaseLoRALinear
from experiments.physical_content_r20i7.physical_content.content import SourceMemory,normalize

torch.manual_seed(71240)
torch.set_num_threads(2)
block=WanAttentionBlock(dim=24,ffn_dim=56,num_heads=3)
block.requires_grad_(False)
physics=SourceFFNResponse(block)
semantic,visual=torch.randn(1,6,24),torch.randn(1,6,24)
gate=torch.randn(1,6,24)
keys,values=torch.randn(1,4,24),torch.randn(1,4,24)
times=torch.tensor([[0.,.4]])
geometry=(2,1,3)
def execute(memory):
    return physics(semantic,visual,memory,block.ffn,gate,geometry,times)

initial_values=torch.zeros_like(values,requires_grad=True)
initial=execute((keys,initial_values))
assert torch.equal(initial,torch.zeros_like(initial))
initial.sum().backward()
assert initial_values.grad.norm()>0
assert not hasattr(physics,'source_gain')

# The shared current native operators must include phase-two LoRA, while both
# biases are excluded from a source-dependent correction.
for index in (0,2):
    block.ffn[index]=FrozenBaseLoRALinear(block.ffn[index],rank=4,alpha=4)
    with torch.no_grad():block.ffn[index].lora_b.normal_(0,.01)
logp,v=physics.read(semantic,(keys,values))
heads=logp.exp()@v.transpose(1,2)
read=F.linear(heads.transpose(1,2).flatten(2),physics.o.weight)
up,activation,down=block.ffn
preactivation=up(visual).float()
expected=native_linear_no_bias(activation(preactivation+native_linear_no_bias(read,up))-
                              activation(preactivation),down)*gate
actual=execute((keys,values))
torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-6)

# Direct execution has no source-independent affine term even with nonzero
# native biases and trained LoRA. No gate, mean subtraction or clipping used.
zero_value=execute((keys,torch.zeros_like(values)))
assert torch.equal(zero_value,torch.zeros_like(zero_value))
with torch.no_grad():
    one=torch.randn(1,1,24)
    symmetric=torch.cat((one,-one),dim=1)
    symmetric_result=execute((torch.zeros_like(symmetric),symmetric))
assert symmetric_result.abs().max()<1e-7
# Former per-source nonlinear response can write with a zero mean source.
b=torch.tensor(.7)
p=torch.tensor([.5,-.5])
former=(F.gelu(b*(1+p))-F.gelu(b)).mean()
assert former.abs()>1e-3

physics.zero_grad(set_to_none=True)
actual=execute((keys.requires_grad_(),values.requires_grad_()))
actual.square().mean().backward()
assert keys.grad.norm()>0 and values.grad.norm()>0
assert physics.q.weight.grad.norm()>0 and physics.k.weight.grad.norm()>0
assert block.ffn[0].lora_b.grad.norm()>0 and block.ffn[2].lora_b.grad.norm()>0

# A concrete limitation of amplitude-only fusion: at zero visual activation it
# cannot execute any source value or learn that value from a nonzero target.
# The conditioned native activation has both a response and a source gradient.
inactive_block=WanAttentionBlock(dim=24,ffn_dim=56,num_heads=3).requires_grad_(False)
with torch.no_grad():inactive_block.ffn[0].bias.zero_()
inactive_physics=SourceFFNResponse(inactive_block)
inactive_input=torch.zeros_like(visual)
inactive_logp,inactive_values=inactive_physics.read(semantic,(keys.detach(),values.detach()))
inactive_read=inactive_physics.read_content(inactive_logp,inactive_values)
inactive_base=inactive_block.ffn[0](inactive_input)
old_inactive=native_linear_no_bias(inactive_block.ffn[1](inactive_base)*
    native_linear_no_bias(inactive_read,inactive_block.ffn[0]),inactive_block.ffn[2])
new_inactive=inactive_physics(semantic,inactive_input,(keys.detach(),values.detach()),
    inactive_block.ffn,torch.ones_like(gate),geometry,times)
assert float(old_inactive.detach().abs().max())==0 and float(new_inactive.detach().abs().max())>0
inactive_zero=torch.zeros_like(values,requires_grad=True)
inactive_delta=inactive_physics(semantic,inactive_input,(keys.detach(),inactive_zero),
    inactive_block.ffn,torch.ones_like(gate),geometry,times)
inactive_delta.sum().backward()
assert inactive_zero.grad.norm()>0

clean=torch.randn(1,48,5,4,4)
noise=torch.randn_like(clean)
task=flow_task(clean,noise,.4)
torch.testing.assert_close(task.noisy,.6*clean+.4*noise)
assert torch.equal(task.frame_sigma,torch.full((5,),.4))
torch.testing.assert_close(reconstruct_clean(task,task.target),clean,rtol=1e-5,atol=5e-7)
loss,_=full_video_objective(task.target,task,torch.ones(4,4),fine_tail=True)
assert float(loss)==0

# Exercise trained, nonzero K/V bridges: zero-initialized bridges would hide a
# request-value bypass regardless of whether that bypass had actually gone.
memory=SourceMemory(32,24,4,dict(mean=torch.zeros(32),scale=torch.tensor(1.)))
with torch.no_grad():
    memory.kv.key_update.weight.normal_(0,.05)
    for projection in memory.kv.value_updates:projection.weight.normal_(0,.05)
source=dict(relations=['An interaction changes the material.'],words=torch.randn(4,32),
            native_condition=torch.randn(4,24),request_words=torch.randn(5,32))
changed_request=dict(source,request_words=torch.randn(5,32))
changed_reasoning=dict(source,words=torch.randn(4,32))
with torch.no_grad():
    own=memory(source)
    request_changed=memory(changed_request)
    reasoning_changed=memory(changed_reasoning)
    assert all(torch.equal(a,b) for a,b in zip((own[0],*own[1]),(request_changed[0],*request_changed[1])))
    assert all(not torch.equal(a,b) for a,b in zip((own[0],*own[1]),(reasoning_changed[0],*reasoning_changed[1])))
    def former_source(evidence):
        w=evidence['words'][None]
        context=torch.cat((evidence['request_words'][None],w),dim=1)
        enhanced=w
        for layer in memory.blocks:enhanced=layer(enhanced,context)
        return memory.kv(normalize(enhanced),evidence['native_condition'][None])
    former_own,former_request=former_source(source),former_source(changed_request)
    former_request_effect=max(float((a-b).abs().max()) for a,b in zip((former_own[0],*former_own[1]),(former_request[0],*former_request[1])))
    assert former_request_effect>0

# A small source increment must alter the physical forward, not merely have a
# surrogate gradient through a BF16 rounding operation. Use a fixed native
# preactivation so the comparison isolates source arithmetic from backbone AMP.
torch.manual_seed(171718)
precision_block=WanAttentionBlock(dim=24,ffn_dim=56,num_heads=3).requires_grad_(False)
precision_physics=SourceFFNResponse(precision_block)
ph,pu,pg=torch.randn(1,6,24),torch.randn(1,6,24),torch.randn(1,6,24)
pk,pv=torch.zeros(1,4,24),torch.ones(1,4,24)
increment=torch.full_like(pv,2e-4,requires_grad=True)
preactivation=precision_block.ffn[0](pu)
def precision_forward(value):
    return precision_physics(ph,pu,(pk,value),precision_block.ffn,pg,
                             geometry,times,preactivation=preactivation)
with torch.autocast('cpu',dtype=torch.bfloat16):
    mixed=precision_forward(pv)
    mixed_changed=precision_forward(pv+increment)
mixed_changed.sum().backward()
with torch.no_grad():
    full=precision_forward(pv)
    full_changed=precision_forward(pv+increment.detach())
torch.testing.assert_close(mixed,full,rtol=0,atol=0)
torch.testing.assert_close(mixed_changed,full_changed,rtol=0,atol=0)
assert not torch.equal(mixed,mixed_changed) and increment.grad.norm()>0

# BF16 official matrices plus nonzero LoRA must still use the same current
# effective FFN weights, without a BF16 round-trip in the physical path.
small_base=torch.nn.Linear(24,56).to(torch.bfloat16)
small_lora=FrozenBaseLoRALinear(small_base,rank=4,alpha=4)
with torch.no_grad():small_lora.lora_b.normal_(0,.01)
precision_input=torch.randn(1,6,24,requires_grad=True)
with torch.autocast('cpu',dtype=torch.bfloat16):
    precision_output=native_linear_no_bias(precision_input,small_lora)
expected_output=F.linear(precision_input,small_base.weight.float())+small_lora.scale*F.linear(
    F.linear(precision_input,small_lora.lora_a),small_lora.lora_b)
torch.testing.assert_close(precision_output,expected_output,rtol=0,atol=0)
precision_output.square().mean().backward()
assert small_lora.lora_a.grad.norm()>0 and small_lora.lora_b.grad.norm()>0

report=dict(schema='R20IT7-conditioned-native-ffn-v8',
    scope='CPU actual small Wan FFN, nonzero synthetic learned values; no video-quality evaluation',
    initial_zero_response=True,
    current_native_lora_formula_max_error=float((actual.detach()-expected.detach()).abs().max()),
    absent_value_response_max=float(zero_value.detach().abs().max()),
    symmetric_source_response_before=float(former),
    symmetric_source_response_after=float(symmetric_result.abs().max()),
    source_key_gradient=float(keys.grad.norm()),source_value_gradient=float(values.grad.norm()),
    ordinary_noise_levels=task.frame_sigma.tolist(),
    request_value_bypass_before=former_request_effect,request_value_bypass_after=0.,
    qwen_reasoning_key_change=float((own[0]-reasoning_changed[0]).abs().max()),
    qwen_reasoning_value_change=max(float((a-b).abs().max()) for a,b in zip(own[1],reasoning_changed[1])),
    small_source_increment=float(increment.detach()[0,0,0]),
    physical_forward_increment_under_bf16_autocast=float((mixed_changed-mixed).detach().abs().max()),
    physical_source_math_matches_fp32=True,
    bf16_native_lora_physical_projection_matches_fp32=True,
    zero_visual_activation_old_response=float(old_inactive.detach().abs().max()),
    zero_visual_activation_new_response=float(new_inactive.detach().abs().max()),
    zero_visual_activation_source_gradient=float(inactive_zero.grad.norm()),
    unproven=['correct reasoning yields better real generated processes',
              'reader avoids common-mean or weak-attention solutions',
              'fixed40 PC>=3.9, SA>=3.25 and visual quality'])
Path(__file__).with_name('content_execution_review.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
