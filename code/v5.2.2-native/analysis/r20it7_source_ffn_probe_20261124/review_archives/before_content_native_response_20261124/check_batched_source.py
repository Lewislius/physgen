"""Compare batched FFN execution to the previous exact tiled formulation."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import types
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
package=types.ModuleType('wan')
package.__path__=['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan']=package
from wan.modules.model import WanAttentionBlock
from experiments.physical_content_r20i7.physical_content.source_response import SourceFFNResponse,response_tile
from experiments.physical_content_r20i7.physical_content.lora import FrozenBaseLoRALinear

path=Path(__file__).parent/'review_archives/before_batched_ffn_20261124/source_response.py'
spec=importlib.util.spec_from_file_location(
    'experiments.physical_content_r20i7.physical_content.previous_source_response',path)
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
torch.set_num_threads(2)
torch.manual_seed(71024)
native=WanAttentionBlock(24,56,3,cross_attn_norm=True).requires_grad_(False)
old=previous.SourceFFNResponse(native,query_chunk=4,source_chunk=2)
new=SourceFFNResponse(native,query_chunk=4,source_chunk=2)
with torch.no_grad():
    old.source_shift.weight.normal_(0,.05)
new.load_state_dict(old.state_dict())
for i in (0,2):
    native.ffn[i]=FrozenBaseLoRALinear(native.ffn[i],32,32)
    with torch.no_grad():
        native.ffn[i].lora_b.normal_(0,.005)
other=copy.deepcopy(native)
semantic=torch.randn(1,21,24)
ffn_input=torch.randn(1,21,24)
keys,values=torch.randn(1,5,24),torch.randn(1,5,24)
gate,target=torch.randn_like(semantic),torch.randn_like(semantic)


def run(executor,block,precomputed):
    executor.zero_grad(set_to_none=True)
    block.zero_grad(set_to_none=True)
    state=semantic.clone().requires_grad_()
    inp=ffn_input.clone().requires_grad_()
    k,v=keys.clone().requires_grad_(),values.clone().requires_grad_()
    counts={'up':0,'down':0}
    def count(name):
        def hook(*_):counts[name]+=1
        return hook
    handles=[block.ffn[0].register_forward_hook(count('up')),
             block.ffn[2].register_forward_hook(count('down'))]
    kwargs=dict(preactivation=block.ffn[0](inp)) if precomputed else {}
    output=executor(state,inp,(k,v),block.ffn,gate,(1,3,7),**kwargs)
    for handle in handles:handle.remove()
    (output-target).square().mean().backward()
    gradients={name:p.grad.clone() for name,p in executor.named_parameters() if p.grad is not None}
    gradients.update({f'native.{name}':p.grad.clone() for name,p in block.named_parameters() if p.grad is not None})
    gradients.update({name:value.grad for name,value in dict(state=state,input=inp,k=k,v=v).items()})
    return output.detach(),gradients,counts


expected,old_grad,old_calls=run(old,native,False)
actual,new_grad,new_calls=run(new,other,True)
assert old_grad.keys()==new_grad.keys()
output_error=float((expected-actual).abs().max())
gradient_error=max(float((old_grad[name]-new_grad[name]).abs().max()) for name in old_grad)
assert output_error<2e-6 and gradient_error<2e-6
assert old_calls==dict(up=6,down=6) and new_calls==dict(up=1,down=1)

with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16):
    old_probability,_=old.read(semantic,(keys,values))
    probability,_=new.read(semantic,(keys,values))
old_mass_error=float((old_probability.exp().float().sum(-1)-1).abs().max())
mass_error=float((probability.exp().sum(-1)-1).abs().max())
assert old_probability.dtype==torch.bfloat16 and probability.dtype==torch.float32
assert mass_error<1e-6 and old_mass_error>1e-4

# Early learned shifts can be much smaller than one BF16 increment near 1.
# Test the actual production tile with nonzero small modulation, not only zero.
base=torch.full((1,2,56),.5)
basis=torch.full((1,1,3,56),2e-4/3,requires_grad=True)
logp=torch.zeros(1,3,2,1)
mass=torch.zeros(1,2,1)
activation=torch.nn.GELU(approximate='tanh')
with torch.autocast('cpu',dtype=torch.bfloat16):
    precise=response_tile(base,logp,mass,basis,activation,1)
    bf16_shift=torch.einsum('bhqs,bshf->bqsf',torch.ones_like(logp),basis)
    rounded=activation(base[:,:,None]*(1+bf16_shift))-activation(base[:,:,None])
assert int(torch.count_nonzero(rounded))==0
assert bool((precise.abs()>0).all())
precise.square().sum().backward()
assert bool(torch.isfinite(basis.grad).all()) and float(basis.grad.abs().sum())>0

report=dict(scope='Small actual Wan FFN, nonzero source modulation and FFN LoRA; CPU FP32/BF16 autocast',
    output_max_error=output_error,gradient_max_error=gradient_error,
    small_forward_matrix_calls=dict(before=old_calls,after=new_calls),
    probability_dtype_before=str(old_probability.dtype),probability_dtype_after=str(probability.dtype),
    probability_row_sum_error_before=old_mass_error,probability_row_sum_error_after=mass_error,
    small_bf16_modulation_before=float(rounded.detach().abs().max()),
    small_bf16_modulation_after=float(precise.detach().abs().max()),
    untested=['full-size CUDA speed and peak memory','trained video quality and physical correctness'])
output=Path(__file__).with_name('batched_source_review.json')
output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
