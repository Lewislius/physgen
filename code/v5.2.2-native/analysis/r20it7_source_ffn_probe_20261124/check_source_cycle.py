"""Check actual source roundtrip learning and its two constant-read failures.

This is a mechanism test, not evidence of generated video quality or physics.
"""
import copy
import json
from pathlib import Path
import sys
import types
import warnings

import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
package=types.ModuleType('wan')
package.__path__=['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan']=package
import wan.modules.model as wan_model
from experiments.physical_content_r20i7.physical_content.source_response import SourceFFNResponse,SourceKV
from experiments.physical_content_r20i7.physical_content.architecture import PhysicalVideoModel
from experiments.physical_content_r20i7.physical_content.objectives import flow_task,full_video_objective

torch.manual_seed(7765)
torch.set_num_threads(2)
warnings.filterwarnings('ignore',message='User provided device_type of .cuda., but CUDA is not available.*')


def attention(q,k,v,**kwargs):
    return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)


wan_model.flash_attention=attention
native=wan_model.WanAttentionBlock(dim=24,ffn_dim=56,num_heads=3).requires_grad_(False)
physical=SourceFFNResponse(native,source_width=32)
source=SourceKV(32,24)
words=F.layer_norm(torch.randn(1,7,32),(32,))
native_words=torch.randn(1,7,24)
semantic=torch.randn(1,48,24)
support=torch.ones(1,48);support[:,-8:]=0
target=words.detach()
variance=(target-target.mean(1,keepdim=True)).square().mean()
scale=variance+.1*target.square().mean()+1e-8
constant_floor=float(variance/scale)

# A common value at every source cannot retain word identity, even with
# position/source-dependent attention weights and a private learned decoder.
logp=torch.randn(1,3,48,7).log_softmax(-1).requires_grad_(True)
constant=torch.randn(1,3,1,8).expand(1,3,48,8).clone().requires_grad_(True)
outputs=[]
hook=physical.content_decoder.register_forward_hook(lambda m,a,o:outputs.append(o.detach()))
loss=physical.recover_source(logp,constant,target.requires_grad_(True),support)
assert float((outputs[-1]-outputs[-1].mean(1,keepdim=True)).abs().max())<1e-6
loss.backward()
assert target.grad is None
assert logp.grad is None  # reverse pooling cannot train a relabeling shortcut
assert torch.count_nonzero(constant.grad[:,:,-8:])==0
corrupted=constant.detach().clone();corrupted[:,:,-8:]+=10000
assert torch.allclose(physical.recover_source(logp,corrupted,target,support),loss.detach(),atol=1e-6)
constant_prediction_max_difference=float((outputs[-1]-outputs[-1].mean(1,keepdim=True)).abs().max())

# Uniform reads cannot retain word identity even when individual word values
# are rich. The normalized transpose is important: mass alone is not a code.
uniform=torch.full_like(logp,-torch.log(torch.tensor(7.)).item())
values=torch.randn(1,7,3,8)
_,heads=physical.read_content(uniform,values,return_heads=True)
uniform_loss=physical.recover_source(uniform,heads,target,support)
assert float((outputs[-1]-outputs[-1].mean(1,keepdim=True)).abs().max())<1e-6
hook.remove()

# Train the production operator, without any wrong-condition examples. Going
# below the best constant-decoder floor rules out those two constant solutions
# on this synthetic input; it does not establish video or causal performance.
optimizer=torch.optim.AdamW([p for p in list(physical.parameters())+list(source.parameters())
                            if p.requires_grad],lr=.01,weight_decay=0)
losses=[];gradients=[]
for step in range(100):
    optimizer.zero_grad(set_to_none=True)
    keys,value_bank=source(words,native_words)
    logp,values=physical.read(semantic,(keys,value_bank[0]))
    read,heads=physical.read_content(logp,values,return_heads=True)
    loss=physical.recover_source(logp,heads,words,support)
    loss.backward()
    if step in (0,1):
        gradients.append(dict(value=float(source.value_updates[0].weight.grad.norm()),
            query=float(physical.q.weight.grad.norm()),decoder=float(physical.content_decoder.weight.grad.norm())))
    optimizer.step();losses.append(float(loss.detach()))
assert gradients[0]['value']>0
assert gradients[1]['query']>0 and gradients[1]['decoder']>0
assert losses[-1]<constant_floor*.5,(losses[-1],constant_floor)

# A real complete 30-layer forward must pass the auxiliary explicitly through
# non-reentrant checkpointing. Off/text-only neither executes nor trains it.
base=wan_model.WanModel(model_type='ti2v',in_dim=48,out_dim=48,dim=24,ffn_dim=56,
    freq_dim=16,text_dim=32,num_heads=3,num_layers=30,text_len=8)
with torch.no_grad():base.head.head.weight.normal_(0,.1)
model=PhysicalVideoModel(base,dict(mean=torch.zeros(32),scale=torch.tensor(1.)),qwen_width=32,q_heads=4)
with torch.no_grad():
    for projection in model.enhancement.kv.value_updates:projection.weight.normal_(0,.01)
depth_evidence=dict(words=words[0].detach(),relations=['Synthetic material interaction.'],native_condition=native_words[0])
depth_text=torch.randn(1,5,32);depth_times=torch.tensor([[0.,.3,.6]])
with torch.no_grad():
    before=model.prepare_content(depth_evidence,depth_text,video_times=depth_times)['memory']
    model.enhancement.kv.value_updates[2].weight.add_(.001)
    after=model.prepare_content(depth_evidence,depth_text,video_times=depth_times)['memory']
    assert torch.equal(before[0],after[0])
    assert [not torch.equal(a,b) for a,b in zip(before[1],after[1])]==[False,False,True,False,False]
assert len({p.weight.data_ptr() for p in model.enhancement.kv.value_updates})==5
plain=copy.deepcopy(model);plain.checkpointing=False
clean=torch.randn(1,48,3,8,8)
task=flow_task(clean,torch.randn_like(clean),.5)
evidence=dict(words=words[0].detach(),relations=['Synthetic material interaction.'],native_condition=native_words[0])
text=torch.randn(1,5,32);times=torch.tensor([[0.,.3,.6]])
valid=torch.ones(8,8);valid[-2:]=0
records=[]
for module in (model,plain):
    content=module.prepare_content(evidence,text,video_times=times)
    prediction,cycle=module(task.noisy,task.frame_sigma,content,source_cycle=True,valid=valid)
    generation,_=full_video_objective(prediction,task,valid,fine_tail=True)
    (generation+.02*cycle).backward()
    assert all(block.content_decoder.weight.grad is not None and block.content_decoder.weight.grad.norm()>0
               for block in module.physical_blocks)
    records.append((prediction.detach(),cycle.detach()))
torch.testing.assert_close(*[r[0] for r in records],rtol=0,atol=0)
torch.testing.assert_close(*[r[1] for r in records],rtol=0,atol=0)
named=dict(plain.named_parameters())
error=max(float((p.grad-named[n].grad).abs().max()) for n,p in model.named_parameters()
          if p.requires_grad and p.grad is not None)
assert error<2e-6,error
with torch.no_grad():
    content=model.prepare_content(evidence,text,video_times=times)
    a=model(task.noisy,task.frame_sigma,content)
    b,cycle=model(task.noisy,task.frame_sigma,content,source_cycle=True,valid=valid)
    assert torch.equal(a,b)
    off,off_cycle=model(task.noisy,task.frame_sigma,content,mode='off',source_cycle=True,valid=valid)
    null=model.prepare_content(dict(relations=['']),text,video_times=times)
    null_prediction,null_cycle=model(task.noisy,task.frame_sigma,null,source_cycle=True,valid=valid)
    assert torch.equal(off,null_prediction) and float(off_cycle)==float(null_cycle)==0.
    assert len({p.data_ptr() for block in model.physical_blocks for p in block.content_decoder.parameters()})==5

report=dict(schema='R20IT7-conditioned-native-ffn-v8',
    scope='actual production operators on synthetic inputs and a tiny complete30-layer Wan; no quality claim',
    constant_read_cannot_encode_word_identity=True,uniform_read_cannot_encode_word_identity=True,
    original_target_detached=True,reverse_assignment_detached=True,padded_tokens_cannot_hide_source=True,
    best_constant_reconstruction_floor=constant_floor,initial_cycle=losses[0],final_cycle=losses[-1],
    gradients_first_two_steps=gradients,checkpoint_auxiliary_gradient_max_error=error,
    auxiliary_does_not_change_forward_prediction=True,text_only_and_off_have_no_auxiliary=True,
    five_decoders_independent=True,
    five_value_projections_independent=True,one_value_update_leaves_other_depth_values_unchanged=True,
    unproven=['correct-reasoning benefit on real videos','preservation of visual quality',
              'semantic/causal grounding beyond source information retention','full-size GPU execution'])
path=Path(__file__).with_name('source_cycle_review.json')
path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
