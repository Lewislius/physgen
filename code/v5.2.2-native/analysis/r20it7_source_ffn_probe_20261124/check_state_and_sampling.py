"""Tiny actual Wan checkpoint/CFG contracts, not trained video evidence."""
import copy
import io
import json
from pathlib import Path
import sys
import types
import warnings
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
package = types.ModuleType('wan')
package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = package
import wan.modules.model as wan_model
from experiments.physical_content_r20i7.physical_content.model import PhysicalModel
from experiments.physical_content_r20i7.physical_content.source_response import SourceFFNResponse
from experiments.physical_content_r20i7.sampling import sample, swap_reasoning

torch.set_num_threads(2)
torch.manual_seed(1717)
warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')


def cpu_attention(q,k,v,k_lens=None,**kwargs):
    if k_lens is not None:
        assert bool((k_lens == k.shape[1]).all())
    return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2)).transpose(1,2)


wan_model.flash_attention = cpu_attention
base = wan_model.WanModel(model_type='ti2v',in_dim=48,out_dim=48,dim=24,
    ffn_dim=56,freq_dim=16,text_dim=32,num_heads=3,num_layers=30,text_len=8)
with torch.no_grad():
    base.head.head.weight.normal_(0,.1)
base.requires_grad_(False)
cfg = dict(version='R20IT7-interface-test-only',
    model=dict(qwen_width=32,q_heads=4,injection_layers=[0,7,14,21,28]),
    base=dict(video_lora_rank=32,video_lora_alpha=32),
    train=dict(gradient_checkpointing=True,interface_updates=200,matrix_weight_decay=.01,
               peak_lrs=dict(wan_video_lora=2e-5,enhancement=5e-5,physics_write=3e-5,physics_read=2e-5)))
interface = dict(mean=torch.zeros(32),scale=torch.tensor(2.))
model = PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),interface=interface).eval()
# Nonzero connections make omissions in restoration/sampling observable. These
# are synthetic interface-test values and are never saved as candidate weights.
with torch.no_grad():
    for projection in model.enhancement.kv.value_updates:projection.weight.normal_(0,.02)
    model.enhancement.kv.key_update.weight.normal_(0,.02)
    model.wan.blocks[7].ffn[0].lora_b.normal_(0,.002)
    model.wan.blocks[7].ffn[2].lora_b.normal_(0,.002)

assert model.set_phase(200) == 'physical_generation'
assert not any(p.requires_grad for p in model.wan.parameters())
record = model.model_record()
assert 'wan.blocks.7.ffn.2.lora_b' in record['model']
group_ids = [id(p) for g in model.optim_groups() for p in g['params']]
named = dict(model.named_parameters())
assert len(group_ids) == len(set(group_ids)) == len(model.learned_names)
assert set(group_ids) == {id(named[n]) for n in model.learned_names}
assert model.set_phase(201) == 'joint'
assert model.wan.blocks[7].ffn[2].lora_b.requires_grad
assert not model.wan.blocks[7].cross_attn.v.weight.requires_grad

buffer = io.BytesIO()
torch.save(record,buffer)
buffer.seek(0)
restored_record = torch.load(buffer,map_location='cpu',weights_only=False)
restored = PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),
    interface=dict(mean=torch.ones(32),scale=torch.tensor(9.))).eval()
restored.restore_weights(restored_record)
restored.set_phase(201)
noise = torch.randn(1,48,2,4,4)
text,null_text = torch.randn(5,32),torch.randn(1,32)
times = torch.tensor([[0.,.4]])
evidence = dict(sample='target',relations=['Material changes after interaction.'],
    words=torch.randn(3,32),native_condition=torch.randn(3,24),request_words=torch.randn(5,32),
    word_positions=torch.arange(3),word_groups=torch.zeros(3,dtype=torch.long),
    word_strings=['Material','after','interaction'])
null = dict(relations=[''])
with torch.no_grad():
    original_content = model.prepare_content(evidence,text,video_times=times)
    restored_content = restored.prepare_content(evidence,text,video_times=times)
    first = model(noise,torch.tensor(.5),original_content)
    second = restored(noise,torch.tensor(.5),restored_content)
    assert torch.equal(first,second)
    value_off = model.prepare_content(evidence,text,video_times=times,qwen_value=False)
    assert torch.equal(original_content['memory'][0],value_off['memory'][0])
    assert all(torch.equal(value,torch.zeros_like(value)) for value in value_off['memory'][1])
    assert any(not torch.equal(a,b) for a,b in zip(original_content['memory'][1],value_off['memory'][1]))
    assert torch.equal(model(noise,torch.tensor(.5),value_off),
                       model(noise,torch.tensor(.5),original_content,mode='off'))

broken = dict(restored_record,source_layers=[0,1,2,3,4])
try:
    restored.restore_weights(broken)
except ValueError:
    pass
else:
    raise AssertionError('Wrong injection depths must not be loaded')

calls = []
handle = model.register_forward_pre_hook(lambda _m,args: calls.append(args[2]['memory'] is not None))
policy = dict(steps=2,shift=5.,cfg=5.)
actual = sample(model,noise,evidence,null,text,null_text,policy,video_times=times)
handle.remove()
assert calls == [True,False,True,False]
with torch.no_grad():
    positive = model.prepare_content(evidence,text,video_times=times)
    negative = model.prepare_content(null,null_text,video_times=times)
    expected = noise.clone()
    grid = torch.linspace(1,0,3)
    grid = 5*grid/(1+4*grid)
    for i in range(2):
        conditional = model(expected,grid[i],positive)
        unconditional = model(expected,grid[i],negative)
        expected += (grid[i+1]-grid[i])*(unconditional+5*(conditional-unconditional))
assert torch.equal(actual,expected)

# The new diagnostic replaces source values by their own per-video mean. It
# must keep native text, keys and negative CFG arm unchanged; it is not used in
# training and is not a test that a deliberately damaged video scores worse.
mean_memories=[]
mean_hook=model.register_forward_pre_hook(lambda _m,args: mean_memories.append(args[2]['memory']))
sample(model,noise,evidence,null,text,null_text,policy,video_times=times,mode='source_mean_values')
mean_hook.remove()
for index,memory in enumerate(mean_memories):
    if index%2:
        assert memory is None
    else:
        assert torch.equal(memory[0],positive['memory'][0])
        assert len(memory[1])==5
        for value,original in zip(memory[1],positive['memory'][1]):
            torch.testing.assert_close(value,original.mean(1,keepdim=True).expand_as(value),rtol=0,atol=0)

donor = dict(evidence,sample='donor',words=torch.randn(4,32),native_condition=torch.randn(4,24),
    relations=['Other reasoning.'],word_positions=torch.arange(4),
    word_groups=torch.zeros(4,dtype=torch.long),word_strings=['a','b','c','d'])
swapped = swap_reasoning(evidence,donor)
assert swapped['request_words'] is evidence['request_words']
assert swapped['words'] is donor['words'] and swapped['native_condition'] is donor['native_condition']
assert swapped['word_strings'] == donor['word_strings']
assert evidence['words'].shape[0] == 3

# The official loader keeps linear weights in BF16. Verify copied trainable
# matrices become FP32 instead of inheriting BF16 optimizer storage.
half_block = copy.deepcopy(base.blocks[7]).to(dtype=torch.bfloat16)
physics = SourceFFNResponse(half_block)
assert all(p.dtype == torch.float32 for p in physics.parameters() if p.requires_grad)
assert half_block.cross_attn.q.weight.dtype == torch.bfloat16
with torch.autocast('cpu',dtype=torch.bfloat16):
    delta = physics(torch.randn(1,8,24),torch.randn(1,8,24),
                    (torch.randn(1,3,24),torch.zeros(1,3,24)),
                    half_block.ffn,torch.randn(1,8,24),(2,2,2),times)
assert int(torch.count_nonzero(delta)) == 0

report = dict(scope='CPU tiny actual Wan and BF16-native block; synthetic nonzero interface weights',
    checkpoint_prediction_max_error=float((first-second).abs().max()),
    frozen_phase_lora_in_checkpoint=True, optimizer_parameter_coverage='complete and unique',
    wrong_depth_record_rejected=True, sampling_calls=calls,
    two_pass_cfg5_max_error=float((actual-expected).abs().max()),
    qwen_value_off_equals_off_and_is_not_a_separate_benefit_control=True,
    source_mean_control_preserves_keys_text_and_cfg_arms=True,
    swapped_source_rows_complete_target_request_retained=True,
    bf16_native_trainable_copies_fp32=True,
    untested=['CUDA attention/autocast','full-size memory/runtime','training resume optimizer/RNG loop',
              'real video quality and PC/SA/Joint'])
path = Path(__file__).with_name('state_sampling_review.json')
path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'report':str(path),'restore_error':report['checkpoint_prediction_max_error'],
                  'cfg_error':report['two_pass_cfg5_max_error'],'calls':calls}))
