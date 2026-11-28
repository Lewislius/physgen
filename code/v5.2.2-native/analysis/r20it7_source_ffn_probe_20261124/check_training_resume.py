"""Exercise the actual IT7 update/resume loop, not video-quality evidence."""
import copy
import argparse
import io
import json
from pathlib import Path
import random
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
from experiments.physical_content_r20i7.physical_content.training import TrainingSession,schedules
from experiments.physical_content_r20i7.physical_content.data import TrainingData,CachedReasoning

torch.set_num_threads(2)
torch.manual_seed(7124)
random.seed(7124)
warnings.filterwarnings('ignore',message='User provided device_type of .cuda., but CUDA is not available.*')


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
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',type=Path,default=ROOT/'experiments/physical_content_r20i7/configs/final600_blk96.json')
parser.add_argument('--output',type=Path,default=Path(__file__).with_name('training_resume_review.json'))
args=parser.parse_args()
cfg = json.loads(args.config.read_text())
production_cfg = copy.deepcopy(cfg)
cfg['version'] = 'IT7-CPU-training-resume-test-only'
cfg['model'] = dict(qwen_width=32,q_heads=4,injection_layers=[0,7,14,21,28])
cfg['train'].update(max_updates=5,interface_updates=2,gradient_accumulation=4,physics_warmup=1,video_lora_warmup=1,
                    peak_end_update=4,unique_samples=20)
cfg['train']['peak_lrs'] = {k:2e-3 for k in cfg['train']['peak_lrs']}
interface = dict(mean=torch.zeros(32),scale=torch.tensor(2.))


class TinyData:
    def __init__(self):
        self.samples=[]
        for i in range(20):
            self.samples.append(dict(id=f'synthetic_{i}',caption='Synthetic training-loop input',
                latent=torch.randn(1,48,2,4,4),text=torch.randn(1,5,32),
                valid=torch.ones(4,4),times=torch.tensor([[0.,.4]]),
                evidence=dict(sample=f'synthetic_{i}',relations=['Interaction changes material.'],
                    words=torch.randn(3,32),native_condition=torch.randn(3,24),request_words=torch.randn(5,32))))

    def __len__(self):
        return len(self.samples)

    def get(self,index,device):
        assert torch.device(device).type == 'cpu'
        return self.samples[index]


class TinyEvidence:
    def input(self,sample,drop=False):
        return dict(relations=['']) if drop else sample['evidence']


data = TinyData()


def session():
    model=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),interface=interface)
    return TrainingSession(model,data,TinyEvidence(),autocast=False)


def roundtrip(record):
    stream=io.BytesIO()
    torch.save(record,stream)
    stream.seek(0)
    return torch.load(stream,map_location='cpu',weights_only=False)


continuous = session()
rows = [continuous.step(audit_source_gradient=True),continuous.step()]
assert rows[0]['audited_generation_value_gradient']>0 and rows[0]['audited_source_value_gradient']>0
assert all(row['source_cycle']>0 and row['weighted_source_cycle']>0 for row in rows)
assert not any(p.requires_grad for p in continuous.model.wan.parameters())
assert not any(p in continuous.optimizer.state for n,p in continuous.model.named_parameters()
               if n.startswith('wan.') and n.endswith(('.lora_a','.lora_b')))
boundary_record = roundtrip(continuous.record())
saved_torch_rng = torch.get_rng_state().clone()
saved_python_rng = random.getstate()
rows += [continuous.step(),continuous.step()]
joint_record = roundtrip(continuous.record())
rows.append(continuous.step())
assert any(float(v.abs().sum())>0 for n,v in continuous.model.model_record()['model'].items()
           if n.startswith('wan.') and n.endswith('.lora_b'))

resumed = session()
resumed.restore(boundary_record)
assert torch.equal(torch.get_rng_state(),saved_torch_rng)
assert random.getstate() == saved_python_rng
restored_rows = [resumed.step(),resumed.step(),resumed.step()]
assert rows[2:] == restored_rows
first,second = continuous.model.model_record()['model'],resumed.model.model_record()['model']
maximum = max(float((first[n]-second[n]).abs().max()) for n in first)
assert maximum == 0.

# Resume again after LoRA already has optimizer moments, not only at activation.
joint_resumed = session()
joint_resumed.restore(joint_record)
assert joint_resumed.step() == rows[-1]
third = joint_resumed.model.model_record()['model']
assert all(torch.equal(first[n],third[n]) for n in first)
expected_state = continuous.optimizer.state_dict()
actual_state = joint_resumed.optimizer.state_dict()
assert expected_state['param_groups'] == actual_state['param_groups']
for number,values in expected_state['state'].items():
    assert values.keys() == actual_state['state'][number].keys()
    for key,value in values.items():
        assert torch.equal(value,actual_state['state'][number][key])

arms,tasks = schedules(production_cfg['train'])
assert len(arms) == production_cfg['train']['unique_samples']
assert arms.count('text_only') == round(len(arms)*production_cfg['train']['condition_probabilities']['text_only'])
boundary=production_cfg['train']['interface_updates']*production_cfg['train']['gradient_accumulation']
assert set(arms[:boundary]) == {'joint'} and set(tasks) == {'uniform'}
observed = [sample for row in rows for sample in row['examples']]
assert [sample['id'] for sample in observed] == [f'synthetic_{i}' for i in range(20)]
assert sum(sample['condition']=='text_only' for sample in observed) == 1
assert {sample['task'] for sample in observed} == {'uniform'}
assert [r['phase'] for r in rows] == ['physical_generation']*2+['joint']*3

# A few real inputs exercise the production cache reader and seconds mapping.
actual_data = TrainingData(production_cfg)
cache_cfg=copy.deepcopy(production_cfg)
reviewed=cache_cfg['paths'].get('reviewed_reasoning_cache')
reviewed_ready=bool(reviewed and (Path(reviewed)/'ready.json').is_file())
if reviewed and not reviewed_ready:
    # Encoding has its separate authorized GPU task. This CPU probe checks the
    # unchanged cached inputs; the final GPU check requires the reviewed bundle.
    cache_cfg['paths'].pop('reviewed_reasoning_cache')
actual_evidence = CachedReasoning(cache_cfg,device='cpu')
cache_examples=[]
for index in (0,len(actual_data)//2,len(actual_data)-1):
    value=actual_data.get(index,device='cpu')
    positive=actual_evidence.input(value)
    negative=actual_evidence.input(value,drop=True)
    assert any(str(s).strip() for s in positive['relations'])
    assert not any(str(s).strip() for s in negative['relations'])
    assert value['times'].shape[1] == value['latent'].shape[2]
    cache_examples.append(dict(id=value['id'],sources=len(positive['word_strings']),
                               last_latent_time=float(value['times'][0,-1])))

report=dict(scope='CPU synthetic full training loop on actual tiny 30-layer Wan; three existing real-cache inputs',
    schema=production_cfg['version'],loss_terms=['FM','tail','executed_source_cycle'],
    first_two_source_cycles=[r['source_cycle'] for r in rows[:2]],
    first_sample_source_to_generation_value_gradient=rows[0]['audited_source_gradient_ratio'],
    updates=5,microbatches=20,phase_boundary_resume_max_error=maximum,
    joint_phase_resume_model_and_optimizer_exact=True,torch_python_rng_restored=True,
    frozen_phase_lora_optimizer_state_absent=True,
    production_schedule=dict(updates=production_cfg['train']['max_updates'],
        phase_updates=[production_cfg['train']['interface_updates'],
            production_cfg['train']['max_updates']-production_cfg['train']['interface_updates']],
        accumulation=production_cfg['train']['gradient_accumulation'],
        samples=len(arms),text_only=arms.count('text_only'),text_only_in_frozen_stage=0,tasks=['uniform']),
    reviewed_three_cache_ready=reviewed_ready,configuration=str(args.config.resolve()),
    examples=cache_examples,
    untested=['full-size GPU memory/runtime and CUDA numerics','real video quality and correct-reasoning benefit',
              '40/60/16 scoring and generated-video evaluation pipeline'])
path=args.output
path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
