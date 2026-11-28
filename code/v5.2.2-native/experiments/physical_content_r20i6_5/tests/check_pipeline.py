"""Check actual objective, cache, phase and checkpoint wiring without a GPU job."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import torch
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import bootstrap
sys.path.insert(0,str(Path(__file__).resolve().parent))
from check_candidate import small_wan
from physical_content.model import PhysicalModel
from physical_content.objectives import objective_terms,backward_micro,backward_objectives
from physical_content.process_supervision import ordered_pair_kl,local_kl
from physical_content.data import TrainingData,find_input
from physical_content.teacher import CachedReasoning
from physical_content.conditioning import condition_arm,condition_schedule,training_inputs
from runtime import source_contract
from sampling import sample as generate


def main():
    torch.set_num_threads(2);torch.manual_seed(6511)
    actual=json.loads((ROOT/'candidate.json').read_text())
    data=TrainingData(actual);cache=CachedReasoning(actual,device='cpu')
    if len(data)!=2400:raise ValueError('The selected sequence changed')
    # File completeness only; read representative existing caches, not all large tensors.
    for row in data.rows:
        for arm in ('text','null'):
            name=row['id']+'_'+arm
            find_input(actual,name)
            for field in ('words_cache','native_words_cache'):
                if not (Path(actual['paths'][field])/f'{name}.pt').is_file():raise FileNotFoundError(name)
    shapes=[]
    for index in (0,1199,2399):
        real_sample=data.get(index,device='cpu')
        for arm in ('joint','text_only'):
            evidence,text=training_inputs(cache,real_sample,arm)
            assert text is real_sample['text']
            assert evidence['native_condition'].shape[0]==evidence['words'].shape[0]
        assert real_sample['times'].shape[1]==real_sample['latent'].shape[2]
        shapes.append(dict(id=real_sample['id'],latent=list(real_sample['latent'].shape),
                           caption_tokens=real_sample['text'].shape[1]))
    del cache,real_sample,evidence,text
    assert condition_arm(actual['train'],0)=='text_only'
    assert condition_arm(actual['train'],.0499)=='text_only'
    assert condition_arm(actual['train'],.05)=='joint'
    arms=condition_schedule(actual['train'])
    assert len(arms)==2400 and arms.count('joint')==2280 and arms.count('text_only')==120
    assert all(arm=='joint' for arm in arms[:800])
    assert arms==condition_schedule(actual['train'])

    # A wrong generated initial state must not be invisible to the time term.
    truth=torch.randn(5,2,2,16);estimate=truth.clone();estimate[0]+=torch.randn_like(estimate[0])
    support=torch.ones(2,2)
    previous=local_kl(torch.cat((estimate[1:-1],estimate[2:]),-1),
                      torch.cat((truth[1:-1],truth[2:]),-1),support,radius=2)
    initial_pair=ordered_pair_kl(estimate,truth,support,gaps=(1,))
    torch.testing.assert_close(previous,torch.zeros_like(previous),atol=1e-7,rtol=0)
    assert initial_pair>0
    exact=ordered_pair_kl(truth,truth,support,gaps=(1,2,4))
    torch.testing.assert_close(exact,torch.zeros_like(exact),atol=1e-7,rtol=0)

    base=small_wan();cfg=copy.deepcopy(actual)
    cfg['model'].update(qwen_width=32,q_heads=4,local_query_chunk=13,local_checkpointing=True)
    cfg['loss'].update(spatial_cell=2,temporal_cell=2,relation_cells=[2,4],state_query_chunk=16)
    interface=dict(mean=torch.zeros(32),scale=torch.tensor(1.))
    model=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),interface=interface).train()
    named=dict(model.named_parameters());groups=model.optim_groups()
    members=[p for g in groups for p in g['params']]
    assert len({id(p) for p in members})==len(members)
    assert {id(p) for p in members}=={id(named[n]) for n in model.learned_names}
    for n,p in named.items():
        if n.endswith(('.reader.v.weight','.reader.o.weight','.execution.v.weight','.execution.o.weight')):
            assert n not in model.learned_names and not p.requires_grad
    sample=dict(latent=torch.randn(1,4,5,6,10),valid=torch.ones(6,10),
                times=torch.arange(5,dtype=torch.float32)[None]/4,text=torch.randn(1,7,64))
    evidence=dict(words=torch.randn(9,32),request_words=torch.randn(5,32),
                  native_condition=torch.randn(9,128),relations=['complete source'])
    empty=dict(evidence,relations=[])
    noise=torch.randn_like(sample['latent']);sigma=torch.tensor(.5)
    model.set_phase(200)
    assert not any(p.requires_grad for p in model.wan.parameters())
    total,terms=objective_terms(model,empty,sample,sample['text'],sigma,noise,1)
    assert not total.requires_grad and terms['weighted_process']==0
    assert terms['weighted_experimental_spatial_route']==0
    backward_micro(model,empty,sample,sample['text'],sigma,noise,1,4)
    optimizer=torch.optim.AdamW(groups,lr=1e-3)
    for group in optimizer.param_groups:group['lr']=1e-3
    records=[]
    with patch('physical_content.process_supervision.spatial_relation',side_effect=AssertionError('Disabled Gram objective ran')):
        for step in (200,201,202,203):
            phase=model.set_phase(step)
            optimizer.zero_grad(set_to_none=True)
            total,terms=objective_terms(model,evidence,sample,sample['text'],sigma,noise,step)
            torch.testing.assert_close(total,terms['generation']+terms['weighted_process'])
            assert terms['weighted_experimental_spatial_route']==0 and terms['spatial_relation']==0
            torch.testing.assert_close(terms['process'],.25*terms['spatial_state']+.25*terms['temporal_pair'])
            backward_objectives(model,total,terms,1)
            if step==200:
                assert all(p.grad is None for p in model.wan.parameters())
            else:
                assert any(p.grad is not None and p.grad.norm()>0 for n,p in named.items() if n.endswith('.lora_b'))
            torch.nn.utils.clip_grad_norm_(members,1.,error_if_nonfinite=True);optimizer.step()
            records.append(dict(update=step,phase=phase,generation=float(terms['generation'].detach()),
                                weighted_process=float(terms['weighted_process'].detach())))
    assert not any(p.requires_grad for n,p in named.items() if '.cross_attn.' in n and n.startswith('wan.'))
    for n in ('enhancement.word_update.weight','physical_blocks.2.reader.q.weight',
              'physical_blocks.2.execution.key_condition.weight','physical_blocks.4.execution.output.weight'):
        assert named[n].grad is not None and named[n].grad.norm()>0,n
    # The declared training function must give native adapters generation-only
    # gradients and give physical parameters the full generation+process gradient.
    physical_names=['physical_blocks.2.reader.q.weight','physical_blocks.2.execution.key_condition.weight']
    native_name='wan.blocks.14.ffn.2.lora_b'
    total,terms=objective_terms(model,evidence,sample,sample['text'],sigma,noise,203)
    expected_physical=torch.autograd.grad(total/4,[named[n] for n in physical_names],retain_graph=True)
    auxiliary_native=torch.autograd.grad(terms['weighted_process'],named[native_name],retain_graph=True)[0]
    expected_native=torch.autograd.grad(terms['generation']/4,named[native_name])[0]
    assert auxiliary_native.norm()>0
    optimizer.zero_grad(set_to_none=True)
    backward_micro(model,evidence,sample,sample['text'],sigma,noise,203,4)
    for name,expected in zip(physical_names,expected_physical):
        torch.testing.assert_close(named[name].grad,expected,atol=1e-7,rtol=2e-4)
    torch.testing.assert_close(named[native_name].grad,expected_native,atol=1e-7,rtol=2e-4)
    backward_micro(model,evidence,sample,sample['text'],sigma,noise,203,4)
    torch.testing.assert_close(named[native_name].grad,2*expected_native,atol=1e-7,rtol=2e-4)
    for name,expected in zip(physical_names,expected_physical):
        torch.testing.assert_close(named[name].grad,2*expected,atol=1e-7,rtol=2e-4)
    checkpoint=dict(config=cfg,model=model.trainable_state(),constants=model.constants(),
                    source_layers=list(model.injection_layers),lora_targets=model.video_lora_targets,
                    source_contract=source_contract(cfg))
    with tempfile.TemporaryDirectory(prefix='post_it64_check_') as temporary:
        path=Path(temporary)/'weights.pt';torch.save(checkpoint,path)
        clone=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),interface=interface)
        clone.restore_weights(torch.load(path,map_location='cpu',weights_only=True))
    with torch.no_grad():
        x=.5*(sample['latent']+noise)
        pred,_=model(x,sigma,model.prepare_content(evidence,sample['text'],video_times=sample['times']))
        restored,_=clone(x,sigma,clone.prepare_content(evidence,sample['text'],video_times=sample['times']))
        torch.testing.assert_close(restored,pred,atol=0,rtol=0)
    # Exercise the sampler's actual branch selection; no expensive video sampling.
    class BranchProbe:
        def __init__(self):self.calls=[]
        def prepare_content(self,e,t,**kwargs):return dict(physical_present=bool(e['relations']),text=t)
        def __call__(self,x,sigma,c,mode):
            self.calls.append((c['text'],c['physical_present'],mode))
            return torch.full_like(x,float(c['text'])+2*int(c['physical_present'] and mode!='off')),{}
    probe=BranchProbe();policy=dict(steps=2,shift=5.,cfg=5.)
    result=generate(probe,torch.zeros(1),evidence,empty,1.,0.,policy,video_times=sample['times'])
    torch.testing.assert_close(result,torch.tensor([-15.]))
    assert len(probe.calls)==4
    probe=BranchProbe()
    result=generate(probe,torch.zeros(1),evidence,empty,1.,0.,policy,video_times=sample['times'],mode='off')
    torch.testing.assert_close(result,torch.tensor([-5.]))
    assert len(probe.calls)==4
    report=dict(status='cpu_cache_pipeline_checks_passed',training_submitted=False,
        actual_unique_samples=len(data),representative_cache_shapes=shapes,
        optimizer_ownership=True,stage_200_201_boundary=True,
        no_experimental_route_loss_in_recipe=True,trainable_only_checkpoint_roundtrip=True,
        no_gram_execution_or_implicit_reweighting=True,
        process_updates_physical_parameters_only=True,gradient_accumulation_preserved=True,
        excluded_process_gradient_to_native_norm=float(auxiliary_native.norm()),
        caption_retained_on_physics_drop=True,it6_two_pass_cfg_inference=True,
        initial_state_pair_coverage={'previous_time_loss':float(previous),'corrected_time_loss':float(initial_pair),
                                     'exact_real_target_loss':float(exact)},
        real_objective_small_wan_updates=records,
        evidence_scope='wiring and gradients; not generated-video or reasoning-benefit evidence')
    (ROOT/'reports/pipeline_cpu_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
