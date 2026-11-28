"""Actual factory/session/checkpoint/CFG interfaces on small random foundations."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import warnings

import torch

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i9.tests.check_model import foundation, cpu_attention, wm
from experiments.physical_content_r20i9.physical_content.factory import build_runtime
from experiments.physical_content_r20i9.physical_content.conditions import (
    WholeSourceConditionTokenizer as SourceConditionTokenizer, swap_reasoning)
from experiments.physical_content_r20i9.runtime import TrainingSession
from experiments.physical_content_r20i9.sampling import sample
from experiments.physical_content_r20i9.train import save
from experiments.physical_content_r20i9.infer import checkpoint_config


class FixtureData:
    def __init__(self):
        self.latent,self.text=torch.randn(1,48,4,4,4),torch.randn(5,32)
    def __len__(self):return 1600
    def get(self,index,device):
        return dict(id=f'fixture{index:04d}',caption='A person bends a flexible rod.',
            latent=(self.latent+index*.0001).to(device),text=self.text.to(device),
            times=torch.tensor([[0.,.2,.4,.6]],device=device),valid=torch.ones(4,4,device=device))


class FixtureEvidence:
    def __init__(self):
        self.words='The flexible rod bends without breaking.'.split()
        self.native=torch.randn(len(self.words),24)
    def input(self,sample,drop=False):
        return dict(relations=[''] if drop else [' '.join(self.words)],
            word_strings=[] if drop else self.words,native_condition=self.native)


class FixtureKnowledge:
    def attach(self,evidence,sample):
        targets=torch.zeros(1,17,device=sample['latent'].device);targets[0,4]=1
        return (dict(evidence,phys_law='Elastic deformation can reverse after removing the force within the elastic range.'),
                targets,torch.ones_like(targets,dtype=torch.bool))


def main():
    warnings.filterwarnings('ignore',message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2);torch.manual_seed(112629)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct',local_files_only=True)
    condition=SourceConditionTokenizer(tokenizer,device='cpu')
    wm.flash_attention=cpu_attention
    official=wm.WanModel(model_type='ti2v',in_dim=48,out_dim=48,dim=24,ffn_dim=56,
        freq_dim=16,text_dim=32,num_heads=3,num_layers=30,text_len=8)
    with torch.no_grad():official.head.head.weight.normal_(0,.1)
    language=foundation(vocab_size=max(tokenizer.get_vocab().values())+1)
    qwen_state=copy.deepcopy(language.state_dict())
    cfg=json.loads((HERE/'configs/candidate400_1600.json').read_text())
    cfg['model'].update(wan_width=24,qwen_width=256)
    def fresh():
        qwen=foundation(vocab_size=max(tokenizer.get_vocab().values())+1)
        qwen.load_state_dict(qwen_state)
        model,built=build_runtime(cfg,device='cpu',wan=copy.deepcopy(official),
                                  text_model=qwen,tokenizer=tokenizer)
        assert built.normal.chat_template==condition.normal.chat_template
        return model
    data,evidence,null_text=FixtureData(),FixtureEvidence(),torch.randn(5,32)
    train,loss=cfg['train'],cfg['loss']
    knowledge=FixtureKnowledge()
    session=TrainingSession(fresh(),train,loss,data,evidence,condition,null_text,autocast=False,
        physical_knowledge=knowledge)
    first=session.step()
    assert first['cursor']==4 and len(first['examples'])==4
    buffer=io.BytesIO();torch.save(session.record(),buffer);buffer.seek(0)
    record=torch.load(buffer,weights_only=True)
    continued=session.step()
    restored=TrainingSession(fresh(),train,loss,data,evidence,condition,null_text,autocast=False,
        physical_knowledge=knowledge)
    restored.restore(record)
    steps={key:value['step'].clone() for key,value in record['optimizer']['state'].items()}
    replay=restored.step()
    assert continued==replay
    for key,value in steps.items():
        torch.testing.assert_close(record['optimizer']['state'][key]['step'],value,atol=0,rtol=0)
    for name,value in session.model.learned_checkpoint()['parameters'].items():
        torch.testing.assert_close(value,restored.model.learned_checkpoint()['parameters'][name],atol=0,rtol=0)
    assert session.arms.count('joint')==1520 and session.arms.count('joint_null')==80
    assert all(session.arms[start:start+800].count('joint_null')==40 for start in (0,800))
    assert set(continued['gradients'])==set(train['peak_lrs'])
    assert all(value>0 for value in continued['gradients'].values())
    for model in (session.model,restored.model):
        assert all(p.grad is None for p in model.extractor.foundation.parameters())
        assert not any(p.requires_grad for p in model.extractor.foundation.parameters())
    # Only metadata is relabelled here to test the real production disk
    # contract; the fixture performed TWO updates, not a400-update training.
    completed,cursor=session.completed,session.cursor
    with tempfile.TemporaryDirectory(prefix='it9_entry_fixture_') as temp:
        folder=Path(temp)
        session.completed,session.cursor=200,800;save(session,folder)
        phase=torch.load(folder/'step0200.pt',map_location='cpu',weights_only=True)
        try:checkpoint_config(phase)
        except ValueError:pass
        else:raise AssertionError('Inference accepted an incomplete phase')
        session.completed,session.cursor=400,1600;save(session,folder)
        final=torch.load(folder/'step0400.pt',map_location='cpu',weights_only=True)
        assert checkpoint_config(final)==cfg
        assert (folder/'latest.pt').samefile(folder/'step0400.pt')
        assert not (folder/'latest.pt').samefile(folder/'step0200.pt')
    session.completed,session.cursor=completed,cursor
    target=dict(evidence.input(None),caption='Target request stays.',duration=.6,
        words=torch.randn(6,256),request_words=torch.randn(2,256),sample='target',
        phys_law='Elastic deformation can reverse after removing the force within the elastic range.')
    donor=dict(relations=['Water freezes inside the cold container.'],
        word_strings='Water freezes inside the cold container.'.split(),
        native_condition=torch.randn(7,24),caption='Unrelated donor request.',duration=8.,sample='donor')
    swapped=swap_reasoning(target,donor)
    assert swapped['caption']==target['caption'] and swapped['duration']==target['duration']
    assert 'words' not in swapped and 'request_words' not in swapped
    tokens=condition(swapped,target_request=target['caption'],presentation_seconds=.6)
    assert tokens.contextual.request_context==target['caption'] and tokens.physical.full_reasoning==donor['relations'][0]
    other=condition(swapped,target_request='Changed target understanding.',presentation_seconds=.6)
    assert not torch.equal(tokens.contextual.input_ids,other.contextual.input_ids)
    assert torch.equal(tokens.physical.input_ids,other.physical.input_ids)
    class Counter:
        def __init__(self,delegate):self.calls,self.delegate=0,delegate
        def __call__(self,*args,**kwargs):self.calls+=1;return self.delegate(*args,**kwargs)
    class CFGFixture:
        training=False;modes=('normal',);calls=0
        def prepare_content(self,source,text,**kwargs):return bool(source['relations'][0])
        def __call__(self,state,sigma,content):
            self.calls+=1;return torch.ones_like(state)*(2. if content else 1.)
    counter,fixture=Counter(condition),CFGFixture()
    noise=torch.randn(1,48,4,4,4);saved_noise=noise.clone()
    times=data.get(0,'cpu')['times'];policy=dict(steps=50,shift=5.,cfg=5.)
    result=sample(fixture,noise,target,{'relations':['']},data.text,null_text,policy,
        video_times=times,target_request=target['caption'],tokenizer=counter)
    torch.testing.assert_close(result,noise-6.,atol=3e-6,rtol=0)
    torch.testing.assert_close(noise,saved_noise,atol=0,rtol=0)
    assert counter.calls==1 and fixture.calls==100
    model=restored.model.eval().requires_grad_(False)
    counter=Counter(condition)
    sample_result=sample(model,noise,target,{'relations':['']},data.text,null_text,
        dict(steps=2,shift=5.,cfg=5.),video_times=times,target_request=target['caption'],tokenizer=counter)
    assert counter.calls==1 and sample_result.shape==noise.shape and torch.isfinite(sample_result).all()
    from experiments.physical_content_r20i9.physical_content.native_reference import NativeWanReference
    reference=NativeWanReference(copy.deepcopy(official)).eval()
    with torch.no_grad():
        reference_content=reference.prepare_content(target,data.text,video_times=times,
            target_request=target['caption'])
        actual_reference=reference(noise,.5,reference_content)
        official_reference=official([noise[0]],torch.full((1,16),500.),[data.text],16)[0][None]
        torch.testing.assert_close(actual_reference,official_reference,atol=0,rtol=0)
    assert set(model.learned_checkpoint()['parameters'])==set(model.learned_names)
    try:TrainingSession(model,train,loss,data,evidence,condition,null_text,autocast=False,
        physical_knowledge=knowledge)
    except ValueError:pass
    else:raise AssertionError('Inference-frozen learned model silently resumed training')
    report=dict(status='passed_actual_IT9_runtime_interfaces',synthetic_random_foundations=True,
        actual_fixture_updates=2,not_a_claimed400_step_training=True,
        original1600_batch4_condition_counts=dict(joint=1520,joint_null=80),
        source_context_explicit_current_request_and_times=True,pure_R_swap_no_donor_request_features=True,
        Qwen_weights_not_trained=True,all_declared_learned_roles_receive_actual_loss_gradients=True,
        phys_law_condition_and_weak_concepts_used_by_real_TrainingSession=True,
        next_update_after_resume_exact=True,optimizer_owns_restored_CPU_state=True,
        real_checkpoint_entry_accepted_by_inference=True,phase_checkpoint_preserved=True,
        IT6_two_pass_CFG50_steps100_forwards=True,source_prepared_once_per_video=True,
        actual_two_step_small_model_sample_finite=True,quality_gain_proven=False)
    report['matched_native_reference_exactly_official_without_project_LoRA_or_physics']=True
    (HERE/'reports/runtime_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
