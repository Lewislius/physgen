"""Exercise the actual entirely-law-free factory and training/checkpoint path."""
import copy
import json
from pathlib import Path
import sys
import warnings
import torch

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i9.tests.check_runtime import (
    FixtureData,FixtureEvidence,foundation,cpu_attention,wm)
from experiments.physical_content_r20i9.physical_content.factory import build_runtime
from experiments.physical_content_r20i9.physical_content.training_utils import condition_schedule,knowledge_schedule
from experiments.physical_content_r20i9.runtime import TrainingSession
from experiments.physical_content_r20i9.evaluation_inputs import protocol,make_plan
from experiments.physical_content_r20i9.evaluate_run import stages


def main():
    warnings.filterwarnings('ignore',message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2);torch.manual_seed(112660);wm.flash_attention=cpu_attention
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained('/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct',local_files_only=True)
    official=wm.WanModel(model_type='ti2v',in_dim=48,out_dim=48,dim=24,ffn_dim=56,
        freq_dim=16,text_dim=32,num_heads=3,num_layers=30,text_len=8)
    with torch.no_grad():official.head.head.weight.normal_(0,.1)
    language=foundation(vocab_size=max(tokenizer.get_vocab().values())+1)
    A=json.loads((HERE/'configs/candidate400_1600.json').read_text())
    B=json.loads((HERE/'configs/candidate400_1600_no_phys_law.json').read_text())
    for cfg in [A,B]:cfg['model'].update(wan_width=24,qwen_width=256)
    def build(cfg):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(112661)
            return build_runtime(cfg,'cpu',wan=copy.deepcopy(official),text_model=copy.deepcopy(language),tokenizer=tokenizer)
    a,ta=build(A);b,tb=build(B)
    an,bn=dict(a.named_parameters()),dict(b.named_parameters())
    for name in set(an)&set(bn):torch.testing.assert_close(an[name],bn[name],atol=0,rtol=0)
    assert not any('concept_head' in name for name in bn)
    assert all(not p.requires_grad for p in b.extractor.foundation.parameters())
    assert not b.physical_knowledge_enabled
    # Reusing A's physics-off control must skip the whole extractor, not
    # merely produce a coincidentally zero initialized correction.
    from experiments.physical_content_r20i9.sampling import sample
    a.eval();evidence=FixtureEvidence().input(None)
    with_law=dict(evidence,phys_law='Elastic response depends on the applied load and material.')
    calls=[];hook=a.extractor.register_forward_hook(lambda *args:calls.append(True))
    noise=torch.randn(1,48,4,4,4);times=torch.tensor([[0.,.2,.4,.6]])
    text,null=torch.randn(5,32),torch.randn(5,32)
    rng=torch.get_rng_state().clone()
    first_off=sample(a,noise,with_law,{'relations':['']},text,null,
        dict(steps=2,shift=5.,cfg=5.),video_times=times,target_request='The rod bends.',tokenizer=ta,mode='off')
    second_off=sample(a,noise,evidence,{'relations':['']},text,null,
        dict(steps=2,shift=5.,cfg=5.),video_times=times,target_request='The rod bends.',tokenizer=ta,mode='off')
    torch.testing.assert_close(first_off,second_off,atol=0,rtol=0)
    assert not calls and torch.equal(rng,torch.get_rng_state());hook.remove()
    assert set(A['loss'])=={'generation','process','physical_concepts'}
    assert set(B['loss'])=={'generation','process'}
    assert sum(knowledge_schedule(A['train'],condition_schedule(A['train'])))==1520
    assert sum(knowledge_schedule(B['train'],condition_schedule(B['train'])))==0
    del a,an
    session=TrainingSession(b,B['train'],B['loss'],FixtureData(),FixtureEvidence(),tb,
        torch.randn(5,32),autocast=False)
    assert session.physical_knowledge is None and not any(session.law_arms)
    first=session.step();second=session.step()
    assert 'physical_concepts' not in second and all(v>0 for v in second['gradients'].values())
    assert all(not row['phys_law_present'] for row in first['examples']+second['examples'])
    record=session.record();restored,rt=build(B)
    repeat=TrainingSession(restored,B['train'],B['loss'],FixtureData(),FixtureEvidence(),rt,
        session.null_text,autocast=False)
    repeat.restore(record)
    assert set(repeat.model.learned_checkpoint()['parameters'])==set(b.learned_names)
    ref,cases=protocol('videophy40')
    nativeA=make_plan(A,ref,cases,Path('/tmp/a.pt'),'videophy40','native_reference',use_phys_law=False)
    nativeB=make_plan(B,ref,cases,Path('/tmp/b.pt'),'videophy40','native_reference',use_phys_law=False)
    assert nativeA==nativeB
    assert (make_plan(A,ref,cases,Path('/tmp/a.pt'),'videophy40','off',use_phys_law=True)==
            make_plan(A,ref,cases,Path('/tmp/a.pt'),'videophy40','off',use_phys_law=False))
    assert len(stages(A))==16 and len(stages(B))==8
    assert sum(s['phys_law'] for s in stages(A))==8 and not any(s['phys_law'] for s in stages(B))
    assert sum(bool(c['expansion_correction']) for c in cases)==4
    report=dict(status='passed_no_phys_law_actual_factory_session_and_checkpoint',
        actual_updates=2,common_initial_parameters_exact=True,
        no_law_text_annotations_concept_heads_loss_or_optimizer_parameters=True,
        all_generation_paths_receive_gradients=True,same_expanded_native_reference_plan=True,
        A_complete_conditions_all_with_law=1520,B_law_conditions=0,
        A_law_on_and_off_evaluation=True,B_evaluation_law_free=True,quality_gain_proven=False)
    report['A_off_exact_same_with_or_without_law_no_extractor_or_RNG_effect']=True
    (HERE/'reports/no_phys_law_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
