"""Source-only actual-token training resume and unchanged CFG interface checks."""
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import warnings

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
wan_package = types.ModuleType('wan')
wan_package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan_package
import wan.modules.model as wm
from experiments.physical_content_r20i8.tests.check_source_encoder import foundation
from experiments.physical_content_r20i8.physical_content.model import SourcePhysicalWan
from experiments.physical_content_r20i8.physical_content.factory import build_runtime
from experiments.physical_content_r20i8.physical_content.conditions import (
    SourceConditionTokenizer, swap_reasoning)
from experiments.physical_content_r20i8.sampling import sample
from experiments.physical_content_r20i8.runtime import TrainingSession
from experiments.physical_content_r20i8.train import save as save_training
from experiments.physical_content_r20i8.infer import checkpoint_config


def cpu_attention(q,k,v,k_lens=None,**kwargs):
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        raise ValueError('No fixture sequence padding')
    return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),
                                          v.transpose(1,2)).transpose(1,2)


class FixtureData:
    """Synthetic tensors only; no real samples are trained or modified."""
    def __init__(self):
        self.latent,self.text = torch.randn(1,48,4,4,4),torch.randn(5,32)
    def __len__(self): return 1600
    def get(self,index,device):
        return dict(id=f'fixture{index:04d}',latent=(self.latent+.0001*index).to(device),
            text=self.text.to(device),times=torch.tensor([[0.,.2,.4,.6]],device=device),
            valid=torch.ones(4,4,device=device))


class FixtureEvidence:
    def __init__(self):
        self.words = 'The ball falls and then bounces.'.split()
        self.native = torch.randn(len(self.words),24)
    def input(self,sample,drop=False):
        return dict(relations=[''] if drop else [' '.join(self.words)],
            word_strings=[] if drop else self.words,
            native_condition=self.native)


def main():
    warnings.filterwarnings('ignore',message='User provided device_type of .cuda., but CUDA is not available.*')
    torch.set_num_threads(2);torch.manual_seed(11251936)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct',local_files_only=True)
    condition = SourceConditionTokenizer(tokenizer,device='cpu')
    wm.flash_attention = cpu_attention
    official = wm.WanModel(model_type='ti2v',in_dim=48,out_dim=48,dim=24,
        ffn_dim=56,freq_dim=16,text_dim=32,num_heads=3,num_layers=30,text_len=8)
    with torch.no_grad(): official.head.head.weight.normal_(0,.1)
    qwen = foundation(vocab_size=max(tokenizer.get_vocab().values())+1)
    frozen_qwen = copy.deepcopy(qwen.state_dict())
    def fresh():
        language = foundation(vocab_size=max(tokenizer.get_vocab().values())+1)
        language.load_state_dict(frozen_qwen)
        model, built_tokenizer = build_runtime(factory_cfg, device='cpu',
            wan=copy.deepcopy(official), text_model=language, tokenizer=tokenizer)
        source = evidence.input(None)
        expected_tokens, actual_tokens = condition(source), built_tokenizer(source)
        assert torch.equal(expected_tokens.input_ids, actual_tokens.input_ids)
        assert torch.equal(expected_tokens.word_indices, actual_tokens.word_indices)
        return model
    data,evidence,null_text = FixtureData(),FixtureEvidence(),torch.randn(5,32)
    train = dict(seed=42,max_updates=400,unique_samples=1600,gradient_accumulation=4,
        phase_boundary=200,condition_probabilities={'joint':.95,'joint_null':.05},
        task_probabilities={'uniform':1.},interface_updates=0,warmup_updates=20,
        minimum_lr_ratio=.2,matrix_weight_decay=.01,optimizer_gradient_clip=1.,
        gradient_checkpointing=True,
        sigma_min=.001,sigma_max=.999,peak_lrs={name:2e-5 for name in (
            'native_video_lora','native_caption_lora','source_adaptation','physical_ffn','source_read')})
    loss = dict(generation=dict(tail_weight=.2,tail_fraction=.25,fine_tail=True),
                process=dict(weight=.1,warmup_updates=32))
    factory_cfg = dict(version=SourcePhysicalWan.schema,task='t2v',train=train,loss=loss,
        base=dict(video_lora_rank=32,video_lora_alpha=32,caption_lora_rank=16,
            caption_lora_alpha=16,caption_lora_targets=['q','k'],freeze_text_vo=True),
        model=dict(injection_layers=[0,7,14,21,28],qwen_width=qwen.config.hidden_size,
            wan_width=official.dim,source_tail_layers=2,source_lora_rank=4),
        paths=dict(wan_checkpoint='/home/liuzhirui/model/Wan2.2/Wan2.2-TI2V-5B',
            qwen_checkpoint='/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct'))
    session = TrainingSession(fresh(),train,loss,data,evidence,condition,null_text,autocast=False)
    changed_loss = copy.deepcopy(loss)
    changed_loss['generation']['tail_weight'] = .4
    changed_training = copy.deepcopy(train)
    changed_training['peak_lrs']['source_adaptation'] = 0.
    for requested_train, requested_loss in ((train, changed_loss), (changed_training, loss)):
        try:
            TrainingSession(session.model, requested_train, requested_loss,
                            data, evidence, condition, null_text, autocast=False)
        except ValueError:
            pass
        else:
            raise AssertionError('A declared loss/training change was silently ignored')
    first = session.step()
    assert len(first['examples']) == 4 and first['cursor'] == 4
    buffer = io.BytesIO();torch.save(session.record(),buffer);buffer.seek(0)
    saved = torch.load(buffer,weights_only=True)
    wrong_foundation = fresh()
    wrong_foundation.cfg['paths']['qwen_checkpoint'] = '/unmatched/foundation'
    first_name = wrong_foundation.learned_names[0]
    first_parameter = dict(wrong_foundation.named_parameters())[first_name]
    before_rejection = first_parameter.detach().clone()
    try:
        wrong_foundation.load_learned_checkpoint(saved['model'])
    except ValueError:
        pass
    else:
        raise AssertionError('A checkpoint silently changed its foundation/configuration')
    torch.testing.assert_close(first_parameter, before_rejection, atol=0, rtol=0)
    del wrong_foundation, first_parameter, before_rejection
    continued = session.step()
    restored = TrainingSession(fresh(),train,loss,data,evidence,condition,null_text,autocast=False)
    restored.restore(saved)
    saved_steps = {key: state['step'].clone() for key,state in saved['optimizer']['state'].items()}
    loaded_steps = [state['step'] for state in restored.optimizer.state.values()]
    assert all(step.data_ptr() != saved['optimizer']['state'][key]['step'].data_ptr()
               for step,key in zip(loaded_steps,saved_steps))
    replay = restored.step()
    for key,value in saved_steps.items():
        torch.testing.assert_close(saved['optimizer']['state'][key]['step'],value,atol=0,rtol=0)
    assert continued == replay
    expected,actual = session.model.learned_checkpoint(),restored.model.learned_checkpoint()
    assert expected['model_recipe'] == actual['model_recipe']
    for name,value in expected['parameters'].items():
        torch.testing.assert_close(value,actual['parameters'][name],atol=0,rtol=0)
    assert session.arms.count('joint') == 1520 and session.arms.count('joint_null') == 80
    assert all(session.arms[start:start+800].count('joint_null') == 40 for start in (0,800))

    # Real entry disk serialization, using synthetic phase labels only. These
    # are still two actual fixture updates, not a claimed400-step training run.
    completed,cursor = session.completed,session.cursor
    with tempfile.TemporaryDirectory(prefix='source_entry_fixture_') as temporary:
        folder = Path(temporary)
        session.completed,session.cursor = 200,800
        save_training(session,folder)
        phase = torch.load(folder/'step0200.pt',map_location='cpu',weights_only=True,mmap=True)
        try:
            checkpoint_config(phase)
        except ValueError:
            pass
        else:
            raise AssertionError('Inference accepted a non-final stage checkpoint')
        session.completed,session.cursor = 400,1600
        save_training(session,folder)
        final = torch.load(folder/'step0400.pt',map_location='cpu',weights_only=True,mmap=True)
        assert checkpoint_config(final) == factory_cfg
        assert (folder/'latest.pt').samefile(folder/'step0400.pt')
        assert not (folder/'latest.pt').samefile(folder/'step0200.pt')
        assert phase['update'] == 200 and final['update'] == 400
        assert 'config' not in final  # New entry loads the actual nested recipe.
        del phase,final
    session.completed,session.cursor = completed,cursor

    target=dict(evidence.input(None),caption='A target caption.',duration=3.333,
                words=torch.randn(6,32),request_words=torch.randn(3,32),sample='target')
    donor=dict(relations=['The ice melts into water.'],word_strings='The ice melts into water.'.split(),
               native_condition=torch.randn(5,24),caption='A donor caption.',duration=7.,sample='donor')
    swapped = swap_reasoning(target,donor)
    assert swapped['caption'] == target['caption'] and swapped['duration'] == target['duration']
    assert swapped['relations'] == donor['relations']
    assert 'words' not in swapped and 'request_words' not in swapped
    actual_tokens = condition(swapped)
    assert actual_tokens.reasoning_text == donor['relations'][0]
    changed_context = condition(dict(swapped,caption='Different unchanged-source context.',duration=30.))
    assert torch.equal(actual_tokens.input_ids,changed_context.input_ids)

    class TokenCounter:
        def __init__(self,delegate): self.calls,self.delegate = 0,delegate
        def __call__(self,source,**kwargs):
            self.calls += 1
            return self.delegate(source,**kwargs)
    class CFGFixture:
        training=False
        modes=('normal',)
        calls=0
        def prepare_content(self,source,text,**kwargs):
            return bool(source['relations'][0])
        def __call__(self,state,sigma,content):
            self.calls += 1
            return torch.ones_like(state)*(2. if content else 1.)
    counter,fixture = TokenCounter(condition),CFGFixture()
    noise = torch.randn(1,48,4,4,4);original_noise = noise.clone()
    result = sample(fixture,noise,target,{'relations':['']},data.text,null_text,
        dict(steps=50,shift=5.,cfg=5.),video_times=data.get(0,'cpu')['times'],tokenizer=counter)
    torch.testing.assert_close(result,noise-6.,atol=3e-6,rtol=0)
    torch.testing.assert_close(noise,original_noise,atol=0,rtol=0)
    assert counter.calls == 1 and fixture.calls == 100

    # An actual complete small Wan/Qwen sample uses the same source-only
    # preparation and two-pass formula; it is not a formal50-step video eval.
    model = restored.model.eval().requires_grad_(False)
    counter = TokenCounter(condition)
    latent = sample(model,noise,target,{'relations':['']},data.text,null_text,
        dict(steps=2,shift=5.,cfg=5.),video_times=data.get(0,'cpu')['times'],tokenizer=counter)
    assert counter.calls == 1 and latent.shape == noise.shape and torch.isfinite(latent).all()
    # Compare the real control with a disposable zero-B model, over BOTH CFG
    # arms. Matching only the positive prediction could hide an ablation bug.
    caption_base = copy.deepcopy(model)
    with torch.no_grad():
        parameters = dict(caption_base.named_parameters())
        for name in caption_base.caption_lora_b_names:
            parameters[name].zero_()
    counter = TokenCounter(condition)
    controlled = sample(model,noise,target,{'relations':['']},data.text,null_text,
        dict(steps=2,shift=5.,cfg=5.),video_times=data.get(0,'cpu')['times'],
        tokenizer=counter,mode='caption_adapters_off')
    reference = sample(caption_base,noise,target,{'relations':['']},data.text,null_text,
        dict(steps=2,shift=5.,cfg=5.),video_times=data.get(0,'cpu')['times'],tokenizer=condition)
    torch.testing.assert_close(controlled,reference,atol=0,rtol=0)
    assert counter.calls == 1
    replay_normal = sample(model,noise,target,{'relations':['']},data.text,null_text,
        dict(steps=2,shift=5.,cfg=5.),video_times=data.get(0,'cpu')['times'],tokenizer=condition)
    torch.testing.assert_close(replay_normal,latent,atol=0,rtol=0)
    # Freezing for inference must not erase the declared learned ownership.
    assert set(model.learned_checkpoint()['parameters']) == set(model.learned_names)
    try:
        TrainingSession(model,train,loss,data,evidence,condition,null_text,autocast=False)
    except ValueError:
        pass
    else:
        raise AssertionError('An inference-frozen model was silently accepted for training')
    report = dict(status='passed_source_runtime_interfaces_only',formal_training_submitted=False,
        actual_full_size_gpu_check=False,video_quality_or_PC_SA_gain_proven=False,
        actual_model_and_tokenizer_constructed_through_source_factory=True,
        checkpoint_rejects_different_foundation_configuration_before_mutation=True,
        declared_loss_or_learning_recipe_cannot_be_silently_ignored=True,
        actual_tokenizer_and_small_Wan_Qwen=True,synthetic_data_only=True,
        four_microbatches_per_update=True,condition_counts={'joint':1520,'joint_null':80},
        original400_training_resume_next_update_equal=True,
        optimizer_and_learned_weights_resume_equal=True,
        restored_optimizer_owns_CPU_state_and_does_not_mutate_checkpoint=True,
        actual_training_entry_disk_format_accepted_by_inference=True,
        phase_checkpoints_preserved_and_incomplete_stage_rejected=True,
        phase_metadata_fixture_not_actual400_updates=True,
        pure_R_swap_keeps_target_caption_and_time=True,cached_request_features_not_read=True,
        actual50_step_CFG_math_and100_forward_calls=True,
        source_prepared_once_per_video=True,actual_small_model_two_step_sample_finite=True,
        caption_off_matches_zero_B_reference_on_both_CFG_arms=True,
        caption_control_does_not_leak_into_later_normal_sample=True,
        frozen_model_cannot_silently_resume_training=True)
    (HERE/'reports/runtime_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__ == '__main__': main()
