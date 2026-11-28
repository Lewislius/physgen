"""Actual joint optimizer/condition/resume and sampling checks on small models."""
import copy
import json
from pathlib import Path
import sys
import warnings

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
from check_model import wm, cpu_attention
from check_metaqueries import tiny_qwen
from factory import build_model, PrefixTokenizer, restore_model
from session import TrainingSession, condition_schedule
from sampling import sample


class Data:
    def __len__(self):
        return 1600

    def get(self, cursor, device='cpu'):
        generator = torch.Generator().manual_seed(cursor+42)
        return dict(id=str(cursor), latent=torch.randn(1, 48, 4, 4, 4, generator=generator).to(device),
            text=torch.randn(1, 5, 32, generator=generator).to(device), valid=torch.ones(4, 4, device=device),
            times=torch.tensor([[0., .2, .4, .6]], device=device), caption='fixture')


class Evidence:
    def input(self, sample, drop=False):
        if drop:
            return {'relations': ['']}
        generator = torch.Generator().manual_seed(1000+int(sample['id']))
        return dict(relations=['a b c d e f'], word_strings=list('abcdef'), caption='fixture', duration=.6,
            words=torch.randn(6, 32, generator=generator),
            native_condition=torch.randn(6, 24, generator=generator))


class Prefixes:
    def __call__(self, evidence):
        return None if not any(evidence['relations']) else torch.tensor([[1, 2, 3, 4, 5, 6]])


def main():
    torch.set_num_threads(2)
    torch.manual_seed(112533)
    warnings.filterwarnings('ignore', message='User provided device_type of .cuda., but CUDA is not available.*')
    wm.flash_attention = cpu_attention
    cfg = json.loads((HERE/'candidate.json').read_text())
    cfg['model'].update(qwen_width=32, q_heads=4, queries_per_site=4)
    native = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
        ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
    with torch.no_grad():
        native.head.head.weight.normal_(0, .1)
    frozen_text = tiny_qwen()
    kwargs = dict(wan=copy.deepcopy(native), text_model=copy.deepcopy(frozen_text),
                  normalization={'mean': torch.zeros(32), 'scale': torch.tensor(1.)})
    model = build_model(cfg, 'cpu', **kwargs)
    null_text = torch.randn(1, 5, 32)
    session = TrainingSession(model, cfg, Data(), Evidence(), Prefixes(), null_text, autocast=False)
    assert session.arms[:800].count('joint_null') == 40
    assert session.arms[800:].count('joint_null') == 40
    assert session.arms.count('joint') == 1520
    first = session.step()
    assert first['gradients']['native_video_lora'] > 0
    state = copy.deepcopy(session.record())
    second = session.step()
    restored_model = build_model(cfg, 'cpu', wan=copy.deepcopy(native),
        text_model=copy.deepcopy(frozen_text), normalization={'mean': torch.zeros(32), 'scale': torch.tensor(1.)})
    resumed = TrainingSession(restored_model, cfg, Data(), Evidence(), Prefixes(), null_text, autocast=False)
    resumed.restore(state)
    resumed_second = resumed.step()
    assert resumed_second == second
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, dict(restored_model.named_parameters())[name], atol=0, rtol=0)
    # No stage boundary may unexpectedly freeze a physical or native adapter.
    session.completed, session.cursor = 199, 796
    phase200, phase201 = session.step(), session.step()
    assert phase200['phase'] == 'joint_adaptation' and phase201['phase'] == 'joint_convergence'
    assert all(row['gradients']['native_video_lora'] > 0 for row in (phase200, phase201))
    assert all(dict(model.named_parameters())[n].requires_grad for n in model.learned_names)
    assert not any(n.startswith('metaquery.backbone.') for n in session.record()['model'])
    initial = Data().get(0)
    evidence = Evidence().input(initial)
    model.eval()
    noise = torch.randn_like(initial['latent'])
    calls = []
    handle = model.metaquery.register_forward_hook(lambda *_: calls.append(1))
    generated = sample(model, noise, evidence, {'relations':['']}, initial['text'], null_text,
        {'steps':2, 'shift':5., 'cfg':5.}, video_times=initial['times'], prefixes=Prefixes())
    handle.remove()
    assert len(calls) == 1 and bool(torch.isfinite(generated).all())
    with torch.no_grad():
        positive = model.prepare_content(evidence, initial['text'], video_times=initial['times'],
                                         prefix_ids=Prefixes()(evidence))
        negative = model.prepare_content({'relations':['']}, null_text, video_times=initial['times'])
        reference = noise.clone()
        grid = torch.linspace(1,0,3)
        grid = 5*grid/(1+4*grid)
        for i in range(2):
            conditional = model(reference, grid[i], positive)
            unconditional = model(reference, grid[i], negative)
            reference = reference+(grid[i+1]-grid[i])*(unconditional+5*(conditional-unconditional))
        torch.testing.assert_close(generated, reference, atol=0, rtol=0)
    # Tokenization consumes all actual words and retains the declared context.
    consumed = []
    class Tokenizer:
        def __call__(self, text, **kw):
            assert kw['truncation'] is False and kw['add_special_tokens'] is False
            consumed.append(text)
            return {'input_ids': torch.tensor([[1,2,3]])}
    tokenized = PrefixTokenizer('', 'cpu', tokenizer=Tokenizer())(evidence)
    assert tokenized.shape == (1,3) and evidence['relations'][0] in consumed[0]
    bad = dict(evidence, word_strings=['wrong'])
    try:
        PrefixTokenizer('', 'cpu', tokenizer=Tokenizer())(bad)
        raise AssertionError('Mixed physical source should fail')
    except ValueError:
        pass
    report = dict(status='session_and_sampler_checks_passed',
        scope='Actual small 30-layer Wan/two-layer Qwen; four disposable batch4 optimizer updates with explicit jump to boundary',
        source_count=1600, effective_batch=4, per_phase_joint_null=40,
        first_step_native_lora_active=True, next_update_resume_bitwise_equal=True,
        phases200_and201_joint=True, frozen_foundations_excluded_from_saved_learned_weights=True,
        actual_two_pass_CFG_matches_formula=True, metaquery_prepared_once_per_video=True,
        complete_prefix_and_source_rows_match=True, formal_training_submitted=False)
    (HERE/'session_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
