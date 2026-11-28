"""Exercise actual session/resume/CFG code with a small 30-layer Wan.

Synthetic data and jumped counters exercise the phase boundary, not a claim
of 200/201 completed training updates. All probe weights are discarded.
"""
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
from check_model import wan_model, cpu_attention
from model import NativeInterfaceVideo
from session import TrainingSession, restore_model
from sampling import sample, swap_reasoning
from experiments.physical_content_r20i7.sampling import sample as existing_sample
from train import validate, save, validate_resume_path, reconcile_log


def check_run_files():
    with tempfile.TemporaryDirectory(prefix='it7_checkpoint_io_') as directory:
        run = Path(directory)
        session = SimpleNamespace(completed=200, cfg={'train': {'max_updates': 400}},
                                  record=lambda: {'marker': 200})
        save(session, run)
        validate_resume_path(run, run/'latest.pt')
        torch.save({'marker': 100}, run/'older.pt')
        try:
            validate_resume_path(run, run/'older.pt')
        except ValueError:
            pass
        else:
            raise AssertionError('An older resume could replace progress in the same run')
        original = ''.join(json.dumps({'update': u})+'\n' for u in (198,199,200,201,202))+'{"update":203'
        (run/'train.jsonl').write_text(original)
        archive = reconcile_log(run, 200)
        assert archive.read_text()==original
        assert [json.loads(row)['update'] for row in (run/'train.jsonl').read_text().splitlines()]==[198,199,200]
        assert reconcile_log(run, 200) is None
        session.completed, session.record = 400, lambda: {'marker': 400}
        save(session, run)
        assert os.path.samefile(run/'latest.pt', run/'step0400.pt')
        session.record = lambda: {'marker': 'would replace latest only'}
        try:
            save(session, run)
        except FileExistsError:
            pass
        else:
            raise AssertionError('Final checkpoint and latest could diverge')
        assert torch.load(run/'latest.pt', weights_only=True)['marker']==400
        assert torch.load(run/'step0400.pt', weights_only=True)['marker']==400
        validate_resume_path(run, run/'step0400.pt')


class SyntheticData:
    def __len__(self):
        return 1600

    def get(self, index, device='cpu'):
        rng = torch.Generator().manual_seed(index+9121)
        return dict(id=f'synthetic{index}', caption='Synthetic fixture only',
            latent=torch.randn(1, 48, 3, 4, 4, generator=rng).to(device),
            text=torch.randn(1, 5, 32, generator=rng).to(device),
            times=torch.tensor([[0., .3, .6]], device=device), valid=torch.ones(4, 4, device=device))


class SyntheticEvidence:
    def input(self, sample, drop=False):
        if drop:
            return {'relations': ['']}
        index = int(sample['id'].removeprefix('synthetic'))
        rng = torch.Generator().manual_seed(index+8121)
        return dict(relations=['The material responds to interaction.'],
            words=torch.randn(6, 32, generator=rng), native_condition=torch.randn(6, 24, generator=rng),
            word_positions=torch.arange(6), word_groups=torch.zeros(6, dtype=torch.long),
            word_strings=['a','b','c','d','e','f'], sample=sample['id'])


def run():
    check_run_files()
    torch.set_num_threads(2)
    torch.manual_seed(72529)
    wan_model.flash_attention = cpu_attention
    cfg = json.loads((HERE/'candidate.json').read_text())
    validate(cfg)
    base = wan_model.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=24,
        ffn_dim=56, freq_dim=16, text_dim=32, num_heads=3, num_layers=30, text_len=8)
    with torch.no_grad():
        base.head.head.weight.normal_(0, .1)
    null_text = torch.randn(1, 1, 32)

    def fresh():
        model = NativeInterfaceVideo(copy.deepcopy(base), {'mean': torch.zeros(32), 'scale': torch.tensor(1.)},
            source_width=32, source_heads=4, checkpointing=True,
            interface_updates=cfg['train']['interface_updates']).train()
        return TrainingSession(model, cfg, SyntheticData(), SyntheticEvidence(), null_text, autocast=False)

    session = fresh()
    boundary = cfg['train']['interface_updates']
    session.completed, session.cursor = boundary-1, (boundary-1)*4
    first = session.step()
    assert first['phase']=='physical_generation' and first['gradients']['wan_video_lora']==0
    blob = io.BytesIO()
    torch.save(session.record(), blob)
    blob.seek(0)
    stored = torch.load(blob, weights_only=False)
    second = session.step()
    assert second['phase']=='joint' and second['gradients']['wan_video_lora']>0
    restored = fresh()
    restored.restore(stored)
    after_resume = restored.step()
    assert second==after_resume
    named = dict(session.model.named_parameters())
    other = dict(restored.model.named_parameters())
    for name in session.model.learned_names:
        torch.testing.assert_close(named[name], other[name], rtol=0, atol=0)

    # Execute the microbatch containing the first declared unconditional
    # example, with a fixture counter jump if it is not update 201.
    unconditional_index = session.arms.index('joint_null')
    null_session = fresh()
    null_update = unconditional_index//4+1
    null_session.completed, null_session.cursor = null_update-1, (null_update-1)*4
    observations = []
    prepare = null_session.model.prepare_content
    def observed(evidence, text, *, video_times):
        content = prepare(evidence, text, video_times=video_times)
        observations.append(dict(physical=content['memory'] is not None,
                                 empty_text=torch.equal(text, null_text)))
        return content
    null_session.model.prepare_content = observed
    null_row = null_session.step()
    assert any(e['condition']=='joint_null' for e in null_row['examples'])
    assert null_row['active_physical_examples']==sum(e['condition']=='joint' for e in null_row['examples'])
    if null_row['active_physical_examples']:
        assert abs(null_row['process_active_mean']*null_row['active_physical_examples']/4-null_row['process'])<1e-7
    for example, observed_condition in zip(null_row['examples'], observations):
        is_null = example['condition']=='joint_null'
        assert observed_condition=={'physical': not is_null, 'empty_text': is_null}

    model = restored.model.eval()
    source = SyntheticData().get(0)
    own, empty = SyntheticEvidence().input(source), SyntheticEvidence().input(source, drop=True)
    policy = {'steps': 3, 'shift': 5., 'cfg': 5.}
    noise = torch.randn_like(source['latent'])
    kwargs = dict(video_times=source['times'])
    for mode in ('normal', 'off'):
        actual = sample(model, noise, own, empty, source['text'], null_text, policy, mode=mode, **kwargs)
        previous = existing_sample(model, noise, own, empty, source['text'], null_text, policy, mode=mode, **kwargs)
        torch.testing.assert_close(actual, previous, rtol=0, atol=0)
    mean_output = sample(model, noise, own, empty, source['text'], null_text, policy,
                         mode='source_mean_values', **kwargs)
    assert bool(torch.isfinite(mean_output).all())
    donor = SyntheticEvidence().input(SyntheticData().get(1))
    swapped = swap_reasoning(own, donor)
    assert torch.equal(swapped['words'], donor['words']) and torch.equal(own['words'], SyntheticEvidence().input(source)['words'])
    # A fresh inference instance restores the exact trained tensors and output.
    record = restored.record()
    inference = fresh().model.eval()
    restore_model(inference, record)
    a = sample(model, noise, own, empty, source['text'], null_text, policy, **kwargs)
    b = sample(inference, noise, own, empty, source['text'], null_text, policy, **kwargs)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    report = dict(status='session_and_sampling_cpu_checks_passed',
        scope='Actual small 30-layer Wan and session code; synthetic examples and counter jumps; no full-size training',
        actual_discarded_session_updates=4, original_dataset_config_checked=True,
        physical_and_joint_phase_executed=True, resumed_next_update_bitwise_equal=True,
        unconditional_text_and_physics_both_empty=True, existing_two_pass_cfg_exact=True,
        process_active_mean_excludes_null_zeros=True,
        independent_inference_restoration_exact=True, source_mean_control_finite=True,
        latest_and_final_checkpoint_cannot_silently_diverge=True,
        resume_logs_match_restored_progress_with_original_retained=True,
        submission_hold=cfg['submission_hold'], training_submitted=False,
        quality_or_benchmark_gain_proven=False)
    (HERE/'training_flow_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
