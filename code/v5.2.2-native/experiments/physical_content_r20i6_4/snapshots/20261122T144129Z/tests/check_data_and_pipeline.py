"""Read existing caches and simulate orchestration; never run a GPU subprocess."""
import copy
import contextlib
import io
import json
import math
from collections import Counter
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap
from physical_content.conditioning import condition_arm, training_inputs
from physical_content.data import TrainingData, find_input
from physical_content.teacher import Teacher
from evaluation_inputs import protocol, protocol_fps, load_case
from runtime import source_contract
import evaluate
import run_candidate


def audit_pipeline(cfg, temp):
    cfg = copy.deepcopy(cfg)
    cfg['submission_hold'] = False  # Test fixture only; production config is never edited.
    cfg['status'] = 'ready_for_training'
    cfg['paths']['run_dir'] = str(temp/'run')
    config = temp/'test_config.json'
    config.write_text(json.dumps(cfg))
    preflight = temp/'test_preflight.json'
    preflight.write_text(json.dumps(dict(status='passed', weights_saved=False,
                                        source_contract=source_contract(cfg))))
    calls, reused = [], []
    run = Path(cfg['paths']['run_dir'])

    def fake_subprocess(command, **kw):
        script = next(Path(arg).name for arg in command if str(arg).endswith('.py'))
        calls.append((script, list(command)))
        assert kw['check'] is True
        if script == 'train.py':
            (run/f"step{cfg['train']['max_updates']:04d}.pt").write_bytes(b'TEST FIXTURE; NOT A CHECKPOINT')
        elif script == 'infer.py':
            suite = command[command.index('--suite')+1]
            selected = command[command.index('--cases')+1:] if '--cases' in command else None
            _, cases = protocol(suite, selected)
            out = Path(command[command.index('--output')+1])/'cases'
            if suite == 'videophy60':
                links = [p for p in out.iterdir() if p.is_symlink()]
                assert len(links) == 40
                for p in links:
                    assert p.resolve() == (run/'evaluation/videophy40/cases'/p.name).resolve()
                reused.append(len(links))
            for c in cases:
                (out/c['id']).mkdir(parents=True, exist_ok=True)
        elif script == 'evaluate.py':
            assert command[:4] == ['/home/liuzhirui/miniconda3/envs/physvid/bin/python', '-I', '-B', '-u']
            assert kw['env']['CONDA_PREFIX'] == '/home/liuzhirui/miniconda3/envs/physvid'
            assert 'PYTHONPATH' not in kw['env']
        else:
            raise AssertionError(f'Unexpected subprocess: {command}')

    def execute(*extra):
        with patch.object(sys, 'argv', ['run_candidate.py', '--config', str(config),
                                       '--preflight-report', str(preflight), *extra]), \
             patch.object(run_candidate, 'gpu_guard', lambda: 'TEST; NO GPU'), \
             patch.object(run_candidate.subprocess, 'run', fake_subprocess), \
             contextlib.redirect_stdout(io.StringIO()):
            run_candidate.main()

    preflight.write_text(json.dumps(dict(status='passed', weights_saved=False, source_contract={})))
    try:
        execute()
    except ValueError:
        pass
    else:
        raise AssertionError('Wrong preflight source/config accepted')
    assert not calls
    preflight.write_text(json.dumps(dict(status='passed', weights_saved=False,
                                        source_contract=source_contract(cfg))))
    execute()
    expected = ['train.py']+['infer.py', 'evaluate.py']*(2+len(cfg['evaluation']['controls']))
    assert [s for s,_ in calls] == expected
    inference = [cmd for s,cmd in calls if s == 'infer.py']
    assert [c[c.index('--suite')+1] for c in inference] == ['videophy40', 'videophy60']+['videophy40']*4
    assert [c[c.index('--mode')+1] for c in inference] == ['normal', 'normal', *cfg['evaluation']['controls']]
    for c in inference[2:]:
        assert len(c[c.index('--cases')+1:]) == 16
    assert reused == [40]
    calls.clear()
    execute('--skip-train')
    assert not any(s == 'train.py' for s,_ in calls)
    calls.clear()
    (run/f"step{cfg['train']['max_updates']:04d}.pt").unlink()
    (run/'latest.pt').write_bytes(b'TEST FIXTURE; NOT A CHECKPOINT')
    execute()
    assert calls[0][0] == 'train.py' and calls[0][1][-2:] == ['--resume', str(run/'latest.pt')]
    return dict(stage_order=True, full60_reuses40=True, controls=cfg['evaluation']['controls'],
                control_cases=16, resume=True, stale_preflight_rejected=True, real_subprocesses=0)


def main():
    torch.set_num_threads(2)
    config_path = ROOT/'configs/r20it6_4.json'
    unchanged = config_path.read_bytes()
    cfg = json.loads(unchanged)
    data = TrainingData(cfg)
    teacher = Teacher(cfg, device='cpu')
    assert len(data) == cfg['train']['max_updates']*cfg['train']['gradient_accumulation'] == 2400
    assert len({r['id'] for r in data.rows}) == 2400
    assert len({(r['video'],tuple(r['indices'])) for r in data.rows}) == 2400
    selection=json.loads(Path(cfg['train']['sample_sequence']).read_text())
    assert len(selection['old_ids'])==1600 and len(selection['added_ids'])==800
    assert set(selection['old_ids']).isdisjoint(selection['added_ids'])
    assert set(selection['ids'])==set(selection['old_ids'])|set(selection['added_ids'])
    durations = []
    for row in data.by_id.values():
        pts = row['pts']
        assert len(pts) == 81 and all(math.isfinite(float(v)) for v in pts)
        assert all(b >= a for a,b in zip(pts, pts[1:])) and pts[-1] > pts[0]
        durations.append(pts[80]-pts[0])
        for suffix in ('_text', '_null'):
            name = row['id']+suffix
            # mmap reads provenance/metadata without copying all cached word tensors.
            evidence = torch.load(find_input(cfg, name), map_location='cpu', weights_only=True, mmap=True)
            present = suffix == '_text'
            assert evidence['sample'] == row['id'] and evidence['scope'] == 'request_only'
            assert evidence['caption'] == (row['caption'] if present else '')
            assert any(str(s).strip() for s in evidence['relations']) == present
            assert not {'memory','relation_vectors','image','first_image','first_rgb','input_canvas'} & set(evidence)
            for key in ('words_cache', 'native_words_cache'):
                assert (Path(cfg['paths'][key])/f'{name}.pt').is_file()
            words=torch.load(Path(cfg['paths']['words_cache'])/f'{name}.pt',map_location='cpu',weights_only=True,mmap=True)
            native=torch.load(Path(cfg['paths']['native_words_cache'])/f'{name}.pt',map_location='cpu',weights_only=True,mmap=True)
            assert native['sample']==row['id'] and native['scope']=='request_only'
            assert native['word_strings']==words['word_strings']==evidence['word_strings']
            assert len(words['words'])==len(native['native_words'])==len(words['word_strings'])
            assert words['words'].shape[1]==4096 and native['native_words'].shape[1]==3072
            assert torch.isfinite(words['words']).all() and torch.isfinite(native['native_words']).all()
            assert evidence['request_words'].shape[1]==4096
            assert torch.isfinite(evidence['request_words']).all()
            if row['id'] in selection['added_ids'] and present:
                assert evidence['revision']==cfg['preparation']['revision']
                assert native['reasoning_revision']==cfg['preparation']['revision']
                assert evidence['analysis_complete'] is True
                assert abs(evidence['duration']-(pts[80]-pts[0]))<1e-6

    interface=torch.load(cfg['paths']['interface_output'],map_location='cpu',weights_only=True)
    assert interface['training_samples']==2400
    assert interface['mean'].shape==(4096,) and torch.isfinite(interface['mean']).all()
    assert torch.isfinite(interface['scale']) and float(interface['scale'])>0

    shapes = []
    # Include both newly encoded and inherited examples in the actual loader.
    indices=sorted({0,2399,selection['ids'].index(selection['added_ids'][0]),
                    selection['ids'].index(selection['old_ids'][0])})
    for index in indices:
        sample = data.get(index, device='cpu')
        original = sample['text'].clone()
        own, text = training_inputs(teacher, sample, 'joint')
        empty, text_only = training_inputs(teacher, sample, 'text_only')
        assert text is sample['text'] and text_only is sample['text']
        assert torch.equal(text, original) and sample['caption']
        assert not any(empty['relations']) and empty['caption'] == ''
        assert own['words'].shape[0] == own['native_condition'].shape[0]
        assert own['words'].shape[1] == own['request_words'].shape[1] == 4096
        assert own['native_condition'].shape[1] == 3072
        assert tuple(sample['latent'].shape) == (1,48,21,30,52)
        assert sample['times'].shape == (1,21)
        torch.testing.assert_close(sample['times'][0], torch.tensor(
            [sample['row']['pts'][i]-sample['row']['pts'][0] for i in range(0,81,4)]).float())
        shapes.append(dict(id=sample['id'], reasoning_words=own['words'].shape[0],
                           caption_tokens=text.shape[1], physical_null_skips_reasoning=True))

    train_cfg = cfg['train']
    assert train_cfg['condition_probabilities'] == {'joint':.95, 'text_only':.05}
    assert condition_arm(train_cfg, 0.) == condition_arm(train_cfg, .049999) == 'text_only'
    assert condition_arm(train_cfg, .05) == condition_arm(train_cfg, .99999) == 'joint'
    def arm_at(cursor):
        draw = torch.rand(2, generator=torch.Generator().manual_seed(train_cfg['seed']*1000003+cursor))
        return condition_arm(train_cfg, draw[0]), float(draw[1])
    sequence = [arm_at(i) for i in range(len(data))]
    assert sequence[800:] == [arm_at(i) for i in range(800,len(data))]
    counts = dict(Counter(arm for arm,_ in sequence))

    protocols = {}
    for suite in ('videophy40','videophy60','all600'):
        record,cases = protocol(suite)
        expected = {'videophy40':40,'videophy60':60,'all600':600}[suite]
        assert len(cases) == len({c['id'] for c in cases}) == expected
        if suite == 'all600':
            assert sum(str(c['is_hard']) == '1' for c in cases) == 180
        c = load_case(cases[-1],cfg,record,suite,device='cpu')
        assert tuple(c['noise'].shape) == (1,48,21,30,52)
        assert not any(c['null_evidence']['relations']) and c['null_evidence']['caption'] == ''
        torch.testing.assert_close(c['video_times'], torch.arange(0,81,4)[None].float()/protocol_fps(suite))
        assert c['evidence']['words'].shape[0] == c['evidence']['native_condition'].shape[0]
        protocols[suite] = dict(count=len(cases), fps=protocol_fps(suite), endpoint_seconds=float(c['video_times'][0,-1]))
    _, forty = protocol('videophy40')
    _, sixty = protocol('videophy60')
    assert sixty[:40] == forty
    assert evaluate.aggregate([dict(sa=3,pc=5),dict(sa=4,pc=4),dict(sa=5,pc=3)]) == dict(
        count=3,sa_mean=4.,pc_mean=4.,sa_pass_rate=2/3,pc_pass_rate=2/3,joint_count=1,joint_pass_rate=1/3)

    with tempfile.TemporaryDirectory(prefix='it64_pipeline_') as temp:
        pipeline = audit_pipeline(cfg, Path(temp))
    assert config_path.read_bytes() == unchanged
    report = dict(status='passed', source_contract=source_contract(cfg),
        all2400_input_provenance_checked=True, cached_tensor_samples=shapes,
        train_condition_probabilities=train_cfg['condition_probabilities'],
        deterministic_2400_draw_counts=counts, resume_keeps_condition_and_sigma_draws=True,
        updates=600,phase_updates=[200,400],unique_training_samples=2400,
        original_caption_retained_in_both_arms=True, protocols=protocols,
        runner=pipeline, production_config_unchanged=True, GPU_used=False,
        training_submitted=False, generated_videos=0, quality_improvement_proven=False)
    path=ROOT/'reports/data_pipeline_audit.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'source_contract'},ensure_ascii=False))


if __name__ == '__main__':
    main()
