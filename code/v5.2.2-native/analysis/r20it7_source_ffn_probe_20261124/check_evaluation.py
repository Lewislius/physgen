"""Existing-cache and score-protocol checks; no video generation or new scoring."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i7.evaluation_inputs import protocol,load_case,make_plan,PAIRED
from experiments.physical_content_r20i7.sampling import swap_reasoning
from experiments.physical_content_r20i7.evaluate import aggregate,summarize
from experiments.physical_content_r20i7.evaluate_run import stages,reuse_first40,paired_scores

cfg=json.loads((ROOT/'experiments/physical_content_r20i7/configs/final600_blk96.json').read_text())
reference,forty=protocol('videophy40')
_,sixty=protocol('videophy60')
_,paired=protocol('videophy40',list(PAIRED))
assert len(forty)==40 and len(sixty)==60 and [c['id'] for c in paired]==list(PAIRED)
assert sixty[:40]==forty
assert all(not ({'image','canvas','clauses','first_prompt'} & set(c)) for c in sixty)
for selected in (['VP002','VP002'],['VP999']):
    try:
        protocol('videophy40',selected)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid case selections must not change the denominator')

loaded=[]
for index in (1,3,40):
    case=sixty[index]
    value=load_case(case,cfg,device='cpu')
    stored=torch.load(case['initial_noise'],map_location='cpu',weights_only=True)
    assert torch.equal(value['noise'],stored.float())
    assert value['video_times'].shape==(1,21)
    assert abs(float(value['video_times'][0,-1])-80/24)<1e-6
    assert value['evidence']['caption']==case['caption']
    assert not any(str(s).strip() for s in value['null_evidence']['relations'])
    loaded.append(value)

original,donor=loaded[0]['evidence'],loaded[1]['evidence']
swapped=swap_reasoning(original,donor)
assert swapped['request_words'] is original['request_words']
assert swapped['caption']==original['caption']
assert swapped['reasoning_source_sample']=='VP004'
for key in ('words','native_condition','word_strings','word_positions','word_groups','relations'):
    assert swapped[key] is donor[key]
assert original['reasoning_source_sample']=='VP002'

checkpoint=Path(cfg['paths']['run_dir'])/'step0600.pt'
plan40=make_plan(cfg,reference,forty,checkpoint,'videophy40','normal')
plan60=make_plan(cfg,reference,sixty,checkpoint,'videophy60','normal')
assert plan40['evaluation']==reference['evaluation']==plan60['evaluation']
assert plan40['sampling']==plan60['sampling']
assert plan40['fps']==24 and plan40['sampling']['cfg']==5
assert plan40['cases']==plan60['cases'][:40]
assert plan40['checkpoint_step']==600 and plan40['swap_scope'] is None
swap_plan=make_plan(cfg,reference,paired,checkpoint,'videophy40','reasoning_swapped')
assert 'donor encoding context' in swap_plan['swap_scope']
changed=copy.deepcopy(cfg)
changed['inference']['cfg']=1.
try:
    make_plan(changed,reference,forty,checkpoint,'videophy40','normal')
except ValueError:
    pass
else:
    raise AssertionError('Comparison CFG must not silently change')

old=ROOT/'experiments/physical_content_r20i6_5/runs/fresh600_amp48_20261123T084411Z/evaluation'
old40=json.loads((old/'videophy40/scores.json').read_text())
assert abs(aggregate(old40['cases'])['pc_mean']-old40['summary']['pc_mean'])<1e-12
controls={name:json.loads((old/f'controls/{name}/scores.json').read_text())['cases']
          for name in ('off','reasoning_swapped','local_execution_off')}
comparison=paired_scores(old40['cases'],controls)
assert comparison['controls']['reasoning_swapped']['equal_pc_cases']==16
assert comparison['controls']['reasoning_swapped']['equal_sa_cases']==14
assert sum(r['pc'] for r in comparison['controls']['local_execution_off']['control_minus_normal'])==5

with tempfile.TemporaryDirectory(prefix='it7-eval-interface-') as temporary:
    output=Path(temporary)
    first=output/'videophy40/cases'
    first.mkdir(parents=True)
    for case in forty:
        (first/case['id']).symlink_to((old/'videophy40/cases'/case['id']).resolve(),target_is_directory=True)
    reuse_first40(output)
    for case in forty:
        assert (output/'videophy60/cases'/case['id']).resolve()==(old/'videophy40/cases'/case['id']).resolve()
    reuse_first40(output)  # Resume must reuse, not duplicate, the same first40.
    # Only temporary summaries are written. Old videos/score files stay read-only.
    (output/'manifest.json').write_text(json.dumps(plan40))
    (output/'scores.json').write_text(json.dumps(old40))
    summarized=summarize(output)
    assert summarized['summary']['joint_count']==8
    incomplete=dict(old40,cases=old40['cases'][:-1])
    (output/'scores.json').write_text(json.dumps(incomplete))
    try:
        summarize(output)
    except ValueError:
        pass
    else:
        raise AssertionError('Incomplete scores must not produce a final comparison')

sequence=stages()
assert [step['mode'] for step in sequence]==['normal','normal','off','reasoning_swapped','source_mean_values']
assert all(step['cases']==list(PAIRED) for step in sequence[2:])
report=dict(scope='IT7 evaluation interfaces against existing fixed40/60 caches and old IT6.5 scores; no new scores/videos',
    real_case_inputs=['VP002','VP004','VP041'],persisted_noise_unchanged=True,
    fps=24,latent_times='0,4,...,80 divided by24',
    full_reasoning_swap_target_request_retained=True,reference_evaluator_settings_unchanged=True,
    first40_videos_and_scores_reused=True,paired_score_summary_matches_existing_results=True,
    incomplete_score_summary_rejected=True,new_normal_videos_planned=60,paired_control_videos_planned=48,
    full600_enabled=False,
    untested=['actual GPU sampler and VAE decode through infer.py','AutoEval execution on future IT7 videos',
              'actual IT7 image quality, physical consistency and correct-reasoning benefit'])
path=Path(__file__).with_name('evaluation_review.json')
path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
