"""Read existing scores for MQ/historical comparison; no generation or rescoring."""
import datetime
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT / 'experiments'
REFERENCES = {
    'official_native': EXP / 'native_wan22_amp48_controls/inference_outputs/native_t2v_70666',
    'IT2_400': EXP / 'physical_content_r20i2/inference_outputs/r20it2_dual_branch400/step0400_seed42',
    'IT3_400': EXP / 'physical_content_r20i3/inference_outputs/r20it3_centered_value400/step0400_seed42',
    'IT6_400': EXP / 'physical_content_r20i6/runs/r20it6_source_local400/evaluation',
    'IT6_4_600_2400': EXP / 'physical_content_r20i6_4/runs/r20it6_4_tar_local600_unique2400/evaluation',
    'IT6_5_600_2400': EXP / 'physical_content_r20i6_5/runs/fresh600_amp48_20261123T084411Z/evaluation',
    'IT7_400_1600': EXP / 'physical_content_r20i7/runs/fresh400_1600_blk96_20261124T114241Z/evaluation',
}


def read_scores(path, count):
    if not path.is_file():
        return {'status': 'pending', 'scores_path': str(path)}
    obj = json.loads(path.read_text())
    rows = obj['cases']
    ids = [row['id'] for row in rows]
    if len(rows) != count or len(set(ids)) != count:
        return {'status': 'incomplete', 'observed_count': len(rows),
                'expected_count': count, 'scores_path': str(path)}
    if any(row[k] not in (1, 2, 3, 4, 5) for row in rows for k in ('sa', 'pc')):
        raise ValueError(f'Invalid complete score set: {path}')
    summary = dict(count=count, sa_mean=sum(row['sa'] for row in rows)/count,
                   pc_mean=sum(row['pc'] for row in rows)/count,
                   joint_count=sum(row['sa'] >= 4 and row['pc'] >= 4 for row in rows))
    result = dict(status='complete', scores_path=str(path), summary=summary, cases=rows,
                  visual_review_required_for_every_case=True,
                  high_pc_low_sa_review_ids=[r['id'] for r in rows if r['pc'] == 5 and r['sa'] <= 2])
    manifest = path.with_name('manifest.json')
    if manifest.is_file():
        plan = json.loads(manifest.read_text())
        if {row['id'] for row in plan['cases']} != set(ids):
            raise ValueError(f'Score/manifest case mismatch: {path}')
        result['protocol'] = {key: plan.get(key) for key in ('fps', 'sampling', 'evaluation', 'task')}
        result['manifest_path'] = str(manifest)
    return result


def suites(folder):
    sixty = folder/'videophy60/scores.json'
    if (folder/'full60/videophy60/scores.json').is_file():
        sixty = folder/'full60/videophy60/scores.json'
    return {'fixed40': read_scores(folder/'videophy40/scores.json', 40),
            'complete60': read_scores(sixty, 60)}


def matched_deltas(current, reference):
    if current['status'] != 'complete' or reference['status'] != 'complete':
        return {'status': 'pending_complete_scores'}
    old = {row['id']: row for row in reference['cases']}
    if set(old) != {row['id'] for row in current['cases']}:
        return {'status': 'case_set_differs'}
    if any(row.get('caption') != old[row['id']].get('caption') for row in current['cases']):
        return {'status': 'caption_differs'}
    changes = [dict(id=row['id'], sa_delta=row['sa']-old[row['id']]['sa'],
                    pc_delta=row['pc']-old[row['id']]['pc']) for row in current['cases']]
    return dict(status='same_cases_and_captions', cases=changes,
                summary_delta={key: current['summary'][key]-reference['summary'][key]
                               for key in ('sa_mean', 'pc_mean', 'joint_count')},
                interpretation='Consult saved protocol and actual videos; equal case IDs alone do not prove equal training or visual quality.')


def main():
    submission = json.loads((HERE/'submissions/latest_formal.json').read_text())
    output = Path(submission['run_dir'])/'evaluation'
    historical = {name: suites(folder) for name, folder in REFERENCES.items()}
    current = suites(output)
    controls = {mode: read_scores(output/f'controls/{mode}/scores.json', 16)
                for mode in ('off', 'reasoning_swapped', 'source_mean_values', 'metaquery_off')}
    comparisons = {name: {suite: matched_deltas(current[suite], reference[suite])
                          for suite in ('fixed40', 'complete60')}
                   for name, reference in historical.items()}
    forty = current['fixed40']
    metric_target = None
    if forty['status'] == 'complete':
        s = forty['summary']
        metric_target = s['sa_mean'] >= 3.25 and s['pc_mean'] >= 3.9 and s['joint_count'] >= 13
    result = dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  experiment_id=submission['experiment_id'], current=current,
                  controls=controls, historical=historical, comparisons=comparisons,
                  fixed40_metric_targets=dict(sa_min=3.25, pc_min=3.9, joint_min=13),
                  fixed40_metric_target_met=metric_target,
                  actual_visual_quality_verified=False, goal_achieved=False,
                  new_videos_generated=0, new_scores_generated=0,
                  notes=[
                      'PC=5/SA<=2 flags identify videos to inspect; they do not prove score hacking by themselves.',
                      'IT6.4/6.5 references use different training budgets; do not attribute differences to architecture alone.',
                      'Whole cached-source swap includes donor encoding context; it is not a pure reasoning-text intervention.',
                      'Every fixed40 and extra20 video needs actual visual/process review before a quality conclusion.',
                  ])
    path = HERE/'comparison_scores.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(report=str(path), current_status=forty['status'],
                         historical_summaries={name: {suite: obj.get('summary', obj['status'])
                                                       for suite, obj in reference.items()}
                                               for name, reference in historical.items()}), ensure_ascii=False))


if __name__ == '__main__':
    main()
