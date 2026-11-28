"""Summarize completed original-prompt results without changing official scores.

This reads existing score files only. Metric improvements are not automatic
physical-process or visual-quality judgments, and never trigger a new job.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
NATIVE = ROOT / 'experiments/physical_content_v7/native_wan_t2v/outputs/native_t2v_69505'
CONTROLS = ('off', 'reasoning_swapped', 'source_mean_values',
            'physical_attention_off', 'physical_features_off')


def load_scores(path, count):
    if not path.is_file():
        return {'status': 'waiting_for_scores', 'path': str(path)}, None
    raw = json.loads(path.read_text())['cases']
    rows = list(raw.values()) if isinstance(raw, dict) else raw
    cases = {row['id']: row for row in rows}
    if len(cases) != len(rows):
        raise ValueError(f'Duplicate scored cases: {path}')
    for row in rows:
        if any(isinstance(row[k], bool) or row[k] != int(row[k]) or not 1 <= row[k] <= 5
               for k in ('sa', 'pc')):
            raise ValueError(f'Invalid official integer score: {path}, {row["id"]}')
    if len(cases) != count:
        return {'status': 'incomplete_scores', 'count': len(cases),
                'expected': count, 'path': str(path)}, None
    manifest = path.with_name('manifest.json')
    if manifest.is_file():
        plan = json.loads(manifest.read_text())
        planned = {row['id']: row for row in plan['cases']}
        if set(cases) != set(planned):
            raise ValueError(f'Score/manifest case mismatch: {path}')
        for identifier, row in cases.items():
            entry = planned[identifier]
            if row['caption'] != entry['caption']:
                raise ValueError(f'Scoring caption mismatch: {path}, {identifier}')
            if entry.get('generation_caption', entry['caption']) != entry['caption']:
                raise ValueError(f'Expanded prompts must not enter this comparison: {path}')
    return {'status': 'complete_scores', 'path': str(path), **summary(cases)}, cases


def summary(cases):
    rows = list(cases.values())
    count = len(rows)
    if not count:
        raise ValueError('Cannot summarize an empty set')
    sa_pass = sum(row['sa'] >= 4 for row in rows)
    pc_pass = sum(row['pc'] >= 4 for row in rows)
    joint = sum(row['sa'] >= 4 and row['pc'] >= 4 for row in rows)
    return dict(count=count, sa_mean=sum(row['sa'] for row in rows)/count,
                pc_mean=sum(row['pc'] for row in rows)/count,
                sa_pass_count=sa_pass, pc_pass_count=pc_pass, joint_count=joint,
                sa_pass_rate=sa_pass/count, pc_pass_rate=pc_pass/count,
                joint_pass_rate=joint/count)


def compare(candidate, reference):
    if set(candidate) != set(reference):
        raise ValueError('Compare exactly the same cases, never a prefix against a full set')
    rows = []
    for identifier in sorted(candidate):
        new, old = candidate[identifier], reference[identifier]
        if new['caption'] != old['caption']:
            raise ValueError(f'Different scoring prompts for {identifier}')
        new_joint = new['sa'] >= 4 and new['pc'] >= 4
        old_joint = old['sa'] >= 4 and old['pc'] >= 4
        rows.append(dict(id=identifier, caption=new['caption'],
            candidate_sa=new['sa'], candidate_pc=new['pc'],
            reference_sa=old['sa'], reference_pc=old['pc'],
            delta_sa=new['sa']-old['sa'], delta_pc=new['pc']-old['pc'],
            joint_gained=new_joint and not old_joint,
            joint_lost=old_joint and not new_joint,
            pc_pass_gained=old['pc'] < 4 <= new['pc'],
            pc_pass_lost=new['pc'] < 4 <= old['pc'],
            new_pc5=old['pc'] < 5 and new['pc'] == 5,
            pc5_to4=old['pc'] == 5 and new['pc'] == 4))
    wins_ties_losses = {k: {label: sum(test(row['delta_'+k]) for row in rows)
                           for label, test in [('wins', lambda x: x > 0),
                                               ('ties', lambda x: x == 0),
                                               ('losses', lambda x: x < 0)]}
                        for k in ('sa', 'pc')}
    events = {k: [row['id'] for row in rows if row[k]] for k in
              ('joint_gained', 'joint_lost', 'pc_pass_gained',
               'pc_pass_lost', 'new_pc5', 'pc5_to4')}
    return dict(count=len(rows), candidate=summary(candidate), reference=summary(reference),
                delta_sa=sum(row['delta_sa'] for row in rows)/len(rows),
                delta_pc=sum(row['delta_pc'] for row in rows)/len(rows),
                wins_ties_losses=wins_ties_losses, case_groups=events, cases=rows)


def make_report(evaluation):
    result = dict(utc=datetime.now(timezone.utc).isoformat(), evaluation=str(evaluation),
        scope='Original fixed40/60 and completed paired16; scores only, not a visual-quality judgment.',
        direction='candidate minus reference; paired controls use normal as candidate',
        official_scores_modified=False, goal_achieved=False,
        visual_process_review='required_separately', suites={}, controls={})
    loaded = {}
    for count, native_path in [(40, NATIVE/'videophy40/scores.json'),
                               (60, NATIVE/'full60/videophy60/scores.json')]:
        own, candidate = load_scores(evaluation/f'videophy{count}/scores.json', count)
        native, reference = load_scores(native_path, count)
        entry = dict(normal=own, native=native)
        expected = {f'VP{i:03d}' for i in range(1, count+1)}
        for rows in (candidate, reference):
            if rows is not None and set(rows) != expected:
                raise ValueError(f'Not the complete fixed{count} set')
        if candidate is not None and reference is not None:
            entry['comparison_to_native'] = compare(candidate, reference)
        if count == 40 and candidate is not None:
            s = summary(candidate)
            entry['numerical_aspirations_met'] = (
                s['sa_mean'] >= 3.25 and s['pc_mean'] >= 3.9 and s['joint_count'] > 10)
        result['suites'][f'videophy{count}'] = entry
        loaded[count] = candidate
    for mode in CONTROLS:
        control, rows = load_scores(evaluation/f'controls/{mode}/scores.json', 16)
        if rows is not None and loaded[40] is not None:
            if not set(rows) <= set(loaded[40]):
                raise ValueError(f'Control {mode} is outside fixed40')
            control['normal_minus_control'] = compare(
                {key: loaded[40][key] for key in rows}, rows)
        result['controls'][mode] = control
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    report = make_report(args.evaluation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(args.output)
    print(json.dumps({suite: record['normal'] for suite, record in report['suites'].items()},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
