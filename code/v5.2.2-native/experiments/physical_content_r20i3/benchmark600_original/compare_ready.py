"""Score a snapshot of finished IT3 videos and compare the same case IDs across runs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EXPANDED = ROOT.parent/'benchmark600_upsampled'
sys.path.insert(0, str(EXPANDED))
from run_upsampled import completed_video, load_protocol, output_dir, video_identity
from prepare_protocol import REFERENCE, read, save
from common import matched_rows, matched_summaries
from evaluate import main as evaluate


def capture(protocol, path, cutoff):
    if path.exists():
        raise FileExistsError(path)
    selected = []
    for case in protocol['cases']:
        folder = output_dir(protocol)/'cases'/case['id']
        marker = folder/'video.json'
        if (marker.is_file() and marker.stat().st_mtime <= cutoff.timestamp()
                and completed_video(folder, video_identity(protocol, case))):
            selected.append(case)
    if not selected:
        raise ValueError('No completed videos at the snapshot time')
    snapshot = dict(cutoff_utc=cutoff.isoformat(), case_ids=[c['id'] for c in selected],
                    count=len(selected), hard_count=sum(str(c['is_hard']) == '1' for c in selected))
    save(path, snapshot)
    print(json.dumps({k: v for k, v in snapshot.items() if k != 'case_ids'}))


def compare(protocol, snapshot_path):
    snapshot = read(snapshot_path)
    by_id = {case['id']: case for case in protocol['cases']}
    cases = [by_id[case_id] for case_id in snapshot['case_ids']]
    report_dir = snapshot_path.parent
    expanded = load_protocol(EXPANDED/'protocol.json')
    references = {
        'it3_expanded': (expanded, output_dir(expanded)/'scores.json'),
        'it2_original': (read(REFERENCE/'protocol.json'),
                         REFERENCE/'outputs/r20it2_prophy600/scores.json'),
    }
    metrics = {}
    for label, (reference, path) in references.items():
        if reference['evaluation'] != protocol['evaluation']:
            raise ValueError(f'{label} used a different evaluator configuration')
        metrics[label] = matched_summaries(matched_rows(read(path)['cases'], cases))
    partial_scores = report_dir/'it3_original_scores.json'
    if not partial_scores.is_file():
        evaluate([], protocol=dict(protocol, cases=cases), root=ROOT, shard_rows=partial_scores)
    original_scores = read(partial_scores)
    if len(original_scores) != len(cases):
        raise ValueError('IT3 original scores do not cover exactly the snapshot')
    metrics['it3_original'] = matched_summaries(matched_rows(original_scores, cases))
    result = dict(snapshot=snapshot, definitions=dict(sa='SA>=4', pc='PC>=4', joint='SA>=4 and PC>=4'),
                  metrics=metrics)
    save(report_dir/'comparison.json', result)
    print(json.dumps(dict(stage='comparison_complete', metrics=metrics)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--capture-at', type=datetime.fromisoformat)
    args = parser.parse_args()
    protocol = load_protocol(ROOT/'protocol.json')
    if args.capture_at is not None:
        capture(protocol, args.snapshot, args.capture_at.astimezone(timezone.utc))
    else:
        compare(protocol, args.snapshot)


if __name__ == '__main__':
    main()
