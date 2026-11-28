"""Score an immutable subset of IT2 expanded-prompt outputs and compare on matching IDs."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent
IT3 = BASELINE.parent/'physical_content_r20i3'
LEGACY = BASELINE.parent/'physical_content_v7'
sys.path.insert(0, str(BASELINE))
from common import matched_rows, matched_summaries, read, save
from evaluate import main as evaluate
from run import visible_gpus

REFERENCES = {
    'it2_original': BASELINE/'outputs/r20it2_prophy600/scores.json',
    'it3_original': IT3/'benchmark600_original/outputs/r20it3_step0400_original/scores.json',
    'it3_expanded': IT3/'benchmark600_upsampled/outputs/r20it3_step0400_upsampled/scores.json',
    'wan22_t2v': LEGACY/'prophy_wan22_ti2v_5b/summary.json',
    'wan21_t2v': LEGACY/'prophy_wan21_t2v_1_3b/summary.json',
    'r15b_b400_i2v': LEGACY/'prophy_videophy2_600/summary.json',
}


def capture(protocol, snapshot_path, count):
    if snapshot_path.exists():
        raise FileExistsError(snapshot_path)
    out = ROOT/'outputs'/protocol['model']['name']/'cases'
    ready = []
    for case in protocol['cases']:
        folder = out/case['id']
        marker, video = folder/'video.json', folder/'video.mp4'
        if marker.is_file() and video.is_file() and video.stat().st_size:
            ready.append((marker.stat().st_mtime_ns, case['index'], case, marker))
    if not 0 < count <= len(ready):
        raise ValueError(f'Expected {count} complete videos but found {len(ready)}')
    selected = sorted(ready)[:count]
    for _, _, case, marker in selected:
        video = read(marker)
        if (video['model'] != protocol['model'] or video['case'] != case['id']
                or video['caption'] != case['caption']
                or video['generation_caption'] != case['generation_caption']):
            raise ValueError(f'{case["id"]}: video provenance changed')
    snapshot = dict(count=count, hard_count=sum(str(c['is_hard']) == '1' for _, _, c, _ in selected),
                    through_utc=datetime.fromtimestamp(selected[-1][0]/1e9, timezone.utc).isoformat(),
                    case_ids=[c['id'] for _, _, c, _ in sorted(selected, key=lambda item: item[1])])
    save(snapshot_path, snapshot)
    print({key: value for key, value in snapshot.items() if key != 'case_ids'}, flush=True)


def score_shards(snapshot_path, shards):
    ids = visible_gpus()
    if len(ids) != shards or len(set(ids)) != shards:
        raise ValueError(f'Expected {shards} distinct GPUs, got {ids}')
    workers = []
    try:
        for shard, gpu in enumerate(ids):
            command = [sys.executable, '-I', '-B', '-u', __file__, '--snapshot',
                       str(snapshot_path), '--shards', str(shards), '--shard', str(shard)]
            with (snapshot_path.parent/f'shard{shard}.log').open('a') as log:
                workers.append(subprocess.Popen(
                    command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
                    stdout=log, stderr=subprocess.STDOUT))
        codes = [worker.wait() for worker in workers]
        if any(codes):
            raise RuntimeError(f'AutoEval shard exit codes: {codes}')
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
    return [row for i in range(shards)
            for row in read(snapshot_path.parent/f'shard{i}'/'scores.json')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--capture-count', type=int)
    parser.add_argument('--shards', type=int, default=2)
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    protocol = read(ROOT/'protocol.json')
    if args.capture_count is not None:
        capture(protocol, args.snapshot, args.capture_count)
        return
    snapshot = read(args.snapshot)
    by_id = {c['id']: c for c in protocol['cases']}
    cases = [by_id[i] for i in snapshot['case_ids']]
    if len(cases) != len({c['id'] for c in cases}) or len(cases) != snapshot['count']:
        raise ValueError('Invalid snapshot case IDs')
    if args.shard is not None:
        if not 0 <= args.shard < args.shards:
            parser.error('Invalid shard index')
        shard_cases = cases[args.shard::args.shards]
        scores = args.snapshot.parent/f'shard{args.shard}'/'scores.json'
        evaluate([], protocol=dict(protocol, cases=shard_cases), root=ROOT, shard_rows=scores)
        return
    metrics = {}
    for label, path in REFERENCES.items():
        metrics[label] = matched_summaries(matched_rows(read(path)['cases'], cases))
    scored = score_shards(args.snapshot, args.shards)
    if len(scored) != len(cases):
        raise ValueError('Scored cases differ from the snapshot count')
    rows = matched_rows(scored, cases)
    metrics['it2_expanded'] = matched_summaries(rows)
    save(args.snapshot.parent/'it2_expanded_scores.json', rows)
    save(args.snapshot.parent/'comparison.json',
         dict(snapshot=snapshot, metrics=metrics,
              definitions=dict(sa='SA>=4', pc='PC>=4', joint='SA>=4 and PC>=4'),
              references={name: str(path) for name, path in REFERENCES.items()}))
    print(metrics, flush=True)


if __name__ == '__main__':
    main()
