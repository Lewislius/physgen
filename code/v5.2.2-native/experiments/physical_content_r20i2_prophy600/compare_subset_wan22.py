"""Compare the scored R20IT2 ProPhy subset against Wan2.2 on the same case ids."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import aggregate, save

DEFAULT_WAN22 = (ROOT.parent / 'physical_content_v7/prophy_wan22_ti2v_5b/summary.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--subset', type=Path,
                        default=ROOT / 'outputs/r20it2_prophy600/scores_subset.json')
    parser.add_argument('--wan22', type=Path, default=DEFAULT_WAN22)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'outputs/r20it2_prophy600/comparison_wan22_subset.json')
    args = parser.parse_args()
    subset = json.loads(args.subset.read_text())
    wan22 = json.loads(args.wan22.read_text())
    base = {row['id']: row for row in wan22['cases']}
    rows = [row for row in subset['cases'] if row['id'] in base]
    if not rows:
        raise SystemExit('No matched case ids')
    r20it2_rows = [dict(id=row['id'], is_hard=row['is_hard'],
                        sa=row['r20it2_sa'], pc=row['r20it2_pc'])
                   for row in rows]
    wan22_rows = [dict(id=row['id'], is_hard=row['is_hard'],
                       sa=base[row['id']]['sa'], pc=base[row['id']]['pc'])
                  for row in rows]
    result = dict(kind='r20it2_prophy600_subset_vs_wan22',
                  subset=str(args.subset), wan22_source=str(args.wan22),
                  count=len(rows), ids=[row['id'] for row in rows],
                  r20it2=dict(all=aggregate(r20it2_rows),
                              hard=aggregate([r for r in r20it2_rows
                                              if str(r['is_hard']) == '1'])),
                  wan22=dict(all=aggregate(wan22_rows),
                             hard=aggregate([r for r in wan22_rows
                                             if str(r['is_hard']) == '1'])))
    result['delta_r20it2_minus_wan22'] = dict(
        sa_mean=result['r20it2']['all']['sa_mean'] - result['wan22']['all']['sa_mean'],
        pc_mean=result['r20it2']['all']['pc_mean'] - result['wan22']['all']['pc_mean'],
        sa_pass_rate=result['r20it2']['all']['sa_pass_rate'] - result['wan22']['all']['sa_pass_rate'],
        pc_pass_rate=result['r20it2']['all']['pc_pass_rate'] - result['wan22']['all']['pc_pass_rate'],
        joint_count=result['r20it2']['all']['joint_pass_count'] - result['wan22']['all']['joint_pass_count'])
    paired, transitions = {}, {}
    for metric in ('sa', 'pc'):
        wins = sum(r[metric] > w[metric] for r, w in zip(r20it2_rows, wan22_rows))
        losses = sum(r[metric] < w[metric] for r, w in zip(r20it2_rows, wan22_rows))
        paired[metric] = dict(r20it2_wins=wins,
                              ties=len(rows) - wins - losses,
                              wan22_wins=losses)
        transitions[metric] = dict(
            r20it2_only=sum(r[metric] >= 4 and w[metric] < 4
                            for r, w in zip(r20it2_rows, wan22_rows)),
            wan22_only=sum(r[metric] < 4 and w[metric] >= 4
                           for r, w in zip(r20it2_rows, wan22_rows)),
            both=sum(r[metric] >= 4 and w[metric] >= 4
                     for r, w in zip(r20it2_rows, wan22_rows)),
            neither=sum(r[metric] < 4 and w[metric] < 4
                        for r, w in zip(r20it2_rows, wan22_rows)))
    result['paired'] = paired
    result['pass_transitions'] = transitions
    result['cases'] = [dict(id=r['id'], is_hard=r['is_hard'],
                            r20it2_sa=r['sa'], r20it2_pc=r['pc'],
                            wan22_sa=w['sa'], wan22_pc=w['pc'],
                            delta_sa=r['sa'] - w['sa'],
                            delta_pc=r['pc'] - w['pc'])
                       for r, w in zip(r20it2_rows, wan22_rows)]
    save(args.output, result)
    print(json.dumps({key: result[key] for key in
                      ('count', 'r20it2', 'wan22', 'delta_r20it2_minus_wan22',
                       'paired', 'pass_transitions')},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
