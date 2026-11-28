"""Compare same-checkpoint normal vs C-off (PWCA-only) on fixed40, full60, paired16."""
from pathlib import Path
import argparse
import json
import math

PAIRED = ['VP002', 'VP004', 'VP005', 'VP009', 'VP010', 'VP013', 'VP015', 'VP016',
          'VP017', 'VP018', 'VP024', 'VP025', 'VP026', 'VP027', 'VP034', 'VP038']
THRESHOLD = 4


def read_scores(folder, ids=None):
    path = Path(folder) / 'scores.json'
    value = json.loads(path.read_text())
    rows = {row['id']: row for row in value['cases']}
    if len(rows) != len(value['cases']):
        raise ValueError(f'Duplicate case id in {path}')
    if ids is not None:
        missing = set(ids) - set(rows)
        if missing:
            raise ValueError(f'Missing paired cases in {path}: {sorted(missing)}')
        rows = {case: rows[case] for case in ids}
    return rows, value['summary'], str(path)


def aggregate(rows):
    values = list(rows.values())
    if not values:
        raise ValueError('No scores')
    count = len(values)
    joint = sum(row['sa'] >= THRESHOLD and row['pc'] >= THRESHOLD
                for row in values)
    return dict(
        count=count,
        sa=sum(row['sa'] for row in values) / count,
        pc=sum(row['pc'] for row in values) / count,
        joint=joint,
        joint_pass_rate=joint / count,
        sa_pass_rate=sum(row['sa'] >= THRESHOLD for row in values) / count,
        pc_pass_rate=sum(row['pc'] >= THRESHOLD for row in values) / count,
    )


def sign_p(wins, losses):
    """Two-sided exact binomial sign test, ties excluded."""
    count = wins + losses
    if count == 0:
        return 1.0
    tail = sum(math.comb(count, index) for index in range(min(wins, losses) + 1))
    return min(1.0, 2 * tail / 2 ** count)


def compare(normal, off, ids):
    missing = set(ids) - set(normal) or set(ids) - set(off)
    if missing:
        raise ValueError(f'Missing comparison cases: {sorted(missing)}')
    normal = {case: normal[case] for case in ids}
    off = {case: off[case] for case in ids}
    sa_wins = sum(normal[case]['sa'] > off[case]['sa'] for case in ids)
    sa_losses = sum(normal[case]['sa'] < off[case]['sa'] for case in ids)
    sa_ties = len(ids) - sa_wins - sa_losses
    pc_wins = sum(normal[case]['pc'] > off[case]['pc'] for case in ids)
    pc_losses = sum(normal[case]['pc'] < off[case]['pc'] for case in ids)
    pc_ties = len(ids) - pc_wins - pc_losses
    normal_joint = {case for case in ids
                    if normal[case]['sa'] >= THRESHOLD
                    and normal[case]['pc'] >= THRESHOLD}
    off_joint = {case for case in ids
                 if off[case]['sa'] >= THRESHOLD
                 and off[case]['pc'] >= THRESHOLD}
    normal_agg, off_agg = aggregate(normal), aggregate(off)
    return dict(
        ids=list(ids),
        normal=normal_agg,
        c_off=off_agg,
        delta_normal_minus_c_off=dict(
            sa=normal_agg['sa'] - off_agg['sa'],
            pc=normal_agg['pc'] - off_agg['pc'],
            joint=normal_agg['joint'] - off_agg['joint'],
        ),
        sa_paired=dict(normal_wins=sa_wins, ties=sa_ties,
                       normal_losses=sa_losses, sign_test_p=sign_p(sa_wins, sa_losses)),
        pc_paired=dict(normal_wins=pc_wins, ties=pc_ties,
                       normal_losses=pc_losses, sign_test_p=sign_p(pc_wins, pc_losses)),
        joint_gained=sorted(normal_joint - off_joint),
        joint_lost=sorted(off_joint - normal_joint),
        per_case=[dict(
            id=case,
            normal_sa=normal[case]['sa'], normal_pc=normal[case]['pc'],
            c_off_sa=off[case]['sa'], c_off_pc=off[case]['pc'],
            delta_sa=normal[case]['sa'] - off[case]['sa'],
            delta_pc=normal[case]['pc'] - off[case]['pc'],
        ) for case in ids],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--normal-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    normal40, _, normal40_source = read_scores(args.normal_root / 'videophy40')
    off40, _, off40_source = read_scores(args.root / 'videophy40')
    normal60, _, normal60_source = read_scores(
        args.normal_root / 'full60' / 'videophy60')
    off60, _, off60_source = read_scores(
        args.root / 'full60' / 'videophy60')
    normal16 = {case: normal40[case] for case in PAIRED}
    # Primary fixed16 comparison: both arms are filtered from their own fixed40
    # run, so case order, noise, and generation context match exactly.
    paired16 = compare(normal16, {case: off40[case] for case in PAIRED}, PAIRED)
    separate = None
    off16_source = None
    try:
        off16, _, off16_source = read_scores(
            args.root / 'paired16' / 'videophy40', PAIRED)
        separate = compare(normal16, off16, PAIRED)
    except (FileNotFoundError, ValueError) as exc:
        separate = dict(status='unavailable', reason=str(exc))

    result = dict(
        kind='same_checkpoint_c_off',
        normal_root=str(args.normal_root),
        ablation_root=str(args.root),
        sources=dict(normal40=normal40_source, c_off40=off40_source,
                     normal60=normal60_source, c_off60=off60_source,
                     c_off16=off16_source),
        main40=compare(normal40, off40, sorted(normal40)),
        full60=compare(normal60, off60, sorted(normal60)),
        paired16=paired16,
        paired16_separate=separate,
        interpretation=(
            'Positive delta_normal_minus_c_off means the normal checkpoint '
            '(C physical read on) scored higher than the same checkpoint with '
            'the two C-to-physical Q/K update projections zeroed. C-off keeps '
            'PWCA, so this measures the C contribution beyond PWCA. The primary '
            'paired16 is filtered from the two fixed40 runs; paired16_separate '
            'is the explicit 16-case rerun and serves as a consistency check. '
            'Sign-test p-values are descriptive and are not corrected for '
            'multiple comparisons.'),
    )
    ablation = args.root / 'c_off.json'
    if ablation.is_file():
        result['ablation'] = json.loads(ablation.read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    compact = {key: dict(
        normal=result[key]['normal'],
        c_off=result[key]['c_off'],
        delta=result[key]['delta_normal_minus_c_off'],
        sa_paired=result[key]['sa_paired'],
        pc_paired=result[key]['pc_paired'],
        joint_gained=result[key]['joint_gained'],
        joint_lost=result[key]['joint_lost'],
    ) for key in ('main40', 'full60', 'paired16')}
    if separate and separate.get('normal'):
        compact['paired16_separate'] = dict(
            normal=separate['normal'],
            c_off=separate['c_off'],
            delta=separate['delta_normal_minus_c_off'],
            sa_paired=separate['sa_paired'],
            pc_paired=separate['pc_paired'],
            joint_gained=separate['joint_gained'],
            joint_lost=separate['joint_lost'],
        )
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
