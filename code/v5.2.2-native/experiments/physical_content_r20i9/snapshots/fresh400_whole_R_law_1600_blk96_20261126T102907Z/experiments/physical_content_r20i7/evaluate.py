"""Use the unchanged fixed40/60 evaluator and summarize only complete scores."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

SOURCE_ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0] = [str(SOURCE_ROOT),str(BASE)]
from experiments.physical_content_r20i7.runtime import gpu_guard


def aggregate(rows, threshold=4):
    if not rows or any(r[k] not in (1,2,3,4,5) for r in rows for k in ('sa','pc')):
        raise ValueError('Every selected case requires valid SA and PC scores')
    n = len(rows)
    joint = sum(r['sa'] >= threshold and r['pc'] >= threshold for r in rows)
    return dict(count=n,sa_mean=sum(r['sa'] for r in rows)/n,pc_mean=sum(r['pc'] for r in rows)/n,
        sa_pass_rate=sum(r['sa'] >= threshold for r in rows)/n,
        pc_pass_rate=sum(r['pc'] >= threshold for r in rows)/n,
        joint_count=joint,joint_pass_rate=joint/n)


def summarize(output):
    plan = json.loads((output/'manifest.json').read_text())
    result = json.loads((output/'scores.json').read_text())
    ids = [c['id'] for c in plan['cases']]
    rows = result['cases']
    if len(set(ids)) != len(ids) or len(rows) != len(ids) or {r['id'] for r in rows} != set(ids):
        raise ValueError('Scores must cover exactly the declared cases')
    result['summary'].update(aggregate(rows,plan['evaluation']['joint_threshold']))
    result.update(checkpoint=plan['checkpoint'],revision=plan['revision'],suite=plan['suite'],mode=plan['mode'])
    (output/'scores.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--summarize-only',action='store_true')
    args = parser.parse_args()
    if not args.summarize_only:
        gpu_guard()
        path = BASE/'tools/evaluate_videophy2.py'
        spec = importlib.util.spec_from_file_location('it7_existing_autoeval',path)
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        previous = sys.argv
        try:
            sys.argv = [str(path),str(args.output)]
            evaluator.main()
        finally:
            sys.argv = previous
    result = summarize(args.output)
    print(json.dumps({k:v for k,v in result.items() if k != 'cases'},ensure_ascii=False))


if __name__ == '__main__':
    main()
