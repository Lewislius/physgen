"""The unchanged official evaluator, with reuse of complete case scores."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i7.evaluate import aggregate


def completed_rows(output, plan):
    rows = []
    for case in plan['cases']:
        folder = output / 'cases' / case['id']
        row = dict(id=case['id'], caption=case['caption'])
        if 'generation_seed' in case:
            row['generation_seed'] = case['generation_seed']
        for task in ('sa', 'pc'):
            path = folder / f'planned.{task}.json'
            if not path.is_file():
                return None
            record = json.loads(path.read_text())
            if (record.get('case_id') != case['id'] or record.get('task') != task
                    or record.get('score') not in (1, 2, 3, 4, 5)):
                raise ValueError('A saved official score belongs to a different case/task')
            row[task] = record['score']
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    plan = json.loads((args.output / 'manifest.json').read_text())
    ids = [case['id'] for case in plan['cases']]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Score each declared case exactly once')
    rows = completed_rows(args.output, plan)
    if rows is None and not args.summarize_only:
        path = ROOT / 'tools/evaluate_videophy2.py'
        spec = importlib.util.spec_from_file_location('it11_official_autoeval', path)
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        previous = sys.argv
        try:
            sys.argv = [str(path), str(args.output)]
            evaluator.main()
        finally:
            sys.argv = previous
        rows = completed_rows(args.output, plan)
    if rows is None:
        raise ValueError('Finish all declared case scores before summarizing')
    summary = aggregate(rows, plan['evaluation']['joint_threshold'])
    summary.update(scope=plan['scope'], training_verifier_is_independent=True)
    result = dict(summary=summary, cases=rows, checkpoint=plan['checkpoint'],
                  revision=plan['revision'], suite=plan['suite'], mode=plan['mode'])
    destination = args.output / 'scores.json'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(destination)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
