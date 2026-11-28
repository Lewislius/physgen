"""Unchanged local VideoPhy2 AutoEval/parser, with ALL600 and HARD180 summaries."""
import importlib.util
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE, OUTPUT, REFERENCE, aggregate, read, save


def main():
    from experiments.physical_content_r20i7.runtime import gpu_guard
    gpu_guard()
    plan = read(OUTPUT / 'manifest.json')
    for case in plan['cases']:
        video = OUTPUT / 'cases' / case['id'] / 'planned.mp4'
        metadata = read(video.with_suffix('.json'))
        if not video.is_file() or metadata['checkpoint'] != plan['checkpoint'] or metadata['caption'] != case['caption']:
            raise ValueError('Every declared video must match the MQ checkpoint and caption')
    def module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        return result
    evaluator = module('mq600_unchanged_autoeval', BASE / 'tools/evaluate_videophy2.py')
    official = module('mq600_existing_parser', REFERENCE / 'common.py')
    evaluator.parse_score = official.physvid_score
    previous = sys.argv
    try:
        sys.argv = [str(BASE / 'tools/evaluate_videophy2.py'), str(OUTPUT)]
        evaluator.main()
    finally:
        sys.argv = previous
    result = read(OUTPUT / 'scores.json')
    rows = result['cases']
    cases = {case['id']: case for case in plan['cases']}
    if len(rows) != 600 or {row['id'] for row in rows} != set(cases):
        raise ValueError('ALL600 requires exactly600 unique scored cases')
    for row in rows:
        case = cases[row['id']]
        row.update(is_hard=case['is_hard'], source_case=case['source_id'])
    hard = [row for row in rows if str(row['is_hard']) == '1']
    if len(hard) != 180:
        raise ValueError('HARD180 must contain exactly180 scored cases')
    result['summary'].update(aggregate(rows))
    result.update(hard=aggregate(hard), checkpoint=plan['checkpoint'], revision=plan['revision'],
                  suite='all600', model=plan['model'], definitions=dict(sa='SA>=4', pc='PC>=4', joint='SA>=4 and PC>=4'))
    save(OUTPUT / 'scores.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}), flush=True)


if __name__ == '__main__':
    main()
