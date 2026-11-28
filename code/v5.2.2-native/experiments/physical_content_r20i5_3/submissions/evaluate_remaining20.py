"""Generate and score the disjoint 20 prompts, then merge existing 40 scores."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original-job', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()

    original_job = json.loads(args.original_job.read_text())
    source = Path(original_job['source'])
    sys.path.insert(0, str(source))
    import bootstrap
    from benchmark_inputs import reference
    from physical_content.common import atomic_json, gpu_guard
    from pipeline import evaluator_environment, run_stage

    output = Path(original_job['output'])
    checkpoint = Path(original_job['checkpoint'])
    original = output / 'videophy40'
    additional = output / 'videophy60'
    merged = output / 'full60' / 'videophy60'
    manifest = json.loads((original / 'manifest.json').read_text())
    scores = json.loads((original / 'scores.json').read_text())
    protocol = reference()
    extra = protocol['extra_ids']
    expected = {case['id']: case['caption'] for case in protocol['cases']
                if case['id'] not in extra}
    if (not checkpoint.is_file() or manifest['checkpoint'] != str(checkpoint)
            or manifest['evaluation'] != protocol['evaluation']
            or {x['id']: x['caption'] for x in manifest['cases']} != expected
            or {x['id']: x['caption'] for x in scores['cases']} != expected
            or len(expected) != 40 or len(extra) != 20):
        raise ValueError('The completed 40 cases do not match the frozen checkpoint and protocol')
    plan = dict(source=str(source), checkpoint=str(checkpoint), output=str(output),
                extra_cases=extra, family='IT5.3', prior_40=str(original),
                full60=str(merged), guidance=manifest['guidance'])
    if args.describe:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    job = args.original_job.parent.parent / os.environ['DET_EXPERIMENT_ID']
    gpu_guard(job)
    python = [sys.executable, '-I', '-B', '-u']

    def stage(name, command, environment=None):
        atomic_json(dict(status=name, **plan), job / 'status.json')
        run_stage(command, job / (name + '.log'), environment)

    stage('extra20_generation', [*python, str(source / 'infer.py'),
                '--checkpoint', str(checkpoint), '--output', str(output),
                '--suite', 'videophy60', '--cases', *extra])
    if not (additional / 'scores.json').is_file():
        stage('extra20_scoring', ['/home/liuzhirui/miniconda3/envs/physvid/bin/python',
                    '-I', '-B', '-u', str(bootstrap.BASE / 'tools/evaluate_videophy2.py'),
                    str(additional)], evaluator_environment())
    merge_record = job / 'merge.json'
    atomic_json(dict(checkpoint=str(checkpoint), completed_part=str(original),
                     additional_part=str(additional), merge_target=str(merged)), merge_record)
    stage('merge60', [*python, str(source / 'merge60.py'), str(merge_record)])
    stage('main_report', [*python, str(source / 'reports.py'),
                '--output', str(output / 'full60' / 'main_scores.json'),
                '--folders', str(original), str(merged)])
    atomic_json(dict(status='complete', **plan), job / 'status.json')


if __name__ == '__main__':
    main()
