"""Exercise pipeline selection/reuse/scoring with temporary synthetic records.

No model inference or evaluator prediction is run. Synthetic fixture scores
only test orchestration and arithmetic; they are never benchmark evidence.
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]
from evaluate_run import run_pipeline, commands, stages
from experiments.physical_content_r20i7.evaluation_inputs import protocol, PAIRED
from experiments.physical_content_r20i7.evaluate import summarize
import run_candidate


def run():
    spec = importlib.util.spec_from_file_location('original_videophy_scorer', ROOT/'tools/evaluate_videophy2.py')
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    generated = []
    with tempfile.TemporaryDirectory(prefix='it7_evaluation_contract_') as directory:
        temporary = Path(directory)
        checkpoint = temporary/'fixture.pt'
        checkpoint.write_text('not a model; orchestration fixture')
        output = temporary/'evaluation'

        def execute(command, **kwargs):
            assert kwargs['check'] is True
            if '--suite' in command:
                assert Path(command[3])==HERE/'infer.py'
                assert '--cases' not in command
                suite = command[command.index('--suite')+1]
                mode = command[command.index('--mode')+1]
                destination = Path(command[command.index('--output')+1])
                selected = PAIRED if '--paired16' in command else None
                reference, cases = protocol(suite, selected)
                destination.mkdir(parents=True, exist_ok=True)
                plan = dict(cases=cases, evaluation=reference['evaluation'], scope='synthetic test records only',
                    checkpoint=str(checkpoint), revision='synthetic-test-only', suite=suite, mode=mode)
                (destination/'manifest.json').write_text(json.dumps(plan))
                for case in cases:
                    folder = destination/'cases'/case['id']
                    if folder.exists():
                        assert suite=='videophy60' and folder.is_symlink()
                        continue
                    folder.mkdir(parents=True)
                    (folder/'planned.mp4').write_bytes(b'fixture, not a real video')
                    (folder/'planned.json').write_text(json.dumps(dict(fixture=True)))
                    for task in ('sa', 'pc'):
                        number = int(case['id'][2:])
                        value = 1+(number+(1 if task=='pc' else 0))%5
                        (folder/f'planned.{task}.json').write_text(json.dumps(
                            dict(task=task, score=value, case_id=case['id'], raw=str(value))))
                    generated.append((mode, case['id']))
            else:
                destination = Path(command[-1])
                plan = json.loads((destination/'manifest.json').read_text())
                # Execute the existing scorer's cache/read/aggregation path.
                # No inference object is provided, so a cache miss fails.
                with contextlib.redirect_stdout(io.StringIO()):
                    scorer.evaluate(destination, plan, plan['evaluation'], None, None, None, None, None)
                summarize(destination)

        with contextlib.redirect_stdout(io.StringIO()):
            run_pipeline(checkpoint, output, run=execute)
        assert len(generated)==108 and len(set(generated))==108
        assert sum(mode=='normal' for mode, _ in generated)==60
        pairs = json.loads((output/'paired16_scores.json').read_text())
        assert pairs['normal']['count']==16
        for row in pairs['controls'].values():
            assert row['summary']['count']==16
            assert row['equal_pc_cases']==16 and row['equal_sa_cases']==16
        full = json.loads((output/'videophy60/scores.json').read_text())
        assert full['summary']['count']==60 and len(full['cases'])==60
        assert all((output/f'videophy60/cases/VP{i:03d}').is_symlink() for i in range(1,41))

        # The production parser, not a duplicated argparse definition, accepts
        # the exact new driver command for the fixed paired subset.
        control = stages()[2]
        command = commands(checkpoint, output/'parser_only', control)[0][1]+['--describe']
        result = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
        description = json.loads(result.stdout)
        assert set(description['cases'])==set(PAIRED) and len(description['cases'])==16

        # A failed/held training process must not launch an evaluation process.
        cfg = json.loads((HERE/'candidate.json').read_text())
        with patch.object(sys, 'argv', ['run_candidate.py', '--config', str(HERE/'candidate.json')]), \
             patch.object(run_candidate.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'held_training')) as runner:
            try:
                run_candidate.main()
            except subprocess.CalledProcessError:
                pass
            else:
                raise AssertionError('A failed training process was silently accepted')
            assert runner.call_count==1
        assert cfg['submission_hold'] is True
    report = dict(status='evaluation_orchestration_cpu_checked',
        scope='Temporary synthetic records plus the unchanged scorer aggregation; no videos generated or scored by a model',
        exact_candidate_paired_parser_checked=True, first40_reused_for60=True,
        planned_new_videos=108, normal_videos=60, control_videos=48,
        paired16_ids_and_score_arithmetic_checked=True,
        failed_training_cannot_launch_evaluation=True, actual_benchmark_scores_generated=False,
        training_submitted=False)
    (HERE/'evaluation_flow_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__=='__main__':
    run()
