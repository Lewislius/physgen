"""One allocated RTX6000: generation followed by independent scoring."""
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, OUTPUT, save


def main():
    import torch
    from experiments.physical_content_r20i7.runtime import gpu_guard
    job = OUTPUT / 'jobs' / os.environ.get('DET_EXPERIMENT_ID', 'local')
    job.mkdir(parents=True, exist_ok=True)
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if count else 'none'
    capacity = torch.cuda.get_device_properties(0).total_memory if count else 0
    compact = ''.join(c for c in name.upper() if c.isalnum())
    accepted = count == 1 and capacity >= 90 * 2**30 and 'H100' not in compact and any(
        s in compact for s in ('RTXPRO6000BLACKWELL', 'RTX6000BLACKWELL'))
    hardware = dict(experiment_id=os.environ.get('DET_EXPERIMENT_ID'), device_count=count,
                    name=name, capacity_gib=capacity / 2**30, accepted=accepted)
    save(job / 'hardware.json', hardware)
    print(json.dumps(dict(hardware=hardware)), flush=True)
    if not accepted:
        raise SystemExit(86)
    gpu_guard()
    from experiments.physical_content_r20i7.evaluate_run import scoring_environment
    score_python, score_env = scoring_environment()
    for stage, command, env in (
        ('generation', [sys.executable, '-B', '-u', str(HERE / 'infer.py')], None),
        ('scoring', [score_python, '-I', '-B', '-u', str(HERE / 'evaluate.py')], score_env),
    ):
        save(job / 'status.json', dict(stage=stage, status='running'))
        print(json.dumps(dict(stage=stage, output=str(OUTPUT))), flush=True)
        with (job / (stage + '.log')).open('a') as log:
            subprocess.run(command, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    save(job / 'status.json', dict(status='completed', suite='all600', cases=600, hard_cases=180))


if __name__ == '__main__':
    main()
