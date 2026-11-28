"""One allocated RTX6000: generation followed by independent scoring."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HERE, OUTPUT, save


def check_hardware(job):
    import csv
    # NVML identifies the allocated UUID without creating a CUDA context.
    result = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,memory.total',
                             '--format=csv,noheader,nounits'], capture_output=True,
                            text=True, timeout=15, check=True)
    rows = list(csv.reader(result.stdout.strip().splitlines()))
    visible = set()
    for key in ('CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES'):
        visible.update(v.strip().lower().removeprefix('gpu-')
                       for v in os.environ.get(key, '').split(',') if 'GPU-' in v)
    if len(rows) > 1 and len(visible) == 1:
        rows = [row for row in rows if row[0].strip().lower().removeprefix('gpu-') in visible]
    count = len(rows)
    name = rows[0][1].strip() if count == 1 else 'ambiguous GPU allocation'
    capacity = float(rows[0][2].strip()) * 2**20 if count == 1 else 0
    uuid = rows[0][0].strip().lower().removeprefix('gpu-') if count == 1 else ''
    compact = ''.join(c for c in name.upper() if c.isalnum())
    accepted = count == 1 and capacity >= 90 * 2**30 and 'H100' not in compact and any(
        s in compact for s in ('RTXPRO6000BLACKWELL', 'RTX6000BLACKWELL'))
    reason = None if accepted else 'unsupported_gpu'
    if uuid == '35f25538-cb19-c131-ca13-20b8a97ff177':
        accepted, reason = False, 'excluded_unstable_gpu'
    hardware = dict(experiment_id=os.environ.get('DET_EXPERIMENT_ID'), device_count=count,
                    name=name, uuid=uuid, capacity_gib=capacity / 2**30,
                    accepted=accepted, rejection_reason=reason)
    save(job / 'hardware.json', hardware)
    print(json.dumps(dict(hardware=hardware)), flush=True)
    if not accepted:
        raise SystemExit(86)
    # The frozen inference/scoring entrypoints independently check CUDA device
    # count, product and capacity again before loading their models.


def diagnostics(pid):
    record = dict(time=time.time(), pid=pid)
    for key, path in (
        ('process', f'/proc/{pid}/status'),
        ('host_memory', '/proc/meminfo'),
        ('memory_current', '/sys/fs/cgroup/memory.current'),
        ('memory_peak', '/sys/fs/cgroup/memory.peak'),
        ('memory_max', '/sys/fs/cgroup/memory.max'),
        ('memory_events', '/sys/fs/cgroup/memory.events'),
        ('memory_stat', '/sys/fs/cgroup/memory.stat'),
        ('v1_memory_usage', '/sys/fs/cgroup/memory/memory.usage_in_bytes'),
        ('v1_memory_limit', '/sys/fs/cgroup/memory/memory.limit_in_bytes'),
        ('v1_memory_failcnt', '/sys/fs/cgroup/memory/memory.failcnt'),
    ):
        try:
            text = Path(path).read_text()
            if key == 'process':
                text = '\n'.join(line for line in text.splitlines() if line.startswith(('Vm', 'Rss', 'Threads:')))
            if key == 'host_memory':
                text = '\n'.join(line for line in text.splitlines() if line.startswith(('MemTotal:', 'MemAvailable:', 'SwapFree:')))
            record[key] = text.strip()
        except OSError:
            pass
    return record


def main():
    job = OUTPUT / 'jobs' / os.environ.get('DET_EXPERIMENT_ID', 'local')
    job.mkdir(parents=True, exist_ok=True)
    if '--check-gpu' in sys.argv:
        check_hardware(job)
        return
    # The probe exits before inference, releasing its CUDA context and memory.
    subprocess.run([sys.executable, '-B', '-u', str(HERE / 'run.py'), '--check-gpu'], check=True)
    from experiments.physical_content_r20i7.evaluate_run import scoring_environment
    score_python, score_env = scoring_environment()
    for stage, command, env in (
        ('generation', [sys.executable, '-B', '-u', str(HERE / 'infer.py')], None),
        ('scoring', [score_python, '-I', '-B', '-u', str(HERE / 'evaluate.py')], score_env),
    ):
        save(job / 'status.json', dict(stage=stage, status='running'))
        print(json.dumps(dict(stage=stage, output=str(OUTPUT))), flush=True)
        with (job / (stage + '.log')).open('a') as log:
            child = subprocess.Popen(command, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
            next_record = 0
            while True:
                result = child.poll()
                if time.monotonic() >= next_record or result is not None:
                    record = dict(diagnostics(child.pid), stage=stage, returncode=result)
                    with (job / 'resource_usage.jsonl').open('a') as stream:
                        stream.write(json.dumps(record) + '\n')
                    next_record = time.monotonic() + 30
                if result is not None:
                    break
                time.sleep(5)
            if result:
                save(job / 'status.json', dict(stage=stage, status='failed', returncode=result,
                                               diagnostics=str(job / 'resource_usage.jsonl')))
                raise subprocess.CalledProcessError(result, command)
    save(job / 'status.json', dict(status='completed', suite='all600', cases=600, hard_cases=180))


if __name__ == '__main__':
    main()
