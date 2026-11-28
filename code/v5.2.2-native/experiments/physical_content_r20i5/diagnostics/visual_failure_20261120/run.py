"""User-authorized AMP48 IT5 visual-failure controls; frozen production inference."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
SOURCE = WORK / 'snapshots/20261120T060628Z'
CHECKPOINT = WORK / 'runs/r20it5_process400/step0400.pt'
MAIN = WORK / 'inference_outputs/r20it5_process400/step0400_seed42/videophy40'
OUTPUT = HERE / 'outputs'
CASES = ['VP001', 'VP005', 'VP008', 'VP009', 'VP012', 'VP016']
MODES = ['no_c', 'value_off', 'process_off', 'text_frozen']


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def amp_guard(directory):
    import torch
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if count else 'NONE'
    # The existing amp-48g pool also contains A100 40GB. Both support this
    # inference-only job; neither is an H100 and no training is dispatched.
    accepted = count == 1 and any(s in name for s in ('RTX A6000', 'A100')) and 'H100' not in name
    record = dict(kind='gpu_policy', actual=name, visible_count=count,
                  accepted=accepted, resource_pool='amp-48g',
                  experiment_id=os.environ.get('DET_EXPERIMENT_ID'),
                  authorization='User requested separate amp-48G comparisons')
    save(Path(directory) / 'gpu.json', record)
    print(json.dumps(record), flush=True)
    if not accepted:
        raise SystemExit('This diagnostic requires one amp-48g A6000/A100')
    return record


def normal_subset():
    manifest = json.loads((MAIN / 'manifest.json').read_text())
    manifest['cases'] = [c for c in manifest['cases'] if c['id'] in CASES]
    if len(manifest['cases']) != len(CASES):
        raise ValueError('Incomplete matched-case list')
    manifest['diagnostic_selection'] = 'Six documented visual failures; not a benchmark estimate'
    folder = OUTPUT / 'normal/videophy40'
    for case in CASES:
        target = folder / 'cases' / case
        target.mkdir(parents=True, exist_ok=True)
        for name in ('planned.mp4', 'planned.json'):
            origin = MAIN / 'cases' / case / name
            if not origin.is_file():
                raise FileNotFoundError(origin)
            link = target / name
            if not link.exists():
                link.symlink_to(origin)
            elif link.resolve() != origin.resolve():
                raise ValueError('Normal baseline changed')
    save(folder / 'manifest.json', manifest)
    return folder


def generate():
    # Only the hardware admission function differs. Model construction, exact
    # checkpoint loading, controls, latent noise, sampler and VAE are the frozen
    # production entrypoint. Do not modify the running RTX snapshot.
    sys.path.insert(0, str(SOURCE))
    import infer
    infer.gpu_guard = amp_guard
    infer.main(['--checkpoint', str(CHECKPOINT), '--output', str(OUTPUT),
                '--suite', 'videophy40', '--cases', *CASES, '--controls', *MODES])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generate', action='store_true')
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    plan = dict(source=str(SOURCE), checkpoint=str(CHECKPOINT), cases=CASES,
                controls=MODES, new_videos=len(CASES)*len(MODES),
                normal_source=str(MAIN), output=str(OUTPUT),
                resource_pool='amp-48g', slots=1, retraining=False,
                hardware_note='normal RTX6000; controls AMP GPU logged in runtime/gpu.json; same cached initial noise',
                scope='Causal visual-failure diagnosis, not fixed40/full60 benchmark')
    if args.describe:
        print(json.dumps(plan, ensure_ascii=False, indent=2)); return
    if args.generate:
        generate(); return
    save(HERE / 'plan.json', plan)
    amp_guard(HERE / 'runtime')
    baseline = normal_subset()
    save(HERE / 'status.json', dict(stage='generation', **plan))
    command = [sys.executable, '-I', '-B', '-u', str(Path(__file__).resolve()), '--generate']
    with (HERE / 'generation.log').open('a') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    # Generation runs in a child so its CUDA model is released before scoring.
    sys.path.insert(0, str(SOURCE))
    from pipeline import evaluator_environment
    folders = [baseline] + [OUTPUT / 'controls' / m / 'videophy40' for m in MODES]
    save(HERE / 'status.json', dict(stage='scoring', **plan))
    command = ['/home/liuzhirui/miniconda3/envs/physvid/bin/python', '-I', '-B', '-u',
               str(WORK.parents[1] / 'tools/evaluate_videophy2.py'), *map(str, folders)]
    with (HERE / 'scoring.log').open('a') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                       env=evaluator_environment(), check=True)
    scores = {name: json.loads((folder / 'scores.json').read_text())
              for name, folder in zip(['normal', *MODES], folders)}
    save(HERE / 'scores.json', scores)
    save(HERE / 'status.json', dict(stage='completed', **plan))


if __name__ == '__main__':
    main()
