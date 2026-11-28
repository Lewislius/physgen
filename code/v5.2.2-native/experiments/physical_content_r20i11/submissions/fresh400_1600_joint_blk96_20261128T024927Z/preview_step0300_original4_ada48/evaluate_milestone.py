"""Generate and officially score the user-requested saved300 four-case preview."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    registered = json.loads(Path(plan['training_registry']).read_text())
    if (plan['source'] != registered['source'] or plan['run_dir'] != registered['run_dir']
            or plan['cases'] != ['VP004', 'VP008', 'VP016', 'VP034']
            or plan['official_scoring'] is not True):
        raise ValueError('Use the declared same-run300 original4 evaluation')
    checkpoint = Path(plan['checkpoint'])
    if checkpoint != Path(plan['run_dir'])/'step0300.pt' or not checkpoint.is_file():
        raise ValueError('Use the complete saved300 milestone')
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Use one allocated48GB evaluation GPU')
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory/2**30 < 44 or 'H100' in gpu.name.upper():
        raise RuntimeError('The actual evaluation GPU is not48GB class')
    output = Path(plan['output'])
    output.mkdir(parents=True, exist_ok=True)
    status = output/'preview_status.json'
    identity = dict(checkpoint=str(checkpoint), cases=plan['cases'], actual_gpu=gpu.name,
        actual_gpu_uuid=str(gpu.uuid), training_modified=False, checkpoint_selection=False,
        scope='User-requested300-step original4 check, not complete40/60 evaluation',
        quality_reviewed=False, goal_achieved=False)
    write(status, dict(identity, status='generating', utc=datetime.now(timezone.utc).isoformat()))
    source = Path(plan['source'])
    subprocess.run([sys.executable, '-B', '-u',
        str(source/'experiments/physical_content_r20i11/infer.py'),
        '--checkpoint', str(checkpoint), '--output', str(output), '--suite', 'videophy40',
        '--mode', 'normal', '--cases', *plan['cases']], cwd=source, check=True)
    comparison = output/'comparison_with_native'
    subprocess.run([sys.executable, '-B', plan['contact_sheet_script'],
        '--evaluation', str(output), '--output', str(comparison), '--ids', *plan['cases'],
        '--generated-label', 'IT11 step300 normal', '--skip-native',
        '--reference', 'Official Wan2.2 original prompt', plan['native_original_reference'],
        '--frames', '0', '16', '32', '48', '64', '80', '--width', '416', '--columns', '3'],
        check=True)
    write(status, dict(identity, status='scoring', comparison_directory=str(comparison),
                       utc=datetime.now(timezone.utc).isoformat()))
    # Generation runs in its own process and releases all model memory before
    # loading the unchanged official evaluator in another process.
    subprocess.run([sys.executable, '-B', '-u',
        str(source/'experiments/physical_content_r20i11/evaluate.py'), str(output)],
        cwd=source, check=True)
    scores = json.loads((output/'scores.json').read_text())
    if [row['id'] for row in scores['cases']] != plan['cases']:
        raise ValueError('All four declared cases must be scored, in order')
    write(status, dict(identity, status='scored_pending_actual_visual_review',
        official_scores_computed=True, summary=scores['summary'],
        comparison_directory=str(comparison), utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
