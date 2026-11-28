"""Use the frozen production sampler for two actual milestone videos.

This is visual inspection material, not a metric sweep, training target, or
automatic quality decision. It never changes the running training process.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys


def write(path, record):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    registry = json.loads(Path(plan['training_registry']).read_text())
    if (registry['run_dir'] != plan['run_dir'] or registry['source'] != plan['source']
            or registry.get('stopped_by_user')
            or registry.get('status') in ('canceled', 'stopped_by_user',
                                         'stopped_by_explicit_user_instruction')):
        raise RuntimeError('The authorized training run changed or was stopped')
    if plan['cases'] != ['VP004', 'VP008']:
        raise ValueError('Only the preselected ruler and trampoline visual checks are declared')
    checkpoint = Path(plan['checkpoint'])
    if checkpoint != Path(plan['run_dir']) / 'step0100.pt' or not checkpoint.is_file():
        raise ValueError('Preview only the saved100-update milestone of this run')
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Use one allocated48GB evaluation card')
    gpu = torch.cuda.get_device_properties(0)
    if gpu.total_memory / 2**30 < 44 or 'H100' in gpu.name.upper():
        raise RuntimeError('The allocated evaluation GPU is smaller than48GB class')
    output = Path(plan['output'])
    output.mkdir(parents=True, exist_ok=True)
    status = output / 'preview_status.json'
    write(status, dict(status='generating', checkpoint=str(checkpoint),
                       actual_gpu=gpu.name, actual_gpu_uuid=str(gpu.uuid),
                       utc=datetime.now(timezone.utc).isoformat(), quality_reviewed=False))
    source = Path(plan['source'])
    command = [sys.executable, '-B', '-u',
               str(source / 'experiments/physical_content_r20i11/infer.py'),
               '--checkpoint', str(checkpoint), '--output', str(output),
               '--suite', 'videophy40', '--mode', 'normal', '--cases', *plan['cases']]
    subprocess.run(command, cwd=source, check=True)
    comparison = output / 'comparison_with_native'
    subprocess.run([
        sys.executable, '-B', str(plan['contact_sheet_script']),
        '--evaluation', str(output), '--output', str(comparison),
        '--ids', *plan['cases'], '--generated-label', 'IT11 step100 normal',
        '--skip-native', '--reference', 'Official Wan2.2 original prompt',
        str(plan['native_original_reference']),
        '--frames', '0', '16', '32', '48', '64', '80',
        '--width', '416', '--columns', '6',
    ], check=True)
    write(status, dict(status='generated_pending_actual_visual_review',
                       checkpoint=str(checkpoint), cases=plan['cases'],
                       comparison_directory=str(comparison),
                       actual_gpu=gpu.name, utc=datetime.now(timezone.utc).isoformat(),
                       training_modified=False, official_scores_computed=False,
                       quality_reviewed=False, goal_achieved=False))


if __name__ == '__main__':
    main()
