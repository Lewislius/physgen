"""Freeze the redesigned candidate and an authorized training/evaluation job."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import shutil

BASE = Path(__file__).resolve().parents[3]
HERE = BASE/'experiments/physical_content_r20i12'


def main():
    registry = HERE/'submissions/latest_formal.json'
    if registry.exists():
        previous = json.loads(registry.read_text())
        if (previous.get('experiment_id') or previous.get('submitted')
                or previous.get('status') != 'withdrawn_before_submission_for_full_FP32_physical_FFN_contract'):
            raise FileExistsError('Preserve an existing staged or submitted IT12 candidate')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    label = 'fresh400_1600_joint_blk96_' + stamp
    cfg = json.loads((HERE/'configs/candidate.json').read_text())
    if cfg['submission_hold'] or cfg['status'] != 'ready_for_training':
        raise RuntimeError('Finalize the evidence-based IT12 design before staging a formal run')
    reports = ('physical_execution_prototype_check.json', 'model_prototype_check.json',
               'session_prototype_check.json', 'pipeline_integration_check.json',
               'preview_state_check.json', 'native_caption_plan_check.json')
    for name in reports:
        report = json.loads((HERE/'reports'/name).read_text())
        if not (report.get('status', '').startswith('passed_') or report.get('passed') is True):
            raise ValueError('A required integration check has not passed: '+name)
        if 'model_schema' in report and report['model_schema'] != cfg['version']:
            raise ValueError('A report belongs to another model')
    source, submission = HERE/'snapshots'/label, HERE/'submissions'/label
    source.mkdir(parents=True)
    submission.mkdir(parents=True)
    folders = [(BASE/'physgen_native', True)]
    for version in ('7', '9_2', '10', '11', '12'):
        parent = BASE/f'experiments/physical_content_r20i{version}'
        folders.extend(((parent, False), (parent/'physical_content', True)))
    folders.extend(((HERE/'tests', True), (BASE/'experiments/physical_content_r20i9_2/tests', True),
                    (BASE/'experiments/physical_content_r20i10/tests', True)))
    for directory, recursive in folders:
        for path in directory.rglob('*.py') if recursive else directory.glob('*.py'):
            ast.parse(path.read_text(), filename=str(path))
            target = source/path.relative_to(BASE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for relative in ('tools/run_recorded.py', 'tools/blk_devices.py', 'tools/blk_device_policy.json', 'tools/evaluate_videophy2.py'):
        target = source/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BASE/relative, target)
    snapshot_root = source/HERE.relative_to(BASE)
    for path in (HERE/'DESIGN.zh.txt', *[HERE/'reports'/name for name in reports]):
        target = snapshot_root/path.relative_to(HERE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    cfg.update(status='ready_for_training', submission_hold=False)
    cfg['paths']['run_dir'] = str(HERE/'runs'/label)
    full_report = HERE/'reports'/f'full_size_{stamp}.json'
    cfg['validation'] = dict(required_full_size_report=str(full_report),
        check_weights_reused=False, actual_full_size_before_formal_training=True,
        small_reports=[str(snapshot_root/'reports'/name) for name in reports],
        initial_RGB_review_release=str(submission/'initial_RGB_review_release.json'))
    config = snapshot_root/'configs/candidate.json'
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2)+'\n')
    template = BASE/'experiments/physical_content_r20i9_2/submissions/retry600_2400_blk96_20261127T142514Z/job.yaml'
    job = json.loads(template.read_text())
    job['name'] = '20h-R20IT12-scene-physical-1600-bs4-400-original40-60-5x16'
    job['description'] = ('Official-fresh Wan2.2; complete reasoning-only physical processing. '
        'Scene-grounded visual FFN changes before corresponding native attention; no raw read-to-H shortcut. '
        'Existing1600/batch4/200+200/save100, native-caption partial conditioning. '
        'Initial RGB review and two discarded full-size updates precede fresh training. '
        'Live25/100 previews, final original40+20/60 and five16 controls. '
        'Blackwell only, H100/recorded interrupted UUID rejected before model loading. '
        'Estimated20h after allocation, excluding queue; no quality or metric guarantee.')
    job['entrypoint'] = shlex.join(['bash', str(BASE/'tools/runtime_python.sh'),
        str(snapshot_root/'run_candidate.py'), '--config', str(config)])
    job['checkpoint_storage']['storage_path'] = str((submission/'determined').relative_to('/home/liuzhirui'))
    yaml = submission/'job.yaml'
    yaml.write_text(json.dumps(job, ensure_ascii=False, indent=2)+'\n')
    empty = submission/'empty_context'
    empty.mkdir()
    record = dict(version='R20IT12', model_schema=cfg['version'], status='frozen_ready_for_submission',
        source=str(source), config=str(config), yaml=str(yaml), empty_context=str(empty),
        run_dir=cfg['paths']['run_dir'], required_full_size_report=str(full_report),
        created_utc=datetime.now(timezone.utc).isoformat(), user_authorized=True,
        automatic_resume_authorized=True, submitted=False, formal_training_started=False,
        previous_experiment_weights_reused=False, official_foundations_only=True,
        unique_clips=1600, effective_batch=4, updates=400, phase_boundary=200, checkpoint_every=100,
        expected_runtime_hours=20, estimate_excludes_queue=True, prompt_variant='original',
        new_normal_videos=60, paired_control_videos=80, all600=False,
        excluded_gpu_uuid='GPU-35f25538-cb19-c131-ca13-20b8a97ff177',
        initial_RGB_review_required_before_fresh_training=True,
        live_preview_updates=[25,100],
        goal_achieved=False, physical_quality_gain_proven=False)
    registry = HERE/'submissions/latest_formal.json'
    if registry.exists():
        shutil.copy2(registry, submission/'previous_registry.json')
    for path in (submission/'submission.json', registry):
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
