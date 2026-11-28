"""Freeze this checked IT9.2 candidate and its single-GPU task; no submission."""
import ast
import datetime
import json
from pathlib import Path
import shlex
import shutil

BASE = Path(__file__).resolve().parents[3]
HERE = BASE / 'experiments/physical_content_r20i9_2'


def main():
    now = datetime.datetime.now(datetime.timezone.utc)
    stamp = now.strftime('%Y%m%dT%H%M%SZ')
    label = 'fresh600_2400_blk96_' + stamp
    source = HERE / 'snapshots' / label
    submission = HERE / 'submissions' / label
    cfg = json.loads((HERE / 'configs/run.json').read_text())
    if cfg['submission_hold'] or cfg['status'] != 'ready_for_training':
        raise ValueError('The training entry has not been released')
    reports=('aligned_source_checks.json','state_model_checks.json','runtime_checks.json','process_checks.json')
    for report in reports:
        result = json.loads((HERE / 'reports' / report).read_text())
        if not result['status'].startswith('passed_'):
            raise ValueError('Necessary implementation check not passed: ' + report)
        if report in ('state_model_checks.json','runtime_checks.json') and (
                result.get('model_schema')!=cfg['version']
                or result.get('process_recipe')!=cfg['loss']['process']):
            raise ValueError('Do not reuse an older model or process recipe check: '+report)
    source.mkdir(parents=True)
    submission.mkdir(parents=True)
    for folder, recursive in ((BASE / 'physgen_native', True),
            (BASE / 'experiments/physical_content_r20i7', False),
            (BASE / 'experiments/physical_content_r20i7/physical_content', True),
            (HERE, False), (HERE / 'physical_content', True), (HERE / 'tests', True)):
        for path in (folder.rglob('*.py') if recursive else folder.glob('*.py')):
            ast.parse(path.read_text(), filename=str(path))
            target = source / path.relative_to(BASE)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    snapshot_root = source / HERE.relative_to(BASE)
    for path in (HERE / 'DESIGN.zh.txt', HERE / 'preparation/expanded_prompt_corrections.json',
            HERE / 'preparation/original_wisa_law2400.json',
            HERE / 'reports/final_design_decisions_v6.json',
            *[HERE / 'reports' / name for name in
              reports]):
        target = snapshot_root / path.relative_to(HERE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    cfg['paths']['run_dir'] = str(HERE / 'runs' / label)
    cfg['paths']['wisa_physical_annotations'] = str(snapshot_root / 'preparation/original_wisa_law2400.json')
    full_report = HERE / 'reports' / ('full_size_' + stamp + '.json')
    cfg['validation']['required_full_size_report'] = str(full_report)
    cfg['validation']['small_actual_session_reports'] = [str(snapshot_root / 'reports' / name)
        for name in reports]
    config = snapshot_root / 'configs/run.json'
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n')
    old_yaml = BASE / 'experiments/physical_content_r20i9/submissions/fresh400_A_1600_blk96_20261126T112333Z/job.yaml'
    job = json.loads(old_yaml.read_text())
    job['name'] = '48h-R20IT9.2-2400-bs4-200plus400-original-40-60-eight16'
    job['description'] = ('Complete reasoning and law condition each same-layer Wan hidden update. '
        'Physical content reads the current input patches and their observed history. '
        'Two discarded full-size updates precede fresh training on all 2400 existing clips. '
        'Original-caption40 requires PC>=3.9, SA>=3.25, Joint>=13 and video review. '
        'Generation and scoring use only original captions for 40/60 and eight paired16 controls. '
        'Estimated 48 hours after allocation of one RTX6000 Blackwell with at least 90 GiB.')
    job['entrypoint'] = shlex.join(['bash', str(BASE / 'tools/runtime_python.sh'),
        str(snapshot_root / 'run_candidate.py'), '--config', str(config)])
    job['checkpoint_storage']['storage_path'] = str((submission / 'determined').relative_to('/home/liuzhirui'))
    yaml = submission / 'job.yaml'
    yaml.write_text(json.dumps(job, ensure_ascii=False, indent=2) + '\n')
    empty = submission / 'empty_context'
    empty.mkdir()
    record = dict(version='R20IT9.2', status='frozen_ready_for_submission',
        source=str(source), config=str(config), yaml=str(yaml), empty_context=str(empty),
        run_dir=cfg['paths']['run_dir'], required_full_size_report=str(full_report),
        created_utc=now.isoformat(), estimated_total_runtime_hours=48,
        estimate_excludes_queue=True, user_authorized=True, submitted=False,
        formal_training_started=False, full_size_check_passed=False,
        actual_GPU_policy='one RTX6000 Blackwell >=90GiB; reject H100 before loading',
        original_samples=2400, effective_batch=4, updates=[200, 400], all600=False,
        method='history_conditioned_pre_attention_physical_hidden', core_modules=4,
        prompt_variants=['original'], primary_prompt_variant='original',new_model_videos=188,
        supersedes_candidate=72304,
        retired_candidate_not_resumed=72267,DeepSeek_paused_by_user=True,
        new_dataset_downloads=False, independent_state_rollout=False)
    for path in (submission / 'submission.json', HERE / 'submissions/latest_formal.json'):
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
