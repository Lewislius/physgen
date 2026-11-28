"""Release the existing fresh400 plan only after its real full-size check."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--allow-idle-h100-drain',action='store_true')
    args = parser.parse_args()
    record = json.loads(args.prepared.read_text())
    if record.get('experiment_id') is not None:
        raise ValueError('The formal plan has already been submitted')
    cfg_path = Path(record['config'])
    cfg = json.loads(cfg_path.read_text())
    report = json.loads(Path(record['required_full_size_report']).read_text())
    gpu = ''.join(c for c in report['gpu'].upper() if c.isalnum())
    if (report['status'] != 'full_source_private_FFN_integration_passed'
            or report['schema'] != cfg['version'] or report['initial_native_max_error'] != 0
            or report['actual_optimizer_updates'] != 3 or report['weights_retained']
            or not report['actual_two_step_CFG_executed']
            or report['latent_shape'] != [1,48,21,30,52]
            or 'BLACKWELL' not in gpu or '6000' not in gpu):
        raise ValueError('The actual full-size evidence differs from this formal plan')
    if (cfg['train']['max_updates'],cfg['train']['unique_samples'],
            cfg['train']['gradient_accumulation'],cfg['train']['phase_boundary']) != (400,1600,4,200):
        raise ValueError('Preserve the authorized training budget')
    now = datetime.now(timezone.utc)
    run = HERE/'runs'/('fresh400_source_caption_1600_blk96_'+now.strftime('%Y%m%dT%H%M%SZ'))
    if run.exists():
        raise FileExistsError('Do not overwrite a run')
    cfg.update(status='ready_for_training',submission_hold=False)
    cfg['paths']['run_dir'] = str(run)
    cfg_path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')
    # The whole-task estimate includes all124 videos and their original scorer,
    # not merely training. Later real throughput may revise only the UI name.
    step_seconds = statistics.median(row['seconds'] for row in report['updates'][1:])
    total_seconds = 1.2*400*step_seconds+1.1*124*230+1800
    eta = datetime.fromtimestamp(math.ceil((now+timedelta(seconds=total_seconds)).timestamp()/1800)*1800,
                                 tz=timezone.utc)
    spec = json.loads(Path(record['yaml']).read_text())
    spec['name'] = ('ETA_'+eta.strftime('%Y%m%dT%H%MZ')+
        '__R20IT8-source-captionQK-fresh400-1600-bs4-200plus200-40-60-controls16')
    spec['description'] = 'Fresh official Wan2.2, original1600/batch4/400,40/60/four16. Exact v4 real Blackwell integration passed; check weights not reused. ALL600 deferred.'
    Path(record['yaml']).write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n')
    check = json.loads((HERE/'submissions/latest_check.json').read_text())
    record.update(status='ready_for_submission',name=spec['name'],run_dir=str(run),
        full_size_check_experiment=check['experiment_id'],full_size_check_passed=True,
        eta=dict(estimated_utc=eta.isoformat(),measured_step_seconds=step_seconds,
                 declared_normal_and_control_videos=124,includes_generation_and_scoring=True))
    args.prepared.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    Path(record['yaml']).with_name('submission.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    command = [sys.executable,str(HERE/'tools/submit_prepared.py'),'--prepared',str(args.prepared)]
    if args.allow_idle_h100_drain:
        command.append('--allow-idle-h100-drain')
    subprocess.run(command,check=True)
    submitted = json.loads(args.prepared.read_text())
    (HERE/'submissions/latest_formal.json').write_text(json.dumps(submitted,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(experiment_id=submitted['experiment_id'],name=submitted['name'],
                         run_dir=submitted['run_dir'],formal_training_submitted=True)))


if __name__ == '__main__':
    main()
