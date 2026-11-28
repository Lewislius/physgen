"""Freeze the two user-authorized IT9 sources/configs; never creates a job."""
from pathlib import Path
import ast
import datetime
import json
import shutil

BASE=Path(__file__).resolve().parents[3]
ROOT=BASE/'experiments/physical_content_r20i9'


def main():
    now=datetime.datetime.now(datetime.timezone.utc)
    stamp=now.strftime('%Y%m%dT%H%M%SZ')
    template_record=json.loads((ROOT/'submissions/latest_preparation.json').read_text())
    template=json.loads(Path(template_record['yaml']).read_text())
    for folder in [ROOT,ROOT/'physical_content',ROOT/'tests']:
        for path in folder.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    records=[]
    for variant,config_name,eta in [
            ('A','candidate400_1600.json','20261127T0500Z'),
            ('B','candidate400_1600_no_phys_law.json','20261127T0000Z')]:
        label=f'fresh400_{variant}_1600_blk96_{stamp}'
        snapshot=ROOT/'snapshots'/label;submission=ROOT/'submissions'/label
        snapshot.mkdir(parents=True);submission.mkdir(parents=True)
        for folder,recursive in [(BASE/'physgen_native',True),
                (BASE/'experiments/physical_content_r20i7',False),
                (BASE/'experiments/physical_content_r20i7/physical_content',True),
                (ROOT,False),(ROOT/'physical_content',True),(ROOT/'tests',True)]:
            for path in (folder.rglob('*.py') if recursive else folder.glob('*.py')):
                target=snapshot/path.relative_to(BASE);target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(path,target)
        cfg=json.loads((ROOT/'configs'/config_name).read_text())
        cfg.update(status='ready_for_training',submission_hold=False)
        cfg['paths']['run_dir']=str(ROOT/'runs'/label)
        prepare=snapshot/'experiments/physical_content_r20i9/preparation';prepare.mkdir(parents=True)
        shutil.copy2(ROOT/'preparation/expanded_prompt_corrections.json',prepare/'expanded_prompt_corrections.json')
        if variant=='A':
            for key,name in [('wisa_physical_annotations','original_wisa_annotations1600.json'),
                             ('phys_law_revisions','phys_law_revisions5.json')]:
                shutil.copy2(ROOT/'preparation'/name,prepare/name);cfg['paths'][key]=str(prepare/name)
            shutil.copytree(ROOT/'preparation/inference_phys_law60_reviewed',prepare/'inference_phys_law60')
            cfg['paths']['inference_physical_knowledge']=str(prepare/'inference_phys_law60')
        report=ROOT/'reports'/f'full_size_{variant}_{stamp}.json'
        cfg['validation']={'required_full_size_report':str(report),'check_weights_reused':False,
            'same_source_full_size_required_before_training':True,
            'small_actual_session_reports':[str(ROOT/'reports/runtime_checks.json'),str(ROOT/'reports/no_phys_law_checks.json')]}
        config=snapshot/'experiments/physical_content_r20i9/configs/run.json';config.parent.mkdir(parents=True)
        config.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+'\n')
        job=json.loads(json.dumps(template))
        job['name']=f'ETA_{eta}__R20IT9-{variant}-fresh400-original1600-bs4-200plus200-'+('law-train-eval-on-off' if variant=='A' else 'no-phys-law')+'-40-60-16'
        job['entrypoint']='bash '+str(BASE/'tools/runtime_python.sh')+' '+str(snapshot/'experiments/physical_content_r20i9/run_candidate.py')+' --config '+str(config)
        job['checkpoint_storage']['storage_path']=str((submission/'determined').relative_to(Path('/home/liuzhirui')))
        yaml=submission/'job.yaml';yaml.write_text(json.dumps(job,ensure_ascii=False,indent=2)+'\n')
        empty=submission/'empty_context';empty.mkdir()
        record=dict(variant=variant,status='frozen_awaiting_final_CPU_and_submission',source=str(snapshot),
            config=str(config),yaml=str(yaml),empty_context=str(empty),master=template_record['master'],
            run_dir=cfg['paths']['run_dir'],required_full_size_report=str(report),created_utc=now.isoformat(),
            complete_task_eta_utc=eta,formal_training_submitted=False,
            GPU_policy='one actual RTX6000 Blackwell >=90GiB, reject H100 before model load',
            user_authorized=True,all600=False)
        for path in [ROOT/f'submissions/latest_formal_{variant}.json',submission/'submission.json']:
            path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        records.append(record)
    (ROOT/'submissions/two_variants.json').write_text(json.dumps(dict(status='staged',variants=records),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps([dict(variant=r['variant'],source=r['source'],config=r['config']) for r in records],ensure_ascii=False))


if __name__=='__main__':main()
