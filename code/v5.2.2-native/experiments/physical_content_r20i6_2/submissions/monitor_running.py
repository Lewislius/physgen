import json,subprocess,math
from pathlib import Path
from datetime import datetime,timezone,timedelta
from concurrent.futures import ThreadPoolExecutor
base=Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments')
jobs=[(71279,'physical_content_r20i6_2','r20it6_2_source_execution400')]
def readjob(job):
 eid,exp,tag=job;p=base/exp;run=p/'runs'/tag
 r=subprocess.run(['/home/liuzhirui/.local/bin/det','-m','http://10.130.130.5:4096','experiment','describe',str(eid),'--json'],capture_output=True,text=True,timeout=45)
 if r.returncode:return {'id':eid,'poll_error':r.stderr[-500:]}
 d=json.loads(r.stdout);d=d[0] if isinstance(d,list) else d;e=d.get('experiment',d)
 out={k:e.get(k) for k in ('id','state','trialIds','endTime')}
 f=run/'status.json';out['training']=json.loads(f.read_text()) if f.exists() else None
 f=run/'train.jsonl'
 if f.exists():
  lines=f.read_text().splitlines();start=json.loads(lines[0]);out['gpu']=start.get('gpu');latest=[]
  for s in lines[-16:]:
   try:latest.append(json.loads(s))
   except json.JSONDecodeError:pass
  out['latest_log_time']=max((x.get('time',0) for x in latest),default=0)
  out['nonfinite_recent']=[(x.get('update'),k) for x in latest for k,v in x.items() if isinstance(v,float) and not math.isfinite(v)]
 out['evaluation']={}
 for suite in ['videophy40','videophy60','controls/off','controls/reasoning_swapped','controls/semantic_off','controls/temporal_off','controls/local_off']:
  q=run/'evaluation'/suite
  if q.exists():
   entry={'videos':len(list(q.glob('cases/*/planned.mp4')))}
   for s in ('scores.json','summary.json'):
    f=q/s
    if f.exists():
     sd=json.loads(f.read_text());entry[s]={k:v for k,v in sd.items() if k in ('summary','count','n','mean_sa','mean_pc','joint','sa','pc','sa_mean','pc_mean','joint_count','joint_pass_rate','sa_pass_rate','pc_pass_rate')}
   out['evaluation'][suite]=entry
 out['latest_stage_logs']=[str(x.relative_to(run)) for x in sorted((run/'jobs').rglob('*.log'),key=lambda x:x.stat().st_mtime)[-2:]]
 now=datetime.now(timezone.utc);out['checked_utc']=now.isoformat()
 c=p/'CONTINUATION.json';ct=json.loads(c.read_text()) if c.exists() else {};ct.pop('pending_monitor_cell',None);ct.pop('pending_monitor_at',None);ct.update({'last_live_state':e.get('state'),'last_checked_utc':now.isoformat(),'last_training_status':out['training'],'last_evaluation':out['evaluation'],'next_check_utc':(now+timedelta(minutes=30)).isoformat()});c.write_text(json.dumps(ct,ensure_ascii=False,indent=2)+'\n')
 (p/'reports/live_monitor.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
 return out
with ThreadPoolExecutor(max_workers=2) as pool:
 for o in pool.map(readjob,jobs):print(json.dumps(o,ensure_ascii=False))

p=base/'physical_content_r20i6_2'
f=p/'submissions/parallel_controls_plan.json'
if f.exists():
 plan=json.loads(f.read_text())
 if plan.get('status') not in ('completed','failed','canceled_handoff'):
  eid=plan['experiment_id']
  r=subprocess.run(['/home/liuzhirui/.local/bin/det','-m','http://10.130.130.5:4096','experiment','describe',str(eid),'--json'],capture_output=True,text=True,timeout=45)
  if r.returncode:print(json.dumps({'parallel_experiment':eid,'poll_error':r.stderr[-500:]}))
  else:
   obj=json.loads(r.stdout);obj=obj[0] if isinstance(obj,list) else obj;e=obj.get('experiment',obj)
   out={k:e.get(k) for k in ('id','state','trialIds','endTime')};out['kind']='parallel_existing_controls'
   root=p/'runs/r20it6_2_source_execution400/parallel_controls'/str(eid)
   out['modes']={}
   for mode in plan['modes']:
    d=root/mode;v={'videos':len(list(d.glob('cases/*/planned.mp4')))}
    if (d/'scores.json').exists():v['summary']=json.loads((d/'scores.json').read_text())['summary']
    dest=p/'runs/r20it6_2_source_execution400/evaluation/controls'/mode
    v['published']=dest.is_symlink() and dest.resolve()==d.resolve();out['modes'][mode]=v
   if (root/'runtime.json').exists():out['gpu']=json.loads((root/'runtime.json').read_text())['gpu']
   out['checked_utc']=datetime.now(timezone.utc).isoformat()
   (p/'reports/live_monitor_parallel.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
   if e.get('state') in ('STATE_COMPLETED','STATE_ERROR','STATE_CANCELED'):
    plan['status']='completed' if e['state']=='STATE_COMPLETED' else 'failed';plan['terminal_state']=e['state'];f.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
   print(json.dumps(out,ensure_ascii=False))

