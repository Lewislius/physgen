import json, os, pathlib, subprocess, sys
BASE=pathlib.Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
SOURCE=pathlib.Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments/physical_content_r20i6/snapshots/20261121T142902Z')
OUT=pathlib.Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments/physical_content_r20i6/runs/r20it6_source_local400/evaluation/all600')
CKPT='/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments/physical_content_r20i6/runs/r20it6_source_local400/step0400.pt'
OUT.mkdir(parents=True,exist_ok=True)
job=OUT/'jobs'/os.environ.get('DET_EXPERIMENT_ID','local')
job.mkdir(parents=True,exist_ok=True)
import torch
count=torch.cuda.device_count()
name=torch.cuda.get_device_name(0) if count else 'none'
normalized=''.join(c for c in name.upper() if c.isalnum())
hardware={'experiment_id':os.environ.get('DET_EXPERIMENT_ID'),'device_count':count,'name':name,'accepted':count==1 and ('RTXPRO6000' in normalized or 'RTX6000BLACKWELL' in normalized) and 'H100' not in normalized}
(job/'hardware.json').write_text(json.dumps(hardware,indent=2))
print(json.dumps({'hardware':hardware}),flush=True)
def stage(name,command,env=None):
    print(json.dumps({'stage':name,'output':str(OUT)}),flush=True)
    with (job/(name+'.log')).open('a') as log:
        subprocess.run(command,cwd=BASE,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
stage('generation',[sys.executable,'-B','-u',str(SOURCE/'infer.py'),'--checkpoint',CKPT,'--output',str(OUT),'--suite','all600','--mode','normal'])
env=os.environ.copy()
for key in tuple(env):
    if key.startswith(('PYTHON','CONDA')) or key=='VIRTUAL_ENV':env.pop(key)
prefix='/home/liuzhirui/miniconda3/envs/physvid'
for key in ('PATH','LD_LIBRARY_PATH'):
    env[key]=':'.join(p for p in env.get(key,'').split(':') if p and '/envs/' not in p)
env['PATH']=prefix+'/bin:'+env['PATH'];env['CONDA_PREFIX']=prefix
stage('scoring',[prefix+'/bin/python','-I','-B','-u',str(SOURCE/'evaluate.py'),str(OUT)],env)
(job/'status.json').write_text(json.dumps({'status':'completed','suite':'all600','hard_count':180,'checkpoint':CKPT}))
print(json.dumps({'status':'completed','scores':str(OUT/'scores.json')}),flush=True)
