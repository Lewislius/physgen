"""Generate/score the required matched native reference on one spare RTX."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from runtime import gpu_guard
from evaluate import aggregate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--suite',choices=('videophy60','all600'),default='videophy60')
    args=p.parse_args();gpu_guard()
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'generation.log').open('a') as stream:
        subprocess.run([sys.executable,'-I','-B','-u',str(ROOT/'generate_native.py'),
            '--config',str(args.config),'--output',str(args.output),'--suite',args.suite],
            stdout=stream,stderr=subprocess.STDOUT,check=True)
    env=os.environ.copy()
    for key in tuple(env):
        if key.startswith(('PYTHON','CONDA')) or key=='VIRTUAL_ENV':env.pop(key)
    prefix='/home/liuzhirui/miniconda3/envs/physvid'
    for key in ('PATH','LD_LIBRARY_PATH'):
        env[key]=':'.join(x for x in env.get(key,'').split(':') if x and '/envs/' not in x)
    env['PATH']=prefix+'/bin:'+env['PATH'];env['CONDA_PREFIX']=prefix
    with (args.output/'scoring.log').open('a') as stream:
        subprocess.run([prefix+'/bin/python','-I','-B','-u',str(ROOT/'evaluate.py'),str(args.output)],
            env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    if args.suite=='videophy60':
        scores=json.loads((args.output/'scores.json').read_text())
        forty=[r for r in scores['cases'] if int(r['id'][2:])<=40]
        if len(forty)!=40:raise ValueError('Fixed40 reference is incomplete')
        (args.output/'fixed40_scores.json').write_text(json.dumps(dict(summary=aggregate(forty),
            cases=forty,source=str(args.output/'scores.json'),checkpoint=scores['checkpoint']),indent=2))
    print(json.dumps(dict(status='completed',suite=args.suite,output=str(args.output))),flush=True)


if __name__=='__main__':main()
