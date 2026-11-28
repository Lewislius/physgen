"""Matched original-Wan videos with exactly the candidate's inputs and sampler."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap
from evaluation_inputs import protocol,load_case,read
from infer import save_json,write_video
from native_baseline import NativeBaseline
from sampling import sample
from runtime import gpu_guard


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--suite',choices=('videophy40','videophy60','all600'),required=True)
    p.add_argument('--cases',nargs='+')
    args=p.parse_args();cfg=read(args.config);reference,cases=protocol(args.suite,args.cases)
    gpu=gpu_guard();torch.set_num_threads(4);torch.manual_seed(42)
    model=NativeBaseline(cfg).eval()
    from physgen_native.decoder import VideoDecoder
    decoder=VideoDecoder(cfg).eval();policy=cfg['inference']
    expected=reference['sampling']
    if any(policy[k]!=expected[v] for k,v in (('steps','steps'),('shift','shift'),('cfg','guidance'))):
        raise ValueError('Native baseline sampler differs from the candidate protocol')
    fps=16 if args.suite=='all600' else 24
    plan=dict(cases=cases,suite=args.suite,mode='native',revision='official-wan22-matched-euler50',
        checkpoint=cfg['paths']['wan_checkpoint'],checkpoint_step=0,
        scope='Official Wan2.2-TI2V-5B T2V; matched cached text/empty negative/noise, Euler50 shift5 CFG5',
        sampling=policy,fps=fps,evaluation=copy.deepcopy(reference['evaluation']),
        model=dict(name='Wan2.2 official',task='t2v',project_weights=False,physical_branch=False),
        gpu=gpu)
    if args.suite=='all600':plan['evaluation']['joint_threshold']=4
    out=args.output;out.mkdir(parents=True,exist_ok=True);manifest=out/'manifest.json'
    if manifest.exists() and read(manifest)!=plan:raise ValueError('Baseline output provenance differs')
    save_json(manifest,plan)
    for case in cases:
        folder=out/'cases'/case['id'];folder.mkdir(parents=True,exist_ok=True)
        video=folder/'planned.mp4';meta=video.with_suffix('.json')
        identity=dict(checkpoint=plan['checkpoint'],revision=plan['revision'],case=case['id'],
                      caption=case['caption'],sampling=policy,fps=fps)
        if video.exists() and meta.exists():
            previous=read(meta)
            if any(previous.get(k)!=v for k,v in identity.items()):raise ValueError('Native video differs')
            continue
        begin=time.monotonic();inputs=load_case(case,cfg,reference,args.suite,with_reasoning=False)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            latent=sample(model,inputs['noise'],None,None,inputs['text'],inputs['null_text'],policy)
            frames=decoder(latent)
        rgb=((frames.permute(0,2,3,1).clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
        write_video(rgb,video,fps)
        save_json(meta,dict(**identity,seed=inputs['seed'],seconds=time.monotonic()-begin))
        print(json.dumps(dict(kind='native_video_complete',case=case['id'],seconds=time.monotonic()-begin)),flush=True)
        del inputs,latent,frames,rgb
    save_json(out/'generation_status.json',dict(status='completed',cases=len(cases),suite=args.suite))


if __name__=='__main__':main()
