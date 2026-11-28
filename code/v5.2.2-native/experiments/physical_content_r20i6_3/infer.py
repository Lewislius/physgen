"""IT6.3 generation on immutable existing protocols. No job is submitted here."""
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
from physical_content.model import PhysicalModel
from sampling import sample
from runtime import gpu_guard

MODES=('normal','off','reasoning_swapped','local_features_off','content_context_off',
       'routing_off','execution_off','context_read_off','schedule_off','detail_off')


def save_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial.json')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    tmp.replace(path)


def write_video(frames,path,fps):
    import imageio.v2 as imageio
    path=Path(path);temporary=path.with_suffix('.partial.mp4')
    try:
        with imageio.get_writer(str(temporary),fps=fps,codec='libx264',pixelformat='yuv420p',
                macro_block_size=None,ffmpeg_params=['-crf','18','-profile:v','baseline']) as stream:
            for frame in frames:stream.append_data(frame)
        temporary.replace(path)
    finally:temporary.unlink(missing_ok=True)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--suite',choices=('videophy40','videophy60','all600'),required=True)
    p.add_argument('--cases',nargs='+')
    p.add_argument('--mode',choices=MODES,default='normal')
    p.add_argument('--describe',action='store_true')
    args=p.parse_args()
    reference,cases=protocol(args.suite,args.cases)
    if args.describe:
        print(json.dumps(dict(suite=args.suite,cases=len(cases),mode=args.mode,
            fps=16 if args.suite=='all600' else 24,checkpoint=str(args.checkpoint),submitted=False)))
        return
    gpu_guard()
    torch.set_num_threads(4)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    cfg=saved['config']
    if saved['update']!=400 or cfg['task']!='t2v':
        raise ValueError('Use the declared final400 T2V checkpoint')
    model=PhysicalModel(cfg)
    model.restore_weights(saved)
    del saved
    model.eval().requires_grad_(False)
    from physgen_native.decoder import VideoDecoder
    decoder=VideoDecoder(cfg).eval()
    policy=dict(cfg['inference'],fps=16 if args.suite=='all600' else 24)
    if policy['sampler']!='shifted_euler':
        raise ValueError('This inference entry implements shifted Euler only')
    expected=reference['sampling']
    for key,other in (('steps','steps'),('shift','shift'),('cfg','guidance')):
        if policy[key]!=expected[other]:raise ValueError('Sampling differs from comparison protocol')
    if (policy['num_frames'],policy['height'],policy['width'])!=(81,480,832):
        raise ValueError('Video dimensions differ from comparison protocol')
    if args.mode=='reasoning_swapped' and len(cases)<2:
        raise ValueError('A source swap requires at least two cases')
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    fps=16 if args.suite=='all600' else 24
    plan=dict(cases=cases,suite=args.suite,checkpoint=str(args.checkpoint.resolve()),
        source_checkpoint=str(args.checkpoint.resolve()),
        checkpoint_step=400,revision=cfg['version'],mode=args.mode,task='t2v',
        scope='IT6.3 request-only T2V; original fixed prompt/noise and two-arm CFG5',fps=fps,
        training_source=cfg['train']['sample_sequence'],sampling=policy,
        evaluation=copy.deepcopy(reference['evaluation']),
        model=dict(name='R20IT6.3',base_checkpoint=cfg['paths']['wan_checkpoint'],
                   source=str(Path(__file__).resolve().parent),task='t2v'),
        source_protocol='IT2 ProPhy600' if args.suite=='all600' else 'historical fixed40/60',
        noise_policy='existing persisted per-case FP32 noise',
        conditioning='complete request-only reasoning; no images or future conditions')
    if args.suite=='all600':plan['evaluation']['joint_threshold']=4
    manifest=output/'manifest.json'
    if manifest.exists() and read(manifest)!=plan:
        raise ValueError('Output directory already belongs to a different protocol')
    save_json(manifest,plan)
    for index,case in enumerate(cases):
        folder=output/'cases'/case['id'];folder.mkdir(parents=True,exist_ok=True)
        path=folder/'planned.mp4'
        metadata=path.with_suffix('.json')
        donor=cases[(index+1)%len(cases)] if args.mode=='reasoning_swapped' else None
        identity=dict(checkpoint=str(args.checkpoint.resolve()),revision=cfg['version'],
            case=case['id'],caption=case['caption'],mode=args.mode,sampling=policy,fps=fps,
            donor=donor['id'] if donor else None)
        if path.is_file() and metadata.is_file():
            prior=read(metadata)
            if any(prior.get(k)!=v for k,v in identity.items()):raise ValueError('Video provenance differs')
            continue
        begin=time.monotonic()
        inputs=load_case(case,cfg,reference,args.suite)
        if donor:
            other=load_case(donor,cfg,reference,args.suite)
            replacement=dict(other['evidence'])
            # Swap all reasoning words/native encodings together; keep the
            # original request and original unconditional arm unchanged.
            for key in ('request_words','request_word_strings'):
                replacement[key]=inputs['evidence'][key]
            inputs['evidence']=replacement
            del other
        def progress(step):
            print(json.dumps(dict(kind='sampling',case=case['id'],step=step)),flush=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            latent=sample(model,inputs['noise'],inputs['evidence'],inputs['null_evidence'],
                inputs['text'],inputs['null_text'],policy,
                mode='normal' if donor else args.mode,progress=progress)
            frames=decoder(latent)
        rgb=((frames.permute(0,2,3,1).clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
        write_video(rgb,path,fps)
        save_json(metadata,dict(**identity,seed=inputs['seed'],seconds=time.monotonic()-begin))
        print(json.dumps(dict(kind='video_complete',case=case['id'],seconds=time.monotonic()-begin)),flush=True)
        del inputs,latent,frames,rgb
    save_json(output/'generation_status.json',dict(status='completed',cases=len(cases),
        suite=args.suite,checkpoint=str(args.checkpoint.resolve()),mode=args.mode))


if __name__=='__main__':main()
