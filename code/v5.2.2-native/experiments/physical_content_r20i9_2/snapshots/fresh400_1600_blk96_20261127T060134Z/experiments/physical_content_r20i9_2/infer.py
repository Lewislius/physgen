"""Unreleased same-protocol inference for a complete-source final checkpoint."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))

from experiments.physical_content_r20i9_2.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i9_2.physical_content.conditions import swap_reasoning
from experiments.physical_content_r20i9_2.sampling import sample
from experiments.physical_content_r20i9_2.evaluation_inputs import protocol, load_case, make_plan
from experiments.physical_content_r20i9_2.physical_content.state_model import StatePhysicalWan as SourcePhysicalWan
from experiments.physical_content_r20i7.infer import save_json, write_video
from experiments.physical_content_r20i7.runtime import gpu_guard

MODES = (*SourcePhysicalWan.modes,'native_reference')


def checkpoint_config(record):
    """Load the exact configuration saved by this entry's actual session."""
    cfg = record['model']['model_recipe']['runtime_configuration']
    if not isinstance(cfg,dict):
        raise ValueError('A complete-source runtime configuration must accompany these weights')
    validate_config(cfg)
    if (record['train'] != cfg['train'] or record['loss'] != cfg['loss']
            or record['update'] != cfg['train']['max_updates']
            or record['cursor'] != cfg['train']['unique_samples']):
        raise ValueError('Evaluate the complete declared model/training recipe')
    return cfg


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--suite',choices=('videophy40','videophy60'),required=True)
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--mode',choices=MODES,default='normal')
    parser.add_argument('--prompt-variant',choices=('original','expanded'),default='expanded')
    parser.add_argument('--phys-law',choices=('on','off'))
    parser.add_argument('--describe',action='store_true')
    args = parser.parse_args()
    reference,cases = protocol(args.suite,args.cases,prompt_variant=args.prompt_variant)
    if args.describe:
        print(json.dumps(dict(suite=args.suite,count=len(cases),mode=args.mode,fps=24,generated=False)))
        return
    swap_modes=('reasoning_swapped','reasoning_swapped_no_law',
                'physical_reasoning_swapped','physical_reasoning_swapped_no_law')
    if args.mode in swap_modes and len(cases) < 2:
        raise ValueError('A full-source swap requires a distinct donor')
    gpu_guard()
    torch.set_num_threads(4)
    record = torch.load(args.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    cfg = checkpoint_config(record)
    use_law=(args.phys_law=='on' if args.phys_law is not None
             else bool(cfg['paths'].get('inference_physical_knowledge')))
    if args.mode in ('native_reference','off','phys_law_off','reasoning_swapped_no_law',
                     'physical_reasoning_swapped_no_law'):use_law=False
    if use_law and (not cfg.get('use_phys_law',True)
                   or not cfg['paths'].get('inference_physical_knowledge')):
        raise ValueError('No law input or law capability belongs to this checkpoint')
    plan = make_plan(cfg,reference,cases,args.checkpoint,args.suite,args.mode,
        use_phys_law=use_law,prompt_variant=args.prompt_variant)
    manifest = args.output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError('Existing evaluation belongs to a different model or protocol')
    if args.mode=='native_reference':
        from experiments.physical_content_r20i9_2.physical_content.factory import _load_wan
        from experiments.physical_content_r20i9_2.physical_content.native_reference import NativeWanReference
        model=NativeWanReference(_load_wan(cfg,'cuda'));tokenizer=None
    else:
        model,tokenizer = build_runtime(cfg)
        model.load_learned_checkpoint(record['model'])
    del record
    model.eval().requires_grad_(False)
    from physgen_native.decoder import VideoDecoder
    decoder = VideoDecoder(cfg).eval()
    save_json(manifest,plan)
    for index,case in enumerate(cases):
        path = args.output/'cases'/case['id']/'planned.mp4'
        metadata = path.with_suffix('.json')
        donor = (cases[(index+1)%len(cases)]
                 if args.mode in swap_modes else None)
        identity = dict(checkpoint=plan['checkpoint'],revision=plan['revision'],
            case=case['id'],caption=case['caption'],generation_caption=case['generation_caption'],
            generation_inputs=case['generation_inputs'],mode=args.mode,sampling=plan['sampling'],
            prompt_variant=args.prompt_variant,
            fps=24,phys_law_enabled=plan['phys_law_enabled'],donor=donor['id'] if donor else None)
        if path.is_file() and metadata.is_file():
            previous = json.loads(metadata.read_text())
            if any(previous.get(key) != value for key,value in identity.items()):
                raise ValueError('Existing video has a different identity')
            continue
        if any(path.with_suffix(f'.{kind}.json').exists() for kind in ('sa','pc')):
            raise ValueError('Preserve any video associated with completed scores')
        began = time.monotonic()
        inputs = load_case(case,cfg,use_phys_law=use_law)
        contextual_evidence = None
        if donor is not None:
            if args.mode.startswith('physical_reasoning_'):
                contextual_evidence = inputs['evidence']
            other = load_case(donor,cfg,use_phys_law=use_law)
            inputs['evidence'] = swap_reasoning(inputs['evidence'],other['evidence'])
            del other
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            latent = sample(model,inputs['noise'],inputs['evidence'],inputs['null_evidence'],
                inputs['text'],inputs['null_text'],plan['sampling'],video_times=inputs['video_times'],
                target_request=case['generation_caption'],tokenizer=tokenizer,
                mode='off' if args.mode=='native_reference' else args.mode,
                contextual_evidence=contextual_evidence)
            frames = decoder(latent)
        if tuple(frames.shape) != (81,3,480,832):
            raise ValueError('Decoded video differs from the fixed40/60 protocol')
        rgb = ((frames.permute(0,2,3,1).clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
        path.parent.mkdir(parents=True,exist_ok=True)
        write_video(rgb,path,24)
        save_json(metadata,dict(identity,seconds=time.monotonic()-began,seed=inputs['seed']))
        print(f'{args.mode}: {index+1}/{len(cases)} {case["id"]}',flush=True)
        del inputs,latent,frames,rgb
    save_json(args.output/'generation_status.json',dict(status='completed',suite=args.suite,
        cases=len(cases),mode=args.mode,checkpoint=str(args.checkpoint.resolve())))


if __name__ == '__main__':
    main()
