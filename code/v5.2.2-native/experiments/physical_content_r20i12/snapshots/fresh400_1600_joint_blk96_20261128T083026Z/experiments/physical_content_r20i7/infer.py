"""Generate fixed40/60 or paired controls with the final IT7 checkpoint."""
import argparse
import json
from pathlib import Path
import sys
import time
import torch

SOURCE_ROOT = Path(__file__).resolve().parents[2]
BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0] = [str(SOURCE_ROOT),str(BASE)]
from experiments.physical_content_r20i7.evaluation_inputs import protocol,load_case,make_plan,read
from experiments.physical_content_r20i7.physical_content.model import PhysicalModel
from experiments.physical_content_r20i7.runtime import gpu_guard
from experiments.physical_content_r20i7.sampling import sample,swap_reasoning

MODES = ('normal','off','reasoning_swapped','source_mean_values')


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def write_video(frames, path, fps):
    import imageio.v2 as imageio
    temporary = path.with_suffix('.partial.mp4')
    try:
        with imageio.get_writer(str(temporary),fps=fps,codec='libx264',pixelformat='yuv420p',
                macro_block_size=None,ffmpeg_params=['-crf','18','-profile:v','baseline']) as stream:
            for frame in frames:
                stream.append_data(frame)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--suite',choices=('videophy40','videophy60'),required=True)
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--mode',choices=MODES,default='normal')
    parser.add_argument('--describe',action='store_true')
    args = parser.parse_args()
    reference,cases = protocol(args.suite,args.cases)
    if args.describe:
        print(json.dumps(dict(suite=args.suite,cases=len(cases),mode=args.mode,
            fps=24,checkpoint=str(args.checkpoint),generated=False)))
        return
    if args.mode == 'reasoning_swapped' and len(cases) < 2:
        raise ValueError('A reasoning swap requires a distinct donor')
    gpu_guard()
    torch.set_num_threads(4)
    saved = torch.load(args.checkpoint,map_location='cpu',weights_only=False,mmap=True)
    cfg = saved['config']
    if saved['update'] != cfg['train']['max_updates'] or cfg['task'] != 't2v':
        raise ValueError('Use the declared completed T2V model')
    plan = make_plan(cfg,reference,cases,args.checkpoint,args.suite,args.mode)
    manifest = args.output/'manifest.json'
    if manifest.exists() and read(manifest) != plan:
        raise ValueError('Output directory belongs to a different experiment/protocol')
    model = PhysicalModel(cfg)
    model.restore_weights(saved)
    del saved
    model.eval().requires_grad_(False)
    from physgen_native.decoder import VideoDecoder
    decoder = VideoDecoder(cfg).eval()
    save_json(manifest,plan)
    for index,case in enumerate(cases):
        path = args.output/'cases'/case['id']/'planned.mp4'
        metadata = path.with_suffix('.json')
        donor = cases[(index+1)%len(cases)] if args.mode == 'reasoning_swapped' else None
        identity = dict(checkpoint=str(args.checkpoint.resolve()),revision=cfg['version'],
            case=case['id'],caption=case['caption'],mode=args.mode,sampling=plan['sampling'],fps=24,
            donor=donor['id'] if donor else None)
        if path.is_file() and metadata.is_file():
            prior = read(metadata)
            if any(prior.get(k) != v for k,v in identity.items()):
                raise ValueError('Existing video has different provenance')
            continue
        # Never regenerate a video under a previously cached score. A partial
        # directory must be reconciled explicitly rather than silently rescored.
        if any(path.with_suffix(f'.{task}.json').exists() for task in ('sa','pc')):
            raise ValueError('Scored case is missing its matching video or generation record')
        begin = time.monotonic()
        inputs = load_case(case,cfg)
        if donor:
            other = load_case(donor,cfg)
            inputs['evidence'] = swap_reasoning(inputs['evidence'],other['evidence'])
            del other
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            latent = sample(model,inputs['noise'],inputs['evidence'],inputs['null_evidence'],
                inputs['text'],inputs['null_text'],plan['sampling'],video_times=inputs['video_times'],
                mode='normal' if donor else args.mode)
            frames = decoder(latent)
        if tuple(frames.shape) != (81,3,480,832):
            raise ValueError('Decoded video dimensions differ from the scoring protocol')
        rgb = ((frames.permute(0,2,3,1).clamp(-1,1)+1)*127.5).round().byte().cpu().numpy()
        path.parent.mkdir(parents=True,exist_ok=True)
        write_video(rgb,path,24)
        save_json(metadata,dict(**identity,seed=inputs['seed'],seconds=time.monotonic()-begin))
        print(f'{args.mode}: {index+1}/{len(cases)} {case["id"]}',flush=True)
        del inputs,latent,frames,rgb
    save_json(args.output/'generation_status.json',dict(status='completed',cases=len(cases),
        suite=args.suite,checkpoint=str(args.checkpoint.resolve()),mode=args.mode))


if __name__ == '__main__':
    main()
