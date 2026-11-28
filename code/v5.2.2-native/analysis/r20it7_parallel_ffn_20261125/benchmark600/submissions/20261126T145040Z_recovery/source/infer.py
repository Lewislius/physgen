"""Generate ALL600 with the frozen completed MQ model and original ProPhy cache."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, CHECKPOINT, OUTPUT, SETTINGS, SOURCE, load_case, protocol, read, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    reference = protocol()
    if args.describe:
        print(json.dumps(dict(checkpoint=str(CHECKPOINT), source=str(SOURCE),
                              cases=600, hard_cases=180, fps=16, training=False)))
        return
    import torch
    from analysis.r20it7_parallel_ffn_20261125.factory import build_model, PrefixTokenizer, restore_model
    from analysis.r20it7_parallel_ffn_20261125.sampling import sample
    from experiments.physical_content_r20i7.infer import write_video
    from experiments.physical_content_r20i7.runtime import gpu_guard
    gpu_guard()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    with torch.no_grad():
        record = torch.load(CHECKPOINT, map_location='cpu', weights_only=False, mmap=True)
        cfg = record['config']
        if record['update'] != 400 or cfg['version'] != 'IT7-parallel-FFN-metaquery-research-v1':
            raise ValueError('Expected the completed latest authorized R20IT7 MQ checkpoint')
        policy = copy.deepcopy(cfg['inference'])
        if any(policy[k] != reference['sampling'][other]
               for k, other in (('steps', 'steps'), ('shift', 'shift'), ('cfg', 'guidance'))):
            raise ValueError('Model sampling and ProPhy ALL600 protocol differ')
        if ((policy['num_frames'], policy['height'], policy['width'], policy['all600_fps']) != (81, 480, 832, 16)
                or policy['sampler'] != 'shifted_euler' or policy['clamp_first'] or policy['best_of_n'] != 1):
            raise ValueError('Use the declared full-video sampler and ALL600 frame rate')
        evaluation = dict(reference['evaluation'], joint_threshold=4)
        plan = dict(cases=reference['cases'], suite='all600', checkpoint=str(CHECKPOINT),
                    checkpoint_step=400, revision=cfg['version'], mode='normal', task='t2v', fps=16,
                    sampling=policy, evaluation=evaluation,
                    scope='R20IT7 MQ request-only T2V, exact prior ProPhy ALL600 inputs/noise, two-pass CFG5',
                    source_protocol=str(CACHE.parent / 'protocol.json'), source_cache=str(CACHE),
                    training_experiment=SETTINGS['training_experiment'],
                    training_source=cfg['train']['sample_sequence'],
                    model=dict(name='R20IT7-MQ', source=str(SOURCE),
                               base_checkpoint=cfg['paths']['wan_checkpoint'],
                               frozen_query_encoder=cfg['paths']['qwen_checkpoint']),
                    online_frozen_Qwen_queries=True, native_caption_attention_frozen=True,
                    time_conditioning='original cached times and reasoning duration; MP4 export at16fps',
                    conditioning='unchanged complete request-only reasoning and native word correspondence')
        manifest = OUTPUT / 'manifest.json'
        if manifest.exists() and read(manifest) != plan:
            raise ValueError('Existing output belongs to a different checkpoint or protocol')
        model = build_model(cfg)
        restore_model(model, cfg, record)
        del record
        model.eval().requires_grad_(False)
        prefixes = PrefixTokenizer(cfg['paths']['qwen_checkpoint'])
        from physgen_native.decoder import VideoDecoder
        decoder = VideoDecoder(cfg).eval()
        save(manifest, plan)
        for index, case in enumerate(plan['cases']):
            video = OUTPUT / 'cases' / case['id'] / 'planned.mp4'
            metadata = video.with_suffix('.json')
            identity = dict(checkpoint=str(CHECKPOINT), revision=cfg['version'], case=case['id'],
                            caption=case['caption'], mode='normal', sampling=policy, fps=16,
                            seed=42 + case['index'])
            if video.exists() and metadata.exists():
                previous = read(metadata)
                if any(previous.get(k) != v for k, v in identity.items()):
                    raise ValueError('Existing generated video identity differs: ' + case['id'])
                continue
            if any(video.with_suffix('.' + kind + '.json').exists() for kind in ('sa', 'pc')):
                raise ValueError('Do not regenerate a video beneath cached scores')
            began = time.monotonic()
            inputs = load_case(case)

            def progress(step):
                print(json.dumps(dict(kind='sampling', case=case['id'], step=step)), flush=True)

            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                latent = sample(model, inputs['noise'], inputs['evidence'], inputs['null_evidence'],
                                inputs['text'], inputs['null_text'], policy,
                                video_times=inputs['video_times'], prefixes=prefixes, progress=progress)
                frames = decoder(latent)
            if tuple(frames.shape) != (81, 3, 480, 832):
                raise ValueError('Decoded video geometry differs from the ALL600 protocol')
            rgb = ((frames.permute(0, 2, 3, 1).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()
            video.parent.mkdir(parents=True, exist_ok=True)
            write_video(rgb, video, 16)
            save(metadata, dict(identity, seconds=time.monotonic() - began))
            print(json.dumps(dict(kind='video_complete', case=case['id'], index=index + 1,
                                  total=600, seconds=time.monotonic() - began)), flush=True)
            del inputs, latent, frames, rgb
        save(OUTPUT / 'generation_status.json', dict(status='completed', cases=600, checkpoint=str(CHECKPOINT)))


if __name__ == '__main__':
    main()
