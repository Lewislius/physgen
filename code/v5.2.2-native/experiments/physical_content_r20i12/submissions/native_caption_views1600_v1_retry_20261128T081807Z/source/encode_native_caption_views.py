"""Encode only existing-caption prefixes with the existing official native T5.

No Qwen import, text generation, video preprocessing or old-cache overwrite.
"""
import argparse
from datetime import datetime, timezone
import faulthandler
import json
import os
from pathlib import Path
import sys
import types

import torch


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    if (plan['schema'] != 'native_caption_views1600_v1' or len(plan['ids']) != 1600
            or len(set(plan['ids'])) != 1600 or plan['qwen_preprocessing'] is not False):
        raise ValueError('Use the exact existing1600 and native-only plan')
    directory = args.plan.parent
    (directory/'text').mkdir(exist_ok=True)
    if torch.cuda.device_count() != 1:
        raise ValueError('Use one allocated48GB native-encoding GPU')
    gpu = torch.cuda.get_device_properties(0)
    if 'H100' in gpu.name.upper() or gpu.total_memory/2**30 < 44:
        raise ValueError('Reject an unsuitable GPU before loading native T5')
    torch.set_num_threads(4)
    faulthandler.dump_traceback_later(300, repeat=True)
    status = dict(stage='loading_existing_native_T5', actual_gpu=gpu.name,
        actual_gpu_uuid=str(gpu.uuid), qwen_preprocessing=False, old_caches_overwritten=False,
        utc=datetime.now(timezone.utc).isoformat())
    save(directory/'status.json', status)
    namespace = types.ModuleType('wan')
    namespace.__path__ = [str(Path(plan['wan_code'])/'wan')]
    sys.modules['wan'] = namespace
    # Native T5 needs tokenizers, not WanModel/diffusers. Avoid importing
    # unrelated model families merely through wan.modules.__init__.
    modules = types.ModuleType('wan.modules')
    modules.__path__ = [str(Path(plan['wan_code'])/'wan/modules')]
    sys.modules['wan.modules'] = modules
    from wan.modules.t5 import T5EncoderModel
    root = Path(plan['wan_checkpoint'])
    encoder = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device='cuda',
        checkpoint_path=str(root/'models_t5_umt5-xxl-enc-bf16.pth'),
        tokenizer_path=str(root/'google/umt5-xxl'))
    # Validate the native encoder against an actual existing full-caption cache.
    reference = plan['records'][0]
    actual = encoder([reference['source_caption']], 'cuda')[0].float().cpu()
    prior = torch.load(reference['original_feature_path'], map_location='cpu', weights_only=True).float()
    provenance = json.loads(Path(reference['original_feature_path']).with_suffix('.json').read_text())
    if (provenance['caption'] != reference['source_caption']
            or provenance['tokens'] != len(actual)):
        raise ValueError('The existing reference represents a different caption/tokenization')
    if (actual.shape != prior.shape or not bool(torch.isfinite(actual).all())
            or not bool(torch.isfinite(prior).all())):
        raise ValueError('The official encoder does not match existing native text shape')
    relative = float((actual-prior).square().mean().sqrt()/prior.square().mean().sqrt().clamp_min(1e-12))
    comparison = dict(sample=reference['id'],
        original_feature_path=reference['original_feature_path'], relative_rms=relative,
        maximum_absolute_difference=float((actual-prior).abs().max()),
        cosine=float(torch.nn.functional.cosine_similarity(actual.flatten(), prior.flatten(), dim=0)),
        actual_rms=float(actual.square().mean().sqrt()),
        existing_rms=float(prior.square().mean().sqrt()),
        feature_shape=list(actual.shape), qwen_used=False,
        original_caption_and_tokenization_matched=True,
        numerical_difference_is_observational=True,
        source_encoder='same original official Wan UMT5 checkpoint and tokenizer',
        interpretation='Cross-device BF16 values are recorded, not judged with an uncalibrated relative-RMS cutoff.')
    save(directory/'native_encoder_reference.json', comparison)
    torch.save(dict(text=actual, sample=reference['id'], caption=reference['source_caption']),
               directory/f'native_encoder_reference_{os.environ.get("DET_EXPERIMENT_ID", "local")}.pt')
    selected = [r for r in plan['records'] if r['feature_path'] is not None]
    if len(selected) != 760:
        raise ValueError('Only the760 selected positive native-caption views need encoding')
    for index, record in enumerate(selected):
        path = Path(record['feature_path'])
        wanted = dict(sample=record['id'], caption=record['native_caption'],
            source_caption=record['source_caption'], schema=plan['schema'],
            wan_checkpoint=plan['wan_checkpoint'])
        if path.exists():
            previous = torch.load(path, map_location='cpu', weights_only=True)
            if any(previous.get(k) != v for k, v in wanted.items()):
                raise ValueError('Preserve a native feature file with another identity')
            text = previous['text']
            if text.ndim != 2 or not 0 < len(text) <= 512 or text.shape[1] != 4096 or not torch.isfinite(text).all():
                raise ValueError('An existing derived native caption feature is invalid')
        else:
            text = encoder([record['native_caption']], 'cuda')[0].cpu()
            if text.ndim != 2 or not 0 < len(text) <= 512 or text.shape[1] != 4096 or not torch.isfinite(text).all():
                raise ValueError('Invalid native caption encoding')
            temporary = path.with_suffix('.partial')
            torch.save(dict(wanted, text=text), temporary)
            os.replace(temporary, path)
        if (index+1)%25==0 or index+1==len(selected):
            status.update(stage='encoding_native_prefixes', completed=index+1, total=len(selected),
                utc=datetime.now(timezone.utc).isoformat())
            save(directory/'status.json', status)
            print(json.dumps(status), flush=True)
    save(directory/'ready.json', dict(schema=plan['schema'], plan=str(args.plan.resolve()),
        complete=True, encoded_caption_views=760, existing_unique_videos=1600,
        qwen_preprocessing=False, old_caches_overwritten=False, new_videos=0,
        utc=datetime.now(timezone.utc).isoformat()))
    faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    main()
