"""Exercise actual caption/source/cache paths before loading GPU foundations."""
import argparse
import json
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    record = json.loads(args.registry.read_text())
    source = Path(record['source'])
    sys.path.insert(0, str(source))
    from experiments.physical_content_r20i12.physical_content.caption_views import (
        NativeCaptionViews, condition_inputs)
    from experiments.physical_content_r20i7.physical_content.data import CachedReasoning
    from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition
    cfg = json.loads(Path(record['config']).read_text())
    torch.set_num_threads(2)
    data, evidence = NativeCaptionViews(cfg), CachedReasoning(cfg, device='cpu')
    null = torch.load(cfg['paths']['unconditional_text_cache'],
                      map_location='cpu', weights_only=True)['null_text'].float()
    checked = []
    for variant in ('full', 'first_sentence', 'first_two_sentences', 'joint_null'):
        item = next(row for row in data.plan['records'] if row['variant'] == variant)
        sample = data.get(item['cursor'], device='cpu')
        raw, text, request = condition_inputs(item['arm'], sample, evidence, null)
        physical = source_condition(raw)
        positive = variant != 'joint_null'
        if (sample['caption'] != item['source_caption']
                or request != item['native_caption'] or not torch.isfinite(text).all()
                or text.shape[-1] != 4096
                or bool(any(str(s).strip() for s in physical['relations'])) != positive
                or sample['latent'].shape != (1,48,21,30,52)):
            raise ValueError('Actual prepared inputs differ from their declared caption/source view')
        if variant in ('first_sentence', 'first_two_sentences') and request == sample['caption']:
            raise ValueError('The selected partial-caption fixture is not actually partial')
        if not positive and (request or not torch.equal(text, null)):
            raise ValueError('The unconditional path must empty both actual conditions')
        checked.append(dict(sample=sample['id'], cursor=item['cursor'], variant=variant,
            native_caption_words=len(request.split()),
            complete_source_caption_words=len(sample['caption'].split()),
            reasoning_words=sum(len(s.split()) for s in physical['relations']),
            actual_native_text_shape=list(text.shape),
            actual_latent_shape=list(sample['latent'].shape),
            original_source_identity_validated_by_cache_reader=True))
    result = dict(status='passed_actual_prepared_training_inputs', source=str(source),
        model_schema=cfg['version'], configuration=record['config'],
        plan=cfg['train']['native_caption_views']['plan'],
        actual_selected_input_paths=checked, complete_sequence_length=len(data),
        native_caption_preparation_complete=True, GPU_model_loaded=False,
        new_Qwen_preprocessing=False, old_caches_overwritten=False,
        quality_or_metric_gain_proven=False)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
