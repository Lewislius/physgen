"""Native-caption partial conditioning on the same1600 complete training clips.

Reasoning and its original cache identity remain complete and unchanged.
Only the native T5 caption input receives an existing-text prefix view.
"""
from collections import Counter
import json
from pathlib import Path
import random
import re

from experiments.physical_content_r20i11.physical_content.training_conditions import condition_schedule

SCHEMA = 'native_caption_views1600_v1'
FRACTIONS = {'full': .5, 'first_sentence': .25, 'first_two_sentences': .25}


def prefix(caption, sentences):
    caption = caption.strip()
    boundaries = list(re.finditer(r'(?<=[.!?])\s+', caption))
    return caption[:boundaries[sentences-1].start()] if len(boundaries) >= sentences else caption


def make_plan(cfg, directory):
    directory = Path(directory).resolve()
    train = cfg['train']
    arms = condition_schedule(train)
    ids = json.loads(Path(train['sample_sequence']).read_text())['ids']
    manifest = Path(cfg['paths']['cache'])/'base/manifest.json'
    rows = {r['id']: r for r in json.loads(manifest.read_text())['records'] if r['split']=='train'}
    if len(ids) != 1600 or len(set(ids)) != 1600 or len(arms) != len(ids):
        raise ValueError('Keep the exact1600 unique training IDs and their order')
    variants = list(arms)
    for phase, begin in enumerate((0, 800)):
        positions = [i for i in range(begin, begin+800) if arms[i]=='joint']
        if len(positions) != 760:
            raise ValueError('Keep the original95/5 conditions in each phase')
        choices = ['full']*380 + ['first_sentence']*190 + ['first_two_sentences']*190
        random.Random(train['seed']+121211+phase).shuffle(choices)
        for i, choice in zip(positions, choices):
            variants[i] = choice
    records = []
    for cursor, (name, arm, variant) in enumerate(zip(ids, arms, variants)):
        row = rows[name]
        caption = row['caption']
        native = ('' if arm=='joint_null' else caption if variant=='full'
                  else prefix(caption, 1 if variant=='first_sentence' else 2))
        records.append(dict(id=name, cursor=cursor, arm=arm, variant=variant,
            source_caption=caption, native_caption=native,
            feature_path=str(directory/'text'/f'{name}.pt') if variant in FRACTIONS and variant!='full' else None,
            original_feature_path=str(Path(cfg['paths']['cache'])/'base/text'/f'{name}.pt')))
    return dict(schema=SCHEMA, source_manifest=str(manifest), sample_sequence=train['sample_sequence'],
        ids=ids, seed=train['seed'], variants=FRACTIONS, records=records,
        counts=dict(Counter(variants)), encoded_caption_views=760,
        existing_unique_videos=1600, new_videos=0, reasoning_changed=False,
        qwen_preprocessing=False, old_caches_overwritten=False,
        wan_code=cfg['paths']['wan_code'], wan_checkpoint=cfg['paths']['wan_checkpoint'])


class NativeCaptionViews:
    def __init__(self, cfg):
        from experiments.physical_content_r20i7.physical_content.data import TrainingData
        self.original = TrainingData(cfg)
        self.rows = self.original.rows
        option = cfg['train']['native_caption_views']
        if option['variants'] != FRACTIONS:
            raise ValueError('Use the declared full/first/first-two native-caption views')
        path = Path(option['plan'])
        self.plan = json.loads(path.read_text())
        if self.plan != make_plan(cfg, path.parent):
            raise ValueError('The caption views changed their original clips, captions or schedule')
        ready = json.loads((path.parent/'ready.json').read_text())
        if (ready.get('complete') is not True or ready.get('plan') != str(path.resolve())
                or ready.get('encoded_caption_views') != 760 or ready.get('qwen_preprocessing') is not False):
            raise ValueError('Complete the separately encoded native-caption views before training')

    def __len__(self):
        return len(self.original)

    def get(self, index, device='cuda'):
        import torch
        sample = self.original.get(index, device)
        record = self.plan['records'][index]
        if sample['id'] != record['id'] or sample['caption'] != record['source_caption']:
            raise ValueError('Preserve the complete source cache identity')
        if record['feature_path'] is not None:
            value = torch.load(record['feature_path'], map_location='cpu', weights_only=True)
            if any(value.get(k) != v for k, v in dict(sample=record['id'],
                    caption=record['native_caption'], source_caption=record['source_caption'],
                    schema=SCHEMA, wan_checkpoint=self.plan['wan_checkpoint']).items()):
                raise ValueError('The native caption encoding belongs to another text/model')
            text = value['text']
            if (text.ndim != 2 or not 0 < len(text) <= 512 or text.shape[1] != 4096
                    or not bool(torch.isfinite(text).all())):
                raise ValueError('Unexpected native T5 caption features')
            sample['text'] = text.float()[None].to(device)
        # Keep sample.caption intact for CachedReasoning's original identity.
        sample.update(native_caption=record['native_caption'], caption_variant=record['variant'])
        return sample


def condition_inputs(arm, sample, evidence, null_text):
    if arm not in ('joint', 'joint_null') or 'native_caption' not in sample:
        raise ValueError('Use the explicit complete-source/native-caption interface')
    raw = evidence.input(sample, drop=arm=='joint_null')
    return (raw, sample['text'], sample['native_caption']) if arm=='joint' else (raw, null_text, '')
