"""Official VideoPhy2 expanded generation text; original scoring captions.

Use official expanded captions with four factual repairs. Matching native
reasoning features are prepared from reviewed action-grounded explanations;
the original benchmark/cache is preserved. No API or model download is used.
"""
import csv
import json
from pathlib import Path
import re
import unicodedata


# Read-only shared DATA stays outside versioned code snapshots. Resolving
# this from __file__ would incorrectly look for600 caches inside a snapshot.
BANK=Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native/experiments/physical_content_r20i3/benchmark600_upsampled')
PROMPTS=BANK/'prompt-upsampled-test.csv'
OFFICIAL_SOURCE='https://huggingface.co/datasets/videophysics/videophy2_upsampled_prompts'
PAPER='https://arxiv.org/html/2512.05564v1#A1.SS5'
CORRECTIONS=Path(__file__).resolve().parent/'preparation/expanded_prompt_corrections.json'


def caption_key(text):
    return tuple(re.findall(r'\w+',unicodedata.normalize('NFKC',text).casefold()))


def expanded_cases(cases):
    with PROMPTS.open(encoding='utf-8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    prompts={}
    for row in rows:
        key=caption_key(row['caption']);value=row['upsampled_caption']
        if not value.strip() or key in prompts:
            raise ValueError('Official expanded captions must have unambiguous original-caption keys')
        prompts[key]=value
    previous=json.loads((BANK/'protocol.json').read_text())
    if Path(previous['model']['base_checkpoint']).name!='Wan2.2-TI2V-5B':
        raise ValueError('Reuse native caption features from the same official Wan2.2 foundation')
    by_original={}
    for row in previous['cases']:
        key=caption_key(row['caption'])
        if key in prompts and row['generation_caption']!=prompts[key]:
            raise ValueError('Cached expansion differs from the official expanded prompt')
        by_original.setdefault(key,row)
    result=[]
    corrections=({r['case']:r for r in json.loads(CORRECTIONS.read_text())['records']}
                 if CORRECTIONS.is_file() else {})
    for case in cases:
        key=caption_key(case['caption'])
        if key not in prompts or key not in by_original:
            raise ValueError(f'{case["id"]}: no matching official expanded prompt/cache')
        original=by_original[key]
        folder=BANK/'cache'/original['id']
        caption=prompts[key];correction=corrections.get(case['id'])
        if correction is not None:
            if (correction['original_caption']!=case['caption']
                    or correction['official_expanded_caption']!=prompts[key]):
                raise ValueError('A prompt repair must match both the original request and official expansion')
            caption=correction['generation_caption'];folder=Path(correction['prepared_inputs'])
        changed=correction is not None and caption!=prompts[key]
        result.append(dict(case,generation_caption=caption,generation_inputs=str(folder),
            generation_input_case=case['id'] if correction else original['id'],
            generation_prompt_source=OFFICIAL_SOURCE,
            expansion_correction=correction['reason'] if changed else None,
            native_input_revision=None if correction is None else correction['reason'],
            reviewed_relations=None if correction is None else correction.get('relations')))
    return result
