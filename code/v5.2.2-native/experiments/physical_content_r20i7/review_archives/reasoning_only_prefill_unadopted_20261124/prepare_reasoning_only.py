"""Plan or encode full existing reasoning without a caption hidden-state prefix.

Default mode writes a reviewable plan only. --encode needs authorization for
Qwen feature preprocessing; it never generates text, downloads, or trains.
Old caches remain read-only. Corrected text and BOTH feature encodings change
together. Unchanged native reasoning anchors are reused exactly.
"""
import argparse
import copy
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
ENCODING = 'complete_reasoning_only_v1'
QWEN = '/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct'


def reasoning_text(relations):
    # No request, sample ID, duration, or generated summaries in the encoder.
    # Keep all complete source sentences and their original order.
    if not relations or not all(isinstance(s, str) and s.strip() for s in relations):
        raise ValueError('Encode the complete nonempty reasoning')
    spans, cursor = [], 0
    for sentence in relations:
        spans.append((cursor, sentence))
        cursor += len(sentence)+1
    return '\n'.join(relations), spans


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def make_plan(cfg, repair_path, output):
    from experiments.physical_content_r20i7.evaluation_inputs import protocol
    ids = json.loads(Path(cfg['train']['sample_sequence']).read_text())['ids']
    repairs = json.loads(repair_path.read_text())['repairs']
    if len({r['sample'] for r in repairs}) != len(repairs) or not {r['sample'] for r in repairs} <= set(ids):
        raise ValueError('Each reviewed repair must match one selected training sample')
    rows = [dict(sample=i, kind='train', source=str(Path(cfg['paths']['input_cache'])/(i+'_text.pt')),
                 native=str(Path(cfg['paths']['native_words_cache'])/(i+'_text.pt')),
                 destination=str(output/'train'/(i+'_text.pt'))) for i in ids]
    _, cases = protocol('videophy60')
    for case in cases:
        prefix = 'videophy40' if int(case['id'][2:]) <= 40 else 'videophy60'
        name = f'{prefix}_{case["id"]}'
        rows.append(dict(sample=name, kind='inference',
            source=str(Path(cfg['paths']['inference_evidence'])/name/'positive.pt'),
            destination=str(output/'inference'/name/'positive.pt')))
    for row in rows:
        if not Path(row['source']).is_file() or ('native' in row and not Path(row['native']).is_file()):
            raise FileNotFoundError(row['source'])
        if Path(row['source']).resolve() == Path(row['destination']).resolve():
            raise ValueError('Existing source caches must not be overwritten')
    for repair in repairs:
        reasoning_text(repair['relations'])
    return dict(encoding=ENCODING, config=cfg, repairs=repairs, rows=rows,
                qwen_checkpoint=QWEN, new_qwen_text_generation=False, downloads=False,
                original_caches_modified=False, training_submitted=False)


def encode(plan, output):
    import torch
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
    from experiments.physical_content_r20i7.runtime import gpu_guard
    from experiments.physical_content_r20i6_4.prepare_training2400 import (
        word_features, request_hidden, native_embedding, ensure_wan_namespace)
    gpu_guard()
    torch.set_num_threads(4)
    cfg = plan['config']
    repairs = {r['sample']:r for r in plan['repairs']}

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp.pt')
        torch.save(value, temporary)
        temporary.replace(path)

    def original(row):
        value = torch.load(row['source'], map_location='cpu', weights_only=True)
        if value['sample'] != row['sample'] or value['scope'] != 'request_only':
            raise ValueError('Original source identity or scope differs')
        return value

    tokenizer = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(QWEN, dtype=torch.bfloat16,
        device_map={'':'cuda'}, attn_implementation='sdpa', local_files_only=True,
        low_cpu_mem_usage=True).eval().requires_grad_(False)
    with torch.inference_mode():
        for n,row in enumerate(plan['rows'], 1):
            old = original(row)
            repair = repairs.get(row['sample'])
            if repair and old['relations'] != repair['old_relations']:
                raise ValueError('Reviewed text and actual original reasoning differ')
            relations = repair['relations'] if repair else old['relations']
            text, spans = reasoning_text(relations)
            path = output/'prefill'/(row['sample']+'.pt')
            if path.exists():
                previous = torch.load(path, map_location='cpu', weights_only=True)
                if (previous['encoded_relations'] != relations or previous['caption'] != old['caption']
                        or previous['word_feature_context'] != ENCODING):
                    raise ValueError('Existing new cache belongs to a different encoding plan')
                continue
            encoded = tokenizer(text, add_special_tokens=False, truncation=False,
                                return_tensors='pt', return_offsets_mapping=True)
            offsets = encoded.pop('offset_mapping')[0]
            hidden = request_hidden(model, encoded, 'cuda')[0]
            words, positions, strings, groups = [], [], [], []
            for group,(begin,sentence) in enumerate(spans):
                v,p,s = word_features(offsets, hidden, begin, sentence)
                words.extend(v);positions.extend(p);strings.extend(s);groups.extend([group]*len(v))
            value = {k:v for k,v in old.items() if k not in ('request_words','request_word_strings','native_condition')}
            value.update(relations=relations, analysis='\n'.join(relations),
                words=torch.stack(words).to(torch.bfloat16), word_positions=torch.tensor(positions),
                word_strings=strings, word_groups=torch.tensor(groups), encoded_relations=relations,
                word_feature_context=ENCODING, revision='R20IT7-reasoning-only-prefill-v1',
                source_cache=row['source'], reasoning_text_revised=bool(repair))
            save(path, value)
            del hidden, encoded
            if n%100 == 0 or n == len(plan['rows']):
                print(f'Reasoning feature prefill {n}/{len(plan["rows"])}', flush=True)
    del model, tokenizer
    gc.collect();torch.cuda.empty_cache()

    encoder = native = None
    if repairs:
        ensure_wan_namespace(cfg)
        from wan.modules.t5 import T5EncoderModel
        checkpoint = Path(cfg['paths']['wan_checkpoint'])
        encoder = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device='cuda',
            checkpoint_path=str(checkpoint/'models_t5_umt5-xxl-enc-bf16.pth'),
            tokenizer_path=str(checkpoint/'google/umt5-xxl'))
        native = native_embedding(checkpoint)
    total, squares, count = torch.zeros(4096,dtype=torch.float64), torch.zeros(4096,dtype=torch.float64), 0
    with torch.inference_mode():
        for row in plan['rows']:
            value = torch.load(output/'prefill'/(row['sample']+'.pt'),map_location='cpu',weights_only=True)
            if row['sample'] in repairs:
                features = []
                for group,relation in enumerate(value['relations']):
                    clean = encoder.tokenizer._clean(relation)
                    tokens = encoder.tokenizer.tokenizer(clean, return_tensors='pt',
                        return_offsets_mapping=True, add_special_tokens=True, padding=False, truncation=False)
                    offsets = tokens.pop('offset_mapping')[0]
                    if tokens['input_ids'].shape[1] > 512:
                        raise ValueError('Corrected reasoning cannot be silently truncated')
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        hidden = encoder.model(tokens['input_ids'].cuda(),tokens['attention_mask'].cuda())
                        target = native(hidden)[0]
                    parts,_,labels = word_features(offsets,target,0,clean)
                    expected = [s for s,g in zip(value['word_strings'],value['word_groups'].tolist()) if g==group]
                    if len(labels) != len(expected):
                        raise ValueError('Corrected native/Qwen word alignment differs')
                    features.extend(parts)
                value['native_condition'] = torch.stack(features).to(torch.bfloat16)
            else:
                old = original(row)
                old_native = (torch.load(row['native'],map_location='cpu',weights_only=True)
                              if 'native' in row else old)
                if old_native['sample'] != row['sample'] or old_native['word_strings'] != value['word_strings']:
                    raise ValueError('Unchanged native anchors do not match re-encoded words')
                value['native_condition'] = (old_native['native_words'] if 'native' in row else old_native['native_condition'])
            destination = Path(row['destination'])
            save(destination,value)
            source = Path(row['source'])
            old_null = source.with_name(source.name.replace('_text.pt','_null.pt')) if row['kind']=='train' else source.with_name('negative.pt')
            null = torch.load(old_null,map_location='cpu',weights_only=True)
            if any(str(s).strip() for s in null['relations']):
                raise ValueError('Null condition unexpectedly contains physical content')
            if 'native_condition' not in null:
                null_native = torch.load(Path(row['native']).with_name(old_null.name),map_location='cpu',weights_only=True)
                null['native_condition'] = null_native['native_words']
            null_dest = destination.with_name(destination.name.replace('_text.pt','_null.pt')) if row['kind']=='train' else destination.with_name('negative.pt')
            save(null_dest,null)
            if row['kind']=='train':
                words=value['words'].double();total+=words.sum(0);squares+=words.square().sum(0);count+=len(words)
    mean = total/count
    scale = (squares/count-mean.square()).mean().sqrt()
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid training-only feature normalization')
    save(output/'input_normalization.pt',dict(mean=mean.float(),scale=scale.float(),
        training_words=count,feature_encoding=ENCODING))
    write_json(output/'ready.json',dict(encoding=ENCODING,training_samples=sum(r['kind']=='train' for r in plan['rows']),
        inference_samples=sum(r['kind']=='inference' for r in plan['rows']),corrected_samples=sorted(repairs),
        api_calls=0,text_generation_calls=0,original_caches_modified=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/candidate400.json')
    parser.add_argument('--repairs',type=Path,default=ROOT/'reasoning_repairs.json')
    parser.add_argument('--output',type=Path,default=ROOT/'preparation/reasoning_only_v1')
    parser.add_argument('--encode',action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    output = args.output.resolve()
    plan = make_plan(cfg,args.repairs,output)
    plan_path = output/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError('Use a separate directory for a different preparation plan')
    write_json(plan_path,plan)
    cfg = copy.deepcopy(cfg)
    cfg['paths'].update(bundle_cache=str(output/'train'),inference_evidence=str(output/'inference'),
                        interface_output=str(output/'input_normalization.pt'))
    cfg['input']['feature_encoding']=ENCODING
    cfg['submission_hold']=True
    write_json(output/'candidate400.json',cfg)
    if args.encode:
        encode(plan,output)
    else:
        print(json.dumps(dict(plan=str(plan_path),rows=len(plan['rows']),repairs=len(plan['repairs']),
            model_calls=0,cache_encoding_started=False,training_submitted=False)))


if __name__=='__main__':
    main()
