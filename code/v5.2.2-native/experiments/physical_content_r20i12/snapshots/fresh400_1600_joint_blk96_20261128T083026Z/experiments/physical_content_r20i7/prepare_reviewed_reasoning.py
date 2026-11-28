"""Prepare a reviewed three-sample repair, retaining request-context encoding.

Default: inspect existing inputs and write a plan. --encode is a separate,
explicitly authorized local feature-preparation action, never text generation.
"""
import argparse
import copy
import gc
import json
import re
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
PROJECT=Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0]=[str(ROOT.parents[1]),str(PROJECT)]
REVISION='R20IT7-reviewed-training-reasoning-v1'


def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temporary.replace(path)


def plan(cfg,repairs):
    import torch
    selected=set(json.loads(Path(cfg['train']['sample_sequence']).read_text())['ids'])
    records=json.loads((Path(cfg['paths']['cache'])/'base/manifest.json').read_text())['records']
    by_id={r['id']:r for r in records if r['split']=='train'}
    rows=[]
    for repair in repairs:
        sample=repair['sample']
        if sample not in selected:
            raise ValueError('A repair must belong to the selected training data')
        row=by_id[sample]
        source=Path(cfg['paths']['input_cache'])/(sample+'_text.pt')
        old=torch.load(source,map_location='cpu',weights_only=True)
        if (old['sample']!=sample or old['caption']!=row['caption']
                or old['relations']!=repair['old_relations'] or old['scope']!='request_only'):
            raise ValueError('Reviewed reasoning does not match the original training sample')
        if not repair['relations'] or not all(isinstance(s,str) and s.strip() for s in repair['relations']):
            raise ValueError('Keep complete nonempty reviewed reasoning')
        rows.append(dict(id=sample,caption=row['caption'],pts=row['pts'],source=str(source),
            old_relations=repair['old_relations'],relations=repair['relations'],issue=repair['issue']))
    if len({r['id'] for r in rows})!=len(rows):
        raise ValueError('Each reviewed sample must appear once')
    return dict(revision=REVISION,rows=rows,encoding='request plus complete reasoning; legacy context format',
                new_text_generation=False,api_calls=0,original_cache_modified=False)


def validate_encoded(record,output):
    """Check the three matched text/Qwen/native bundles before publishing ready."""
    import torch
    from experiments.physical_content_r20i7.physical_content.content import matched_evidence
    for row in record['rows']:
        name=row['id']+'_text.pt'
        evidence,words,native=(torch.load(output/k/name,map_location='cpu',weights_only=True)
                               for k in ('input','words','native_words'))
        if any(value.get('reasoning_revision')!=REVISION for value in (evidence,words,native)):
            raise ValueError('All reviewed feature bundles must use the reviewed revision')
        if (evidence.get('sample')!=row['id'] or evidence.get('caption')!=row['caption']
                or evidence.get('relations')!=row['relations']):
            raise ValueError('Reviewed features must match the approved complete text and request')
        labels=[word for relation in row['relations'] for word in re.findall(r'\S+',relation)]
        groups=[group for group,relation in enumerate(row['relations'])
                for _ in re.findall(r'\S+',relation)]
        if evidence['word_strings']!=labels or evidence['word_groups'].tolist()!=groups:
            raise ValueError('Reviewed word rows do not cover the approved complete reasoning')
        if any(not torch.equal(evidence[key],words[key])
               for key in ('words','word_groups','word_positions')):
            raise ValueError('Reviewed input and word cache carry different source features')
        matched_evidence(evidence,words,native)
        for tensor,width in ((words['words'],4096),(native['native_words'],3072)):
            if tensor.ndim!=2 or tensor.shape[-1]!=width or not bool(torch.isfinite(tensor).all()):
                raise ValueError('Invalid reviewed Qwen/native feature tensor')


def encode(record,cfg,output):
    import torch
    from experiments.physical_content_r20i7.runtime import gpu_guard
    from experiments.physical_content_r20i6_4.prepare_training2400 import (
        save,word_features,request_hidden,prepare_native)
    gpu_guard()
    torch.set_num_threads(4)
    roots={k:output/k for k in ('input','words','native_words')}
    for root in roots.values(): root.mkdir(parents=True,exist_ok=True)
    from transformers import AutoTokenizer,Qwen3VLForConditionalGeneration
    checkpoint='/home/liuzhirui/model/Qwen3-VL/Qwen3-VL-8B-Instruct'
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(checkpoint,dtype=torch.bfloat16,
        device_map={'':'cuda'},attn_implementation='sdpa',local_files_only=True,
        low_cpu_mem_usage=True).eval().requires_grad_(False)
    with torch.inference_mode():
        for row in record['rows']:
            old=torch.load(row['source'],map_location='cpu',weights_only=True)
            duration=float(row['pts'][80]-row['pts'][0])
            header=(f"Request: {row['caption']}\nPresentation interval: {duration:.3f} seconds.\n"
                    'Conditional physical analysis:\n')
            spans=[f'[RELATION {i+1}] {s}' for i,s in enumerate(row['relations'])]
            text=header+'\n'.join(spans)
            tokens=tokenizer(text,add_special_tokens=False,truncation=False,
                return_tensors='pt',return_offsets_mapping=True)
            offsets=tokens.pop('offset_mapping')[0]
            hidden=request_hidden(model,tokens,'cuda')[0]
            values,positions,labels,groups=[],[],[],[]
            cursor=len(header)
            for group,(span,relation) in enumerate(zip(spans,row['relations'])):
                v,p,s=word_features(offsets,hidden,cursor+len(span)-len(relation),relation)
                values.extend(v);positions.extend(p);labels.extend(s);groups.extend([group]*len(v))
                cursor+=len(span)+1
            request,_,request_labels=word_features(offsets,hidden,len('Request: '),row['caption'])
            value={k:v for k,v in old.items() if k not in ('native_condition','native_condition_source')}
            value.update(words=torch.stack(values).to(torch.bfloat16),word_positions=torch.tensor(positions),
                word_groups=torch.tensor(groups),word_strings=labels,relations=row['relations'],
                analysis='\n'.join(row['relations']),analysis_complete=True,final_answer_complete=True,
                revision=REVISION,model='Qwen3-VL-8B-Instruct',reasoning_revision=REVISION,
                reasoning_text_source='reviewed correction; no new text generation',source_cache=row['source'],
                request_words=torch.stack(request).to(torch.bfloat16),request_word_strings=request_labels,
                duration=duration,api_calls=0)
            save(value,roots['input']/(row['id']+'_text.pt'))
            save({k:value[k] for k in ('sample','scope','words','word_groups','word_positions','word_strings','relations','reasoning_revision')},
                roots['words']/(row['id']+'_text.pt'))
            print(f"Encoded reviewed Qwen features: {row['id']}",flush=True)
            del hidden,tokens
    del model,tokenizer
    gc.collect();torch.cuda.empty_cache()
    native_cfg=copy.deepcopy(cfg);native_cfg['preparation']={'revision':REVISION}
    prepare_native(record['rows'],roots,native_cfg,
        lambda stage,done,total:print(f'{stage}: {done}/{total}',flush=True))
    validate_encoded(record,output)
    write_json(output/'ready.json',dict(revision=REVISION,samples=[r['id'] for r in record['rows']],
        request_context_retained=True,new_text_generation=False,api_calls=0,original_cache_modified=False))
    # Publish an isolated, still-held candidate only after all three encodings
    # exist together. The currently selected configuration is not changed.
    prepared_cfg=copy.deepcopy(cfg)
    prepared_cfg['paths']['reviewed_reasoning_cache']=str(output)
    prepared_cfg['submission_hold']=True
    from experiments.physical_content_r20i7.physical_content.data import CachedReasoning
    reader=CachedReasoning(prepared_cfg,device='cpu')
    for row in record['rows']:
        reader.input({'id':row['id'],'caption':row['caption']})
    write_json(output/'candidate_reviewed.json',prepared_cfg)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/candidate400.json')
    parser.add_argument('--repairs',type=Path,default=ROOT/'reasoning_repairs.json')
    parser.add_argument('--output',type=Path,default=ROOT/'preparation/reviewed_reasoning3')
    parser.add_argument('--encode',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    record=plan(cfg,json.loads(args.repairs.read_text())['repairs'])
    output=args.output.resolve()
    if (output/'plan.json').exists() and json.loads((output/'plan.json').read_text())!=record:
        raise ValueError('Use another output directory for different reviewed text')
    write_json(output/'plan.json',record)
    if args.encode:
        if (output/'ready.json').is_file():
            ready=json.loads((output/'ready.json').read_text())
            if ready['revision']!=REVISION or ready['samples']!=[row['id'] for row in record['rows']]:
                raise ValueError('Existing ready record belongs to another reviewed bundle')
            validate_encoded(record,output)
            print('Reviewed three-sample cache already complete; reusing existing features',flush=True)
        else:
            encode(record,cfg,output)
    else:
        print(json.dumps(dict(reviewed_samples=[r['id'] for r in record['rows']],plan=str(output/'plan.json'),
            request_context_retained=True,model_calls=0,cache_encoding_started=False,training_submitted=False)))


if __name__=='__main__':main()
