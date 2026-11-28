"""Complete only the added800 request-only caches, using existing local models.

The original1600 caches are read-only symlinks. No RGB is read, no video is
re-encoded, and no benchmark examples are selected. Every generated reasoning
word is retained, then encoded with the same Qwen/T5 interfaces as the old data.
"""
import argparse
import gc
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap
import torch
from runtime import gpu_guard
from physical_content.wan_loader import ensure_wan_namespace

TASK = (
    'The request describes the future video to generate. Give only the physical '
    'dependencies needed to realize that process. Return one to four numbered '
    'sentences, each at most 24 words. Each should connect a relevant cause, '
    'contact, or material condition to an observable response and any essential '
    'property that must persist. Prioritize the requested transition over '
    'incidental details. Do not invent causes, measurements, timing, or unseen '
    'facts. No introduction or law names.'
)


def save(value, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    if path.suffix == '.json':
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    else:
        torch.save(value, temporary)
    temporary.replace(path)


def relations_from(text):
    # Remove only list delimiters; never discard the fifth item or a continuation.
    parts = re.split(r'(?m)^\s*(?:\d+[.)]\s+|[-*]\s+)', text.strip())
    relations = [p.strip() for p in parts if p.strip()]
    if not relations:
        raise ValueError('Empty physical reasoning')
    return relations


def word_features(offsets, hidden, begin, text):
    values, positions, strings = [], [], []
    for match in re.finditer(r'\S+', text):
        selected = ((offsets[:, 1] > begin+match.start()) &
                    (offsets[:, 0] < begin+match.end())).nonzero().flatten()
        if not len(selected):
            raise ValueError('A physical/request word has no encoding; truncation is forbidden')
        values.append(hidden.index_select(0, selected.to(hidden.device)).float().mean(0).cpu())
        positions.append(int(selected[0])); strings.append(match.group())
    return values, positions, strings


def null_cache(row, roots, revision):
    # This arm bypasses the entire physical branch. These are explicit absent-
    # condition placeholders, not fabricated Qwen features for a real request.
    name = row['id']+'_null.pt'
    value = dict(sample=row['id'], caption='', scope='request_only',
        duration=float(row['pts'][80]-row['pts'][0]), relations=['']*4,
        analysis='', analysis_complete=False, revision=revision,
        model='absent-physical-condition; no model forward',
        words=torch.zeros(4,4096,dtype=torch.bfloat16),
        word_groups=torch.arange(4), word_positions=torch.arange(4),
        word_strings=['']*4, request_words=torch.empty(0,4096,dtype=torch.bfloat16),
        request_word_strings=[])
    for kind, record in (
        ('input', value),
        ('words', {k:value[k] for k in ('sample','scope','words','word_groups','word_positions','word_strings')}),
        ('native_words', dict(sample=row['id'],scope='request_only',word_strings=['']*4,
                             native_words=torch.zeros(4,3072,dtype=torch.bfloat16)))):
        path=roots[kind]/name
        if not path.exists(): save(record,path)


def validate_positive(path, row, revision):
    value=torch.load(path, map_location='cpu',weights_only=True)
    if (value.get('sample')!=row['id'] or value.get('caption')!=row['caption']
            or value.get('scope')!='request_only' or value.get('revision')!=revision
            or not value.get('analysis_complete')):
        raise ValueError(f'Incompatible prepared input: {path}')
    return value


def request_hidden(model, encoded, device):
    # generate() stores batch-shaped rope_deltas on Qwen3VLModel. This request
    # has its own text positions and no past KV; never reuse generation state.
    model.model.rope_deltas=None
    inputs={k:v.to(device) for k,v in encoded.items()}
    mask=inputs['attention_mask']
    positions=(mask.long().cumsum(-1)-1).masked_fill(mask==0,0)
    hidden=model.model(**inputs,position_ids=positions,past_key_values=None,
                       use_cache=False,return_dict=True).last_hidden_state
    if hidden.shape[:2]!=inputs['input_ids'].shape or not torch.isfinite(hidden).all():
        raise ValueError('Qwen source features do not match this independent request')
    return hidden


@torch.inference_mode()
def prepare_qwen(rows, roots, cfg, progress):
    revision=cfg['preparation']['revision']
    pending=[]
    for row in rows:
        null_cache(row,roots,revision)
        path=roots['input']/(row['id']+'_text.pt')
        if path.exists():
            value=validate_positive(path,row,revision)
            words_path=roots['words']/path.name
            if not words_path.exists():
                save({k:value[k] for k in ('sample','scope','words','word_groups','word_positions','word_strings')},words_path)
        else: pending.append(row)
    if not pending:
        progress('qwen',len(rows),len(rows));return
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
    tokenizer=AutoTokenizer.from_pretrained(cfg['paths']['qwen_checkpoint'],local_files_only=True)
    tokenizer.padding_side='left'
    model=Qwen3VLForConditionalGeneration.from_pretrained(cfg['paths']['qwen_checkpoint'],
        dtype=torch.bfloat16,device_map={'':'cuda'},attn_implementation='sdpa',
        local_files_only=True,low_cpu_mem_usage=True).eval().requires_grad_(False)
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    eos.add(tokenizer.eos_token_id)
    batch_size=cfg['preparation']['batch_size']
    completed=len(rows)-len(pending)
    for start in range(0,len(pending),batch_size):
        batch=pending[start:start+batch_size];prompts=[]
        for row in batch:
            duration=float(row['pts'][80]-row['pts'][0])
            prompt=f"Request: {row['caption']}\nPresentation interval: {duration:.3f} seconds.\n"+TASK
            prompts.append(tokenizer.apply_chat_template([{'role':'user','content':prompt}],
                tokenize=False,add_generation_prompt=True))
        encoded=tokenizer(prompts,return_tensors='pt',padding=True,truncation=False,
                          add_special_tokens=False).to('cuda')
        model.model.rope_deltas=None
        generated=model.generate(**encoded,max_new_tokens=384,do_sample=False,top_k=None,
            top_p=None,temperature=None,use_cache=True,pad_token_id=tokenizer.eos_token_id)
        sequences=generated[:,encoded['input_ids'].shape[1]:].cpu()
        del generated,encoded
        for row,prompt,sequence in zip(batch,prompts,sequences):
            tokens=sequence.tolist()
            if not any(t in eos for t in tokens):
                encoded=tokenizer(prompt,return_tensors='pt',truncation=False,
                                  add_special_tokens=False).to('cuda')
                model.model.rope_deltas=None
                generated=model.generate(**encoded,max_new_tokens=768,do_sample=False,top_k=None,
                    top_p=None,temperature=None,use_cache=True,pad_token_id=tokenizer.eos_token_id)
                tokens=generated[0,encoded['input_ids'].shape[1]:].tolist()
                del encoded,generated
            if not any(t in eos for t in tokens):
                save(dict(sample=row['id'],analysis=tokenizer.decode(tokens,skip_special_tokens=True),
                          complete=False),roots['input'].parent/'incomplete'/(row['id']+'.json'))
                raise ValueError(f"Reasoning still incomplete after retry: {row['id']}")
            analysis=tokenizer.decode(tokens,skip_special_tokens=True).strip()
            relations=relations_from(analysis)
            duration=float(row['pts'][80]-row['pts'][0])
            header=f"Request: {row['caption']}\nPresentation interval: {duration:.3f} seconds.\nConditional physical analysis:\n"
            spans=[f'[RELATION {i+1}] {s}' for i,s in enumerate(relations)]
            feature_text=header+'\n'.join(spans)
            encoded=tokenizer(feature_text,add_special_tokens=False,truncation=False,
                              return_tensors='pt',return_offsets_mapping=True)
            offsets=encoded.pop('offset_mapping')[0]
            hidden=request_hidden(model,encoded,'cuda')[0]
            values,positions,strings,groups=[],[],[],[];cursor=len(header)
            for group,(span,relation) in enumerate(zip(spans,relations)):
                v,p,s=word_features(offsets,hidden,cursor+len(span)-len(relation),relation)
                values.extend(v);positions.extend(p);strings.extend(s);groups.extend([group]*len(v))
                cursor+=len(span)+1
            request,_,request_strings=word_features(offsets,hidden,len('Request: '),row['caption'])
            value=dict(sample=row['id'],caption=row['caption'],scope='request_only',duration=duration,
                relations=relations,analysis=analysis,analysis_complete=True,revision=revision,
                model='Qwen3-VL-8B-Instruct',words=torch.stack(values).to(torch.bfloat16),
                word_positions=torch.tensor(positions),word_groups=torch.tensor(groups),word_strings=strings,
                request_words=torch.stack(request).to(torch.bfloat16),request_word_strings=request_strings,
                image_given_to_qwen=False,api_calls=0)
            save(value,roots['input']/(row['id']+'_text.pt'))
            save({k:value[k] for k in ('sample','scope','words','word_groups','word_positions','word_strings')},
                 roots['words']/(row['id']+'_text.pt'))
            del hidden,encoded
            completed+=1
        progress('qwen',completed,len(rows))
    del model,tokenizer
    gc.collect();torch.cuda.empty_cache()


def native_embedding(checkpoint):
    from safetensors import safe_open
    index=json.loads((checkpoint/'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
    module=torch.nn.Sequential(torch.nn.Linear(4096,3072),torch.nn.GELU(approximate='tanh'),
                               torch.nn.Linear(3072,3072))
    weights={}
    for key in module.state_dict():
        full='text_embedding.'+key
        with safe_open(checkpoint/index[full],framework='pt',device='cpu') as f:
            weights[key]=f.get_tensor(full)
    module.load_state_dict(weights,strict=True)
    return module.to(device='cuda',dtype=torch.bfloat16).eval().requires_grad_(False)


@torch.inference_mode()
def prepare_native(rows, roots, cfg, progress):
    pending=[];revision=cfg['preparation']['revision']
    for row in rows:
        value=validate_positive(roots['input']/(row['id']+'_text.pt'),row,revision)
        path=roots['native_words']/(row['id']+'_text.pt')
        if path.exists():
            previous=torch.load(path,map_location='cpu',weights_only=True)
            if (previous.get('sample')!=row['id'] or previous.get('reasoning_revision')!=revision
                    or previous['word_strings']!=value['word_strings']):
                raise ValueError(f'Incompatible native encoding: {path}')
        else: pending.append(row)
    if not pending:
        progress('native',len(rows),len(rows));return
    ensure_wan_namespace(cfg)
    from wan.modules.t5 import T5EncoderModel
    checkpoint=Path(cfg['paths']['wan_checkpoint'])
    encoder=T5EncoderModel(text_len=512,dtype=torch.bfloat16,device='cuda',
        checkpoint_path=str(checkpoint/'models_t5_umt5-xxl-enc-bf16.pth'),
        tokenizer_path=str(checkpoint/'google/umt5-xxl'))
    native=native_embedding(checkpoint)
    completed=len(rows)-len(pending)
    for row in pending:
        value=validate_positive(roots['input']/(row['id']+'_text.pt'),row,revision);features=[]
        for group,relation in enumerate(value['relations']):
            clean=encoder.tokenizer._clean(relation)
            encoded=encoder.tokenizer.tokenizer(clean,return_tensors='pt',return_offsets_mapping=True,
                add_special_tokens=True,padding=False,truncation=False)
            offsets=encoded.pop('offset_mapping')[0]
            if encoded['input_ids'].shape[1]>512:
                raise ValueError(f"Physical sentence exceeds native context: {row['id']}; not truncated")
            with torch.autocast('cuda',dtype=torch.bfloat16):
                hidden=encoder.model(encoded['input_ids'].to('cuda'),encoded['attention_mask'].to('cuda'))
                target=native(hidden).float()[0]
            v,_,strings=word_features(offsets,target,0,clean)
            expected=[s for s,g in zip(value['word_strings'],value['word_groups'].tolist()) if g==group]
            if len(strings)!=len(expected):
                raise ValueError(f"Qwen/native physical words are not aligned: {row['id']}")
            features.extend(v)
        record=dict(sample=row['id'],scope='request_only',word_strings=value['word_strings'],
            native_words=torch.stack(features).to(torch.bfloat16),reasoning_revision=revision,
            teacher='official frozen T5 then official Wan text_embedding',native_encoding='complete per-relation')
        save(record,roots['native_words']/(row['id']+'_text.pt'));completed+=1
        if completed%16==0 or completed==len(rows):progress('native',completed,len(rows))
    del encoder,native
    gc.collect();torch.cuda.empty_cache()


def fit_normalization(ids, roots, cfg):
    total=torch.zeros(4096,dtype=torch.float64);squares=torch.zeros_like(total);count=0
    for sample in ids:
        value=torch.load(roots['words']/(sample+'_text.pt'),map_location='cpu',weights_only=True)['words'].double()
        if value.ndim!=2 or value.shape[1]!=4096 or not torch.isfinite(value).all():
            raise ValueError(f'Invalid Qwen feature: {sample}')
        total+=value.sum(0);squares+=value.square().sum(0);count+=len(value)
    mean=total/count;scale=(squares/count-mean.square()).mean().clamp_min(0).sqrt()
    if not torch.isfinite(scale) or scale<=0:raise ValueError('Degenerate input normalization')
    path=Path(cfg['paths']['interface_output'])
    save(dict(mean=mean.float(),scale=scale.float(),task='t2v',training_samples=len(ids),
              revision=cfg['preparation']['revision'],training_words=count),path)
    return dict(training_samples=len(ids),training_words=count,scale=float(scale),path=str(path))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    gpu=gpu_guard();torch.set_num_threads(4)
    selection=json.loads(Path(cfg['train']['sample_sequence']).read_text())
    ids=selection['ids'];added=selection['added_ids']
    assert len(ids)==len(set(ids))==2400 and len(added)==len(set(added))==800
    assert set(added).isdisjoint(selection['old_ids']) and set(ids)==set(added)|set(selection['old_ids'])
    manifest=json.loads((Path(cfg['paths']['cache'])/'base/manifest.json').read_text())['records']
    by_id={r['id']:r for r in manifest if r['split']=='train'}
    assert set(ids)<=set(by_id)
    roots={kind:Path(cfg['paths'][kind+'_cache']) for kind in ('input','words','native_words')}
    started=time.monotonic();cache=Path(cfg['preparation']['cache_root'])
    def progress(stage,done,total):
        record=dict(stage=stage,completed=done,total=total,seconds=time.monotonic()-started,
                    gpu=gpu,api_calls=0,new_model_downloads=0,original_cache_modified=False)
        save(record,cache/'progress.json');print(json.dumps(record),flush=True)
    rows=[by_id[i] for i in added]
    prepare_qwen(rows,roots,cfg,progress)
    prepare_native(rows,roots,cfg,progress)
    normalization=fit_normalization(ids,roots,cfg)
    save(dict(status='caches_complete_audit_pending',unique_samples=2400,added_samples=800,
              normalization=normalization,gpu=gpu,api_calls=0,new_model_downloads=0,
              original_cache_modified=False),cache/'ready.json')
    progress('complete',2400,2400)


if __name__=='__main__':main()
