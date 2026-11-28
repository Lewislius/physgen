"""Prepare60 text-only physical explanations with the frozen local Qwen.

Runs before formal training so missing inference inputs fail early. Reuses
complete existing records; no training cache, video or benchmark score is read.
"""
import argparse
import gc
import fcntl
import json
import os
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i9.evaluation_inputs import protocol
from experiments.physical_content_r20i7.runtime import gpu_guard
from experiments.physical_content_r20i7.infer import save_json

TASK=('Explain the physical knowledge needed for this exact requested action in one coherent paragraph. '
      'Describe the relevant forces, material response, interactions and causes of the stated changes. '
      'Use qualitative, well-established facts; distinguish assumptions from necessary consequences. '
      'Do not invent another action, a material property not given, or a fixed trajectory or speed. '
      'Discuss optics only when it is relevant to the action itself. Omit camera, lighting, colors, emotions, '
      'sounds, background and aesthetic advice. Use about 70 to 120 words when useful, without padding. '
      'Return only the physical explanation, without headings or numbered items.')
REASONING_TASK=('Give one to four numbered causal statements needed for the exact requested action. '
                'Explain relevant contact, applied forces, material response or resulting motion. '
                'Use at most 24 words per statement. Do not add a different tool, scene or action. '
                'Return the statements only.')


def generate_text(model,tokenizer,body,limit):
    import torch
    rendered=tokenizer.apply_chat_template([dict(role='user',content=body)],
        tokenize=False,add_generation_prompt=True)
    inputs=tokenizer(rendered,return_tensors='pt',add_special_tokens=False).to('cuda')
    with torch.inference_mode():
        generated=model.generate(**inputs,max_new_tokens=limit,do_sample=False,
            top_k=None,top_p=None,temperature=None,use_cache=True,pad_token_id=tokenizer.eos_token_id)
    response=generated[0,inputs['input_ids'].shape[1]:]
    text=tokenizer.decode(response,skip_special_tokens=True).strip()
    endings=model.generation_config.eos_token_id
    endings={endings} if isinstance(endings,int) else set(endings or [])
    if not text or (len(response)==limit and int(response[-1]) not in endings):
        raise ValueError('Physical explanation is empty or unfinished')
    return text


def prepare_corrected_native(cases,cfg):
    import torch
    pending=[case for case in cases if case.get('native_input_revision') and
             not (Path(case['generation_inputs'])/'ready.json').is_file()]
    if not pending:return
    from experiments.physical_content_r20i9.physical_content.factory import _load_wan
    wan=_load_wan(cfg,'cuda')
    from wan.modules.t5 import T5EncoderModel
    checkpoint=Path(cfg['paths']['wan_checkpoint'])
    encoder=T5EncoderModel(text_len=512,dtype=torch.bfloat16,device='cuda',
        checkpoint_path=str(checkpoint/'models_t5_umt5-xxl-enc-bf16.pth'),
        tokenizer_path=str(checkpoint/'google/umt5-xxl'))
    # Use the exact same real empty-string T5 condition as formal training.
    # Re-encoding/padding an empty caption differently would change CFG.
    empty=torch.load(cfg['paths']['unconditional_text_cache'],map_location='cpu',weights_only=True)['null_text'].float()
    if empty.ndim==2:empty=empty[None]
    for index,case in enumerate(pending,1):
        folder=Path(case['generation_inputs'])
        raw=json.loads((folder/'reasoning.json').read_text())
        if raw['generation_caption']!=case['generation_caption']:
            raise ValueError('A corrected reasoning input refers to an old expansion')
        if case.get('reviewed_relations') is not None and raw['relations']!=case['reviewed_relations']:
            raise ValueError('Prepare exactly the complete reviewed R, not another source')
        relations=[encoder.tokenizer._clean(line) for line in raw['relations']]
        values=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for relation in relations:
                tokens=encoder.tokenizer.tokenizer(relation,return_tensors='pt',
                    add_special_tokens=True,return_offsets_mapping=True,truncation=False)
                offsets=tokens.pop('offset_mapping')[0]
                if tokens['input_ids'].shape[1]>512:raise ValueError('Keep the complete corrected R within native capacity')
                features=encoder.model(tokens['input_ids'].to('cuda'),tokens['attention_mask'].to('cuda'))
                native=wan.text_embedding(features).float()[0]
                for word in re.finditer(r'\S+',relation):
                    selected=((offsets[:,1]>word.start())&(offsets[:,0]<word.end())).nonzero().flatten().to('cuda')
                    if selected.numel()==0:raise ValueError('A corrected R word lost its native alignment')
                    values.append(native[selected].mean(0).cpu())
            text=[]
            for caption in (case['generation_caption'],):
                tokens=encoder.tokenizer.tokenizer(encoder.tokenizer._clean(caption),
                    return_tensors='pt',add_special_tokens=True,truncation=False)
                if tokens['input_ids'].shape[1]>512:raise ValueError('Corrected caption exceeds native text capacity')
                text.append(encoder.model(tokens['input_ids'].to('cuda'),
                    tokens['attention_mask'].to('cuda')).float().cpu())
            text.append(empty)
        positive=dict(caption=case['generation_caption'],scope='request_only',relations=relations,
            word_strings=' '.join(relations).split(),native_condition=torch.stack(values).to(torch.bfloat16))
        negative=dict(caption='',scope='request_only',relations=[''])
        for name,value in (('positive.pt',positive),('negative.pt',negative),
                           ('conditions.pt',dict(text=text[0],null_text=text[1]))):
            path=folder/name;temporary=path.with_suffix('.partial.pt')
            torch.save(value,temporary);os.replace(temporary,path)
        save_json(folder/'ready.json',dict(caption=case['generation_caption'],scope='request_only',
            original_caption=case['caption'],correction=case['expansion_correction'],
            relations=relations,native_input_revision=case['native_input_revision'],
            native_encoder=cfg['paths']['wan_checkpoint'],images_or_scores_used=False))
        print(f'Corrected native text input {index}/{len(pending)} {case["id"]}',flush=True)
    del encoder,wan;gc.collect();torch.cuda.empty_cache()


def prepare_inputs(cfg,cases,describe=False):
    value=cfg['paths'].get('inference_physical_knowledge')
    destination=Path(value) if value else None
    pending=[]
    for case in cases if destination is not None else ():
        path=destination/f'{case["id"]}.json'
        if path.is_file():
            value=json.loads(path.read_text())
            if (value['case']!=case['id'] or value['generation_caption']!=case['generation_caption']
                    or not isinstance(value['phys_law'],str) or not value['phys_law'].strip()):
                raise ValueError('Preserve law text only when it matches the actual expanded request')
        else:pending.append(case)
    pending_reasoning=[case for case in cases if case.get('native_input_revision') and
        not (Path(case['generation_inputs'])/'reasoning.json').is_file()]
    if describe:
        print(json.dumps(dict(cases=60,already_prepared=60-len(pending),pending=len(pending),
            native_reasoning_pending=sum(bool(case.get('native_input_revision')) and
                not (Path(case['generation_inputs'])/'ready.json').is_file() for case in cases),
            videos_or_scores_used=False,Qwen_parameter_updates=False,API_calls=False)));return
    import torch
    torch.set_num_threads(4)
    if pending or pending_reasoning:
        from transformers import AutoTokenizer,Qwen3VLForConditionalGeneration
        tokenizer=AutoTokenizer.from_pretrained(cfg['paths']['qwen_checkpoint'],local_files_only=True)
        model=Qwen3VLForConditionalGeneration.from_pretrained(cfg['paths']['qwen_checkpoint'],
            torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True)
        model.eval().requires_grad_(False)
        for index,case in enumerate(pending,1):
            text=generate_text(model,tokenizer,TASK+'\nRequested action:\n'+case['caption'],512)
            save_json(destination/f'{case["id"]}.json',dict(case=case['id'],
                original_caption=case['caption'],generation_caption=case['generation_caption'],phys_law=text,
                source='frozen local Qwen, original action only; expanded visual description encoded separately',model=cfg['paths']['qwen_checkpoint'],
                Qwen_parameter_updates=False,API_calls=False,video_or_evaluator_input=False))
            print(f'Physical explanation {index}/{len(pending)} {case["id"]}',flush=True)
        for case in pending_reasoning:
            text=generate_text(model,tokenizer,REASONING_TASK+'\nRequested action:\n'+case['caption'],256)
            relations=[re.sub(r'^\s*(?:\d+[.)]\s*|[-*]\s*)','',line).strip()
                       for line in text.splitlines() if line.strip()]
            save_json(Path(case['generation_inputs'])/'reasoning.json',dict(
                generation_caption=case['generation_caption'],original_caption=case['caption'],relations=relations,
                complete_generated_text=text,source='frozen local Qwen, original action only'))
        del model;gc.collect();torch.cuda.empty_cache()
    prepare_corrected_native(cases,cfg)
    from experiments.physical_content_r20i9.evaluation_inputs import load_case
    for case in cases:load_case(case,cfg,device='cpu')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--describe',action='store_true')
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    _,cases=protocol('videophy60')
    if args.describe:return prepare_inputs(cfg,cases,describe=True)
    name=gpu_guard()
    print(f'Input preparation device: {name}',flush=True)
    # Both submitted variants share these immutable, matched evaluation
    # inputs. Serialize first preparation before publishing ready records.
    folder=Path(cases[0]['generation_inputs']).parent
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'preparation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prepare_inputs(cfg,cases)


if __name__=='__main__':main()
