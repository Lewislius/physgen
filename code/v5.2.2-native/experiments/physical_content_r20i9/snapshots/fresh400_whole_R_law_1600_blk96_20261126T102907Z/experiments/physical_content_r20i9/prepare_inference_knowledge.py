"""Prepare60 text-only physical explanations with the frozen local Qwen.

Runs before formal training so missing inference inputs fail early. Reuses
complete existing records; no training cache, video or benchmark score is read.
"""
import argparse
import gc
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i9.evaluation_inputs import protocol
from experiments.physical_content_r20i7.runtime import gpu_guard
from experiments.physical_content_r20i7.infer import save_json

TASK=('Explain the physical knowledge relevant to realizing this requested video in one coherent paragraph, '
      'roughly90 to150 words. Explain relevant material properties, interactions, and the conditional causes '
      'of the requested changes. Distinguish what follows from a stated condition from an optional outcome. '
      'Keep the requested subjects and action; do not add another event, guessed measurement, fixed speed, '
      'or an unrelated phenomenon. Focus on mechanics, fluids, heat or optics as applicable, rather than '
      'camera placement, aesthetic advice or static layout. Do not claim that a reflection has visible delay. '
      'Return only the physical explanation, without headings or numbered items.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--describe',action='store_true')
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    _,cases=protocol('videophy60');destination=Path(cfg['paths']['inference_physical_knowledge'])
    pending=[]
    for case in cases:
        path=destination/f'{case["id"]}.json'
        if path.is_file():
            value=json.loads(path.read_text())
            if (value['case']!=case['id'] or value['generation_caption']!=case['generation_caption']
                    or not isinstance(value['phys_law'],str) or not value['phys_law'].strip()):
                raise ValueError('Preserve law text only when it matches the actual expanded request')
        else:pending.append(case)
    if args.describe:
        print(json.dumps(dict(cases=60,already_prepared=60-len(pending),pending=len(pending),
            videos_or_scores_used=False,Qwen_parameter_updates=False,API_calls=False)));return
    gpu_guard()
    if not pending:return
    import torch
    from transformers import AutoTokenizer,Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(cfg['paths']['qwen_checkpoint'],local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained(cfg['paths']['qwen_checkpoint'],
        torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True)
    model.eval().requires_grad_(False)
    for index,case in enumerate(pending,1):
        rendered=tokenizer.apply_chat_template([dict(role='user',
            content=TASK+'\nRequested video:\n'+case['generation_caption'])],
            tokenize=False,add_generation_prompt=True)
        inputs=tokenizer(rendered,return_tensors='pt',add_special_tokens=False).to('cuda')
        with torch.inference_mode():
            generated=model.generate(**inputs,max_new_tokens=512,do_sample=False,
                top_k=None,top_p=None,temperature=None,use_cache=True,pad_token_id=tokenizer.eos_token_id)
        response=generated[0,inputs['input_ids'].shape[1]:]
        text=tokenizer.decode(response,skip_special_tokens=True).strip()
        endings=model.generation_config.eos_token_id
        endings={endings} if isinstance(endings,int) else set(endings or [])
        if not text or (len(response)==512 and int(response[-1]) not in endings):
            raise ValueError(f'{case["id"]}: physical explanation is empty or unfinished')
        save_json(destination/f'{case["id"]}.json',dict(case=case['id'],
            original_caption=case['caption'],generation_caption=case['generation_caption'],phys_law=text,
            source='frozen local Qwen, text-only requested video',model=cfg['paths']['qwen_checkpoint'],
            Qwen_parameter_updates=False,API_calls=False,video_or_evaluator_input=False))
        print(f'Physical explanation {index}/{len(pending)} {case["id"]}',flush=True)
    del model;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
