"""One disposable full-size integration; never saves candidate weights."""
import argparse
import json
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap
from runtime import gpu_guard
from physical_content.data import TrainingData
from physical_content.model import PhysicalModel
from physical_content.teacher import Teacher
from physical_content.objectives import backward_micro,objective_terms


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    if cfg['version']!='R20IT6.2-v1':raise ValueError('Wrong revision')
    gpu=gpu_guard();torch.set_num_threads(4);torch.manual_seed(6226)
    model=PhysicalModel(cfg).train();model.set_phase(129)
    data=TrainingData(cfg);teacher=Teacher(cfg);sample=data.get(0);evidence=teacher.input(sample)
    null=torch.load(Path(cfg['paths']['cache'])/'base/null_text.pt',map_location='cpu',weights_only=True).float()[None].cuda()
    # Exact official-depth initialization; main LoRA wraps base matrices.
    for depth,physical in zip(model.injection_layers,model.physical_blocks):
        native=model.wan.blocks[depth]
        original=dict(native.self_attn.named_parameters())
        for name,param in physical.temporal.attention.named_parameters():
            key=name
            if key not in original:
                prefix,suffix=key.rsplit('.',1);key=prefix+'.base.'+suffix
            torch.testing.assert_close(param,original[key].float(),atol=0,rtol=0)
            assert param.data_ptr()!=original[key].data_ptr()
        for name in ('q','k','v','o','norm_q','norm_k'):
            for sub,param in getattr(physical.reader,name).named_parameters():
                torch.testing.assert_close(param,dict(getattr(native.cross_attn,name).named_parameters())[sub].float(),atol=0,rtol=0)
    sigma=torch.tensor(.5,device='cuda');noise=torch.randn_like(sample['latent'])
    begin=time.monotonic()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        content=model.prepare_content(evidence,sample['text'])
        initial,_=model(.5*(sample['latent']+noise),sigma,content)
        native,_=model(.5*(sample['latent']+noise),sigma,content,mode='off')
        torch.testing.assert_close(initial,native,rtol=0,atol=0)
    del content,initial,native
    optimizer=torch.optim.AdamW(model.optim_groups(),betas=(.9,.999),eps=1e-8,foreach=False)
    records=[]
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        reasoning_only=step==1
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            losses=backward_micro(model,evidence,sample,null if reasoning_only else sample['text'],
                sigma,noise,129,1,caption_present=not reasoning_only)
        norms={g['name']:float(torch.nn.utils.clip_grad_norm_(g['params'],1.,error_if_nonfinite=True)) for g in optimizer.param_groups}
        records.append(dict(step=step+1,reasoning_only=reasoning_only,losses=losses,gradients=norms))
        optimizer.step()
    required=['enhancement.seed','enhancement.word_update.weight']
    for index,physical in enumerate(model.physical_blocks):
        required.extend(f'physical_blocks.{index}.'+name for name in
            ('reader.q.weight','reader.k.weight','reader.v.weight','reader.o.weight',
             'reader.time_query.weight','local.conv.weight','ffn_update.weight',
             'temporal.attention.q.weight','temporal.attention.v.weight',
             'temporal.query_condition.weight','temporal.key_condition.weight'))
        if physical.semantic_enabled:required.append(f'physical_blocks.{index}.semantic_value.weight')
    named=dict(model.named_parameters())
    gradients={n:float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in required}
    if min(gradients.values())<=0:raise ValueError('Intended execution path has no gradient')
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        _,terms=objective_terms(model,evidence,sample,sample['text'],sigma,noise,129)
    probes=['enhancement.word_update.weight','physical_blocks.2.reader.v.weight',
        'physical_blocks.2.ffn_update.weight','physical_blocks.2.temporal.attention.q.weight',
        'physical_blocks.1.semantic_value.weight']
    measured={}
    for name in ('generation','weighted_process'):
        gs=torch.autograd.grad(terms[name],[named[n] for n in probes],allow_unused=True,retain_graph=name=='generation')
        measured[name]={n:float(g.norm()) if g is not None else 0. for n,g in zip(probes,gs)}
    report=dict(status='passed',revision=cfg['version'],scope='disposable full-size code integration',
        gpu=gpu,seconds=time.monotonic()-begin,peak_gib=torch.cuda.max_memory_allocated()/2**30,
        source_layers=list(model.injection_layers),semantic_layers=list(model.semantic_layers),
        parameter_count=sum(named[n].numel() for n in model.learned_names),initial_native_error=0.,
        gradients=gradients,objective_gradients=measured,iterations=records,
        quality_improvement_proven=False,weights_saved=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('gradients','iterations')}),flush=True)


if __name__=='__main__':main()
