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
    if cfg['version']!='R20IT6.3-contextual-ffn-v3':raise ValueError('Wrong revision')
    gpu=gpu_guard();torch.set_num_threads(4);torch.manual_seed(6226)
    print(json.dumps(dict(kind='full_size_start',gpu=gpu,revision=cfg['version'],weights_saved=False)),flush=True)
    model=PhysicalModel(cfg).train();model.set_phase(129)
    data=TrainingData(cfg);teacher=Teacher(cfg);sample=data.get(0);evidence=teacher.input(sample)
    # Exact official-depth initialization; main LoRA wraps base matrices.
    for depth,physical in zip(model.injection_layers,model.physical_blocks):
        native=model.wan.blocks[depth]
        original=dict(native.self_attn.named_parameters())
        for name,param in (physical.temporal.attention.named_parameters() if physical.execution_enabled else []):
            key=name
            if key not in original:
                prefix,suffix=key.rsplit('.',1);key=prefix+'.base.'+suffix
            torch.testing.assert_close(param,original[key].float(),atol=0,rtol=0)
            assert param.data_ptr()!=original[key].data_ptr()
        for name in ('q','k','v','o','norm_q','norm_k'):
            for sub,param in getattr(physical.reader,name).named_parameters():
                torch.testing.assert_close(param,dict(getattr(native.cross_attn,name).named_parameters())[sub].float(),atol=0,rtol=0)
            if physical.execution_enabled:
                for sub,param in getattr(physical.context_reader,name).named_parameters():
                    torch.testing.assert_close(param,dict(getattr(native.cross_attn,name).named_parameters())[sub].float(),atol=0,rtol=0)
                    assert param.data_ptr()!=dict(getattr(physical.reader,name).named_parameters())[sub].data_ptr()
    sigma=torch.tensor(.5,device='cuda');noise=torch.randn_like(sample['latent'])
    begin=time.monotonic()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        content=model.prepare_content(evidence,sample['text'],video_times=sample['times'])
        initial,_=model(.5*(sample['latent']+noise),sigma,content)
        native,_=model(.5*(sample['latent']+noise),sigma,content,mode='off')
        initial_error=float((initial-native).square().mean().sqrt()/native.square().mean().sqrt().clamp_min(1e-8))
        if initial_error>0.01:raise ValueError(f'Initial BF16 equivalent attention differs: {initial_error}')
    del content,initial,native
    optimizer=torch.optim.AdamW(model.optim_groups(),betas=(.9,.999),eps=1e-8,foreach=False)
    records=[]
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        text_only=step==1
        sigma=torch.tensor((.2,.5,.8,.35)[step],device='cuda')
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            losses=backward_micro(model,evidence,sample,sample['text'],
                sigma,noise,129,1,physical_present=not text_only)
        norms={g['name']:float(torch.nn.utils.clip_grad_norm_(g['params'],1.,error_if_nonfinite=True)) for g in optimizer.param_groups}
        records.append(dict(step=step+1,text_only=text_only,sigma=float(sigma),losses=losses,gradients=norms))
        optimizer.step()
        print(json.dumps(dict(kind='disposable_update',step=step+1,sigma=float(sigma),
            generation=losses['generation'],process=losses['process'],
            peak_gib=torch.cuda.max_memory_allocated()/2**30)),flush=True)
    required=['enhancement.seed','enhancement.word_update.weight','detail_head.conv1.weight',
        'detail_head.conv2.weight','detail_head.out.weight','detail_head.schedule.coefficients']
    for index,physical in enumerate(model.physical_blocks):
        names=['reader.q.weight','reader.k.weight','reader.v.weight','reader.o.weight',
               'reader.time_query.weight','local.conv.weight','schedule.coefficients']
        if physical.routing_enabled:names+=['route_query.weight','route_key.weight']
        if physical.execution_enabled:names+=['ffn_update.weight','condition.weight','visual.weight',
            'temporal.attention.q.weight','temporal.attention.v.weight',
            'temporal.query_condition.weight','temporal.key_condition.weight',
            'context_reader.q.weight','context_reader.k.weight','context_reader.v.weight',
            'context_reader.o.weight','context_reader.time_query.weight','context_reader.context_query.weight']
        required.extend(f'physical_blocks.{index}.'+name for name in names)
    named=dict(model.named_parameters())
    gradients={n:float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in required}
    if min(gradients.values())<=0:raise ValueError('Intended execution path has no gradient')
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        _,terms=objective_terms(model,evidence,sample,sample['text'],sigma,noise,129)
    probes=['enhancement.word_update.weight','physical_blocks.2.context_reader.v.weight',
        'physical_blocks.2.ffn_update.weight','physical_blocks.2.temporal.attention.q.weight',
        'physical_blocks.1.route_query.weight','detail_head.out.weight']
    measured={}
    for name in ('generation','weighted_process'):
        gs=torch.autograd.grad(terms[name],[named[n] for n in probes],allow_unused=True,retain_graph=name!='weighted_process')
        measured[name]={n:float(g.norm()) if g is not None else 0. for n,g in zip(probes,gs)}
    report=dict(status='passed',revision=cfg['version'],scope='disposable full-size code integration',
        gpu=gpu,seconds=time.monotonic()-begin,peak_gib=torch.cuda.max_memory_allocated()/2**30,
        source_layers=list(model.injection_layers),routing_layers=list(model.routing_layers),
        parameter_count=sum(named[n].numel() for n in model.learned_names),initial_native_relative_error=initial_error,
        gradients=gradients,objective_gradients=measured,iterations=records,
        quality_improvement_proven=False,weights_saved=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('gradients','iterations')}),flush=True)


if __name__=='__main__':main()
