"""Disposable full-size training integration; never saves trained weights."""
import argparse
import json
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap
from runtime import gpu_guard
from physical_content.data import TrainingData,SourcePairs
from physical_content.model import PhysicalModel
from physical_content.teacher import Teacher
from physical_content.objectives import backward_micro,objective_terms


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    gpu=gpu_guard();torch.set_num_threads(4);torch.manual_seed(6206)
    print(json.dumps(dict(stage='fullsize_integration',gpu=gpu)),flush=True)
    model=PhysicalModel(cfg).train();model.set_phase(129)
    data=TrainingData(cfg);pairs=SourcePairs(cfg['paths']['pair_manifest'],data)
    teacher=Teacher(cfg);sample=data.get(0)
    evidence=teacher.input(sample);negative=teacher.input(pairs.donor(sample['id'],0))
    # Verify full-size depth ownership before optimizer changes, including
    # unwrapped official visual operators under the main LoRA.
    for depth,physical in zip(model.injection_layers,model.physical_blocks):
        original=dict(model.wan.blocks[depth].named_parameters())
        for name,param in physical.native.named_parameters():
            key=name
            if key not in original:
                prefix,suffix=key.rsplit('.',1);key=prefix+'.base.'+suffix
            torch.testing.assert_close(param,original[key].float(),atol=0,rtol=0)
            assert param.data_ptr()!=original[key].data_ptr()
    sigma=torch.tensor(.5,device='cuda');noise=torch.randn_like(sample['latent'])
    begin=time.monotonic()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        content=model.prepare_content(evidence,sample['text'])
        initial,_=model(.5*(sample['latent']+noise),sigma,content)
        native,_=model(.5*(sample['latent']+noise),sigma,content,mode='off')
        torch.testing.assert_close(initial,native,rtol=0,atol=0)
        official=model.wan([(.5*(sample["latent"]+noise))[0]], sigma.reshape(1)*1000,
            [sample["text"][0].to(torch.bfloat16)], seq_len=32760)[0][None]
        torch.testing.assert_close(native,official,rtol=0,atol=0)
        del official
    del content,initial,native
    optimizer=torch.optim.AdamW(model.optim_groups(),betas=(.9,.999),eps=1e-8,foreach=False)
    records=[]
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            losses=backward_micro(model,evidence,negative,sample,sample['text'],sigma,noise,129,1)
        norms={group['name']:float(torch.nn.utils.clip_grad_norm_(group['params'],1.,error_if_nonfinite=True))
               for group in optimizer.param_groups}
        records.append(dict(step=step+1,losses=losses,gradient_norms=norms))
        optimizer.step()
    required=['enhancement.seed','enhancement.word_update.weight']
    for index in range(5):
        required.extend(f'physical_blocks.{index}.'+name for name in
            ('reader.q.weight','reader.k.weight','reader.v.weight','reader.o.weight',
             'query_update.weight','key_update.weight','local.conv.weight','ffn_update.weight',
             'native.cross_attn.q.weight','native.ffn.0.weight'))
    named=dict(model.named_parameters())
    gradients={n:float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in required}
    if min(gradients.values())<=0:raise ValueError('An intended physical execution path has no gradient')
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        _,terms=objective_terms(model,evidence,negative,sample,sample['text'],sigma,noise,129)
    probes=['enhancement.word_update.weight','physical_blocks.2.reader.v.weight',
            'physical_blocks.2.ffn_update.weight','physical_blocks.2.native.ffn.0.weight']
    measured={}
    for name in ('generation','weighted_read','weighted_process'):
        parts=torch.autograd.grad(terms[name],[named[n] for n in probes],allow_unused=True,
                                 retain_graph=name!='weighted_process')
        measured[name]={n:float(g.norm()) if g is not None else 0. for n,g in zip(probes,parts)}
    result=dict(status='passed',scope='full-size disposable integration; not a trained candidate or quality evaluation',
        revision=cfg['version'],gpu=gpu,seconds=time.monotonic()-begin,peak_gib=torch.cuda.max_memory_allocated()/2**30,
        source_layers=list(model.injection_layers),initial_native_error=0.,gradients=gradients,
        parameter_count=sum(named[n].numel() for n in model.learned_names),iterations=records,
        objective_gradient_norms=measured,
        quality_improvement_proven=False,weights_saved=False)
    # Production sampler, VAE and writer smoke test: shapes/API, not quality.
    from sampling import sample as sample_video
    from physical_content.wan21_decoder import Wan21Decoder
    from infer import write_video
    null_evidence=teacher.input(sample,drop=True)
    null_text=torch.load(Path(cfg['paths']['cache'])/'base/null_text.pt',map_location='cpu',weights_only=True).float()[None].cuda()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        generated=sample_video(model,torch.randn(1,16,5,8,12,device='cuda'),evidence,null_evidence,
            sample['text'],null_text,dict(cfg['inference'],steps=2))
        decoder=Wan21Decoder(cfg)
        frames=decoder(generated)
    assert frames.shape==(17,3,64,96) and torch.isfinite(frames).all()
    rgb=((frames.permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_video(rgb,args.output.with_suffix('.smoke.mp4'),16)
    result['production_sampler_vae_writer_smoke']={'shape':list(frames.shape),'fps':16}
    result['official_native_forward_exact']=True
    result['latent_shape']=list(sample['latent'].shape)
    result['native_modulation_shape']=[1,6,1536]
    result['token_grid']=[21,30,52]
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('gradients','iterations')}),flush=True)


if __name__=='__main__':main()
