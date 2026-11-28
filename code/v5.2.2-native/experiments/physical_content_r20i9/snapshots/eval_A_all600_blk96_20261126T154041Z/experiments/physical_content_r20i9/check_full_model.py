"""Disposable full-size IT9 checks on official local foundations, not quality proof."""
import argparse
import gc
import json
from pathlib import Path
import random
import sys
import tempfile
import time

import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i9.physical_content.factory import build_runtime, validate_config
from experiments.physical_content_r20i9.physical_content.conditions import source_condition, swap_reasoning
from experiments.physical_content_r20i9.runtime import TrainingSession
from experiments.physical_content_r20i9.sampling import sample
from experiments.physical_content_r20i9.physical_content.objectives import video_objective
from experiments.physical_content_r20i7.physical_content.data import TrainingData,CachedReasoning
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from experiments.physical_content_r20i7.runtime import gpu_guard

def check_initial_copies(model):
    """Compare actual same-depth initializers, not only tensor dimensions."""
    for depth, site in zip(model.sites, model.physical_sites):
        native = model.wan.blocks[depth]
        for current, original in ((site.ffn.up.weight, native.ffn[0].base.weight),
                                  (site.ffn.down.weight, native.ffn[2].base.weight)):
            torch.testing.assert_close(current, original.float(), atol=0, rtol=0)
            if current.data_ptr() == original.data_ptr():
                raise ValueError('A physical FFN shares mutable native weight storage')
        for name in ('q', 'k', 'v', 'o'):
            current, original = getattr(site.reader, name), getattr(native.cross_attn, name)
            original = getattr(original, 'base', original)
            torch.testing.assert_close(current.weight, original.weight.float(), atol=0, rtol=0)

def checkpoint_roundtrip(session, directory):
    """Exercise the real disk format without retaining a formal initializer."""
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='discarded_resume_probe_', dir=directory) as temporary:
        path = Path(temporary)/'probe.pt'
        torch.save(session.record(), path)
        # This disposable probe lives on NAS. Do not mmap a file which is
        # unlinked on leaving this scope: open mappings can leave .nfs files
        # and make TemporaryDirectory cleanup fail despite a correct resume.
        saved = torch.load(path, map_location='cpu', weights_only=True)
        name = session.model.learned_names[0]
        with torch.no_grad():
            session.named[name].flatten()[0].add_(.125)
        session.optimizer.zero_grad(set_to_none=True)
        session.optimizer.state.clear()
        session.completed, session.cursor = 0, 0
        torch.rand(3, device='cuda'); random.random()
        session.restore(saved)
        for name, value in saved['model']['parameters'].items():
            torch.testing.assert_close(session.named[name].detach().cpu(), value, atol=0, rtol=0)
        if (session.completed, session.cursor) != (saved['update'], saved['cursor']):
            raise ValueError('The real resume did not restore its training cursor')
        if not torch.equal(torch.get_rng_state(), saved['torch_rng']):
            raise ValueError('CPU random state was not restored')
        if random.getstate() != saved['python_rng']:
            raise ValueError('Python random state was not restored')
        if any(not torch.equal(a, b) for a, b in zip(
                torch.cuda.get_rng_state_all(), saved['cuda_rng'])):
            raise ValueError('CUDA random states were not restored')
        count = 0
        for state in session.optimizer.state.values():
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                if key not in state or not bool(torch.isfinite(state[key]).all()):
                    raise ValueError('An optimizer state did not restore finite values')
            count += 1
        if count != len(saved['optimizer']['state']):
            raise ValueError('An optimizer parameter state was lost on resume')
        del saved
    return dict(disk_model_optimizer_rng_restored=True, optimizer_states=count,
                full_size_next_update_replayed=False, temporary_probe_removed=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--describe',action='store_true')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text());validate_config(cfg)
    if (cfg['model']['wan_width'],cfg['model']['qwen_width'],cfg['model']['metaqueries']) != (3072,4096,64):
        raise ValueError('This entry checks the actual full-size Wan/Qwen/64MQ foundations')
    if args.describe:
        print(json.dumps(dict(schema=cfg['version'],actual_discarded_updates=3,
            update_labels=[1,2,201],original_samples=1600,batch=4,
            formal_training_started=False,full_foundations_loaded=False,
            Qwen_weight_updates=False,check_weights_retained=False)));return
    if args.output.exists():raise FileExistsError('Preserve previous full-size evidence')
    gpu=gpu_guard()
    torch.set_num_threads(4);torch.manual_seed(cfg['train']['seed'])
    random.seed(cfg['train']['seed']);torch.cuda.manual_seed_all(cfg['train']['seed'])
    began=time.monotonic()
    print(f'IT9 full-size check on {gpu}; all check weights will be discarded.',flush=True)
    model,tokenizer=build_runtime(cfg);model.train();check_initial_copies(model)
    if len(model.extractor.foundation.layers)!=36:
        raise ValueError('The real frozen Qwen foundation must have36 layers')
    for depth,module in zip(model.association_sites,model.associations):
        native=model.wan.blocks[depth].self_attn.q.base.weight
        torch.testing.assert_close(module.query.weight,native.float(),atol=0,rtol=0)
        if module.query.weight.data_ptr()==native.data_ptr():
            raise ValueError('Independent physical association aliases native query storage')
    data,evidence=TrainingData(cfg),CachedReasoning(cfg)
    stored=torch.load(cfg['paths']['unconditional_text_cache'],map_location='cpu',weights_only=True)
    null_text=stored['null_text'].float().to('cuda');del stored
    session=TrainingSession(model,cfg['train'],cfg['loss'],data,evidence,tokenizer,null_text)
    initial=data.get(0)
    if tuple(initial['latent'].shape)!=(1,48,21,30,52):
        raise ValueError('Check the actual81-frame full-video Wan2.2 geometry')
    condition=source_condition(evidence.input(initial))
    if session.physical_knowledge is not None:
        condition,_,_=session.physical_knowledge.attach(condition,initial)
    null_condition=source_condition(evidence.input(initial,drop=True))
    seconds=float(initial['times'][0,-1]-initial['times'][0,0])
    tokens=tokenizer(condition,target_request=initial['caption'],presentation_seconds=seconds)
    noise=torch.randn_like(initial['latent']);task=flow_task(initial['latent'],noise,.5)
    def prepare(mode='normal',source=condition,source_tokens=tokens):
        return model.prepare_content(source,initial['text'],video_times=initial['times'],
            target_request=initial['caption'],source_tokens=source_tokens,mode=mode)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        physical=model(task.noisy,.5,prepare())
        length=21*15*26
        native=model.wan([task.noisy[0]],torch.full((1,length),500.,device='cuda'),
                         [initial['text'][0]],length)[0][None]
        native_error=float((physical-native).abs().max())
        torch.testing.assert_close(physical,native,atol=0,rtol=0)
    del physical,native,task
    rows=[];named=session.named
    for label in (1,2,201):
        if label==201:session.completed,session.cursor=200,800
        started=time.monotonic();row=session.step();torch.cuda.synchronize()
        row['seconds']=time.monotonic()-started
        required=('native_video_lora','source_read') if label==1 else tuple(cfg['train']['peak_lrs'])
        if not all(row['gradients'][name]>0 for name in required):
            raise ValueError('An actual learned role receives no full-video loss gradient')
        if label>1:
            for index in range(len(model.sites)):
                for name in (f'enhancements.{index}.q.weight',
                    f'physical_sites.{index}.reader.content.weight',
                    f'physical_sites.{index}.reader.v.weight',f'physical_sites.{index}.reader.o.weight',
                    f'physical_sites.{index}.ffn.up.weight',f'associations.{index}.query.weight'):
                    grad=named[name].grad
                    if grad is None or not bool(torch.isfinite(grad).all()) or not bool(grad.norm()>0):
                        raise ValueError('Intended full-size path does not actually learn: '+name)
        if any(p.grad is not None or p.requires_grad for p in model.extractor.foundation.parameters()):
            raise ValueError('Original Qwen weights were inadvertently trained')
        rows.append(row)
        print(f'Discarded check update {len(rows)}/3 (phase label {label}): {row["seconds"]:.1f}s',flush=True)
    model.zero_grad(set_to_none=True)
    resume=checkpoint_roundtrip(session,args.output.parent);gc.collect()
    selected_names=('extractor.physical_queries','extractor.contextual_queries','enhancements.0.q.weight',
        'physical_sites.0.reader.content.weight','physical_sites.0.reader.v.weight',
        'physical_sites.0.ffn.up.weight','associations.0.query.weight',
        'wan.blocks.0.self_attn.v.lora_b')
    selected=[named[n] for n in selected_names];calibration=[]
    for sigma in (.1,.5):
        task=flow_task(initial['latent'],noise,sigma)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            prediction=model(task.noisy,sigma,prepare())
            _,terms=video_objective(prediction,task,initial['latent'],initial['valid'],update=32,
                process_weight=cfg['loss']['process']['weight'],
                process_warmup=cfg['loss']['process']['warmup_updates'])
        generation=torch.autograd.grad(terms['generation'],selected,retain_graph=True)
        process=torch.autograd.grad(terms['weighted_process'],selected)
        gradients={}
        for name,g,p in zip(selected_names,generation,process):
            ng,np=g.norm(),p.norm()
            if not bool(torch.isfinite(g).all() and torch.isfinite(p).all() and ng>0 and np>0):
                raise ValueError('A real full-size objective misses the actual path: '+name)
            gradients[name]=dict(generation_norm=float(ng),process_norm=float(np),ratio=float(np/ng))
        calibration.append(dict(sigma=sigma,gradients=gradients))
        del prediction,terms,generation,process,task
    model.zero_grad(set_to_none=True)
    null_task=flow_task(initial['latent'],noise,.5)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        null=model.prepare_content(null_condition,null_text,video_times=initial['times'],target_request='')
        null_prediction=model(null_task.noisy,.5,null)
        null_loss,_=video_objective(null_prediction,null_task,initial['latent'],initial['valid'],
                                   update=32,physical_present=False)
    null_loss.backward()
    if not bool(named['wan.blocks.0.self_attn.v.lora_b'].grad.norm()>0):
        raise ValueError('The actual empty-string CFG branch does not update native visual LoRA')
    if any(p.grad is not None for name,p in named.items() if not name.startswith('wan.')):
        raise ValueError('The actual joint-null branch incorrectly trains physical/source parameters')
    model.zero_grad(set_to_none=True)
    del null_task,null_prediction,null_loss,null
    model.eval()
    changes={};source_statistics=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        task=flow_task(initial['latent'],noise,.5)
        content=prepare();baseline=model(task.noisy,.5,content)
        for addresses,physical,_ in content['source']:
            source_statistics.append(dict(word_content_rms=float(physical.square().mean().sqrt()),
                across_word_rms=float((physical-physical.mean(1,keepdim=True)).square().mean().sqrt())))
        del content
        for mode in ('off','source_mean_values','phys_law_off','physical_iterations_off',
                     'physical_vo_initial','physical_context_mean','physical_association_off'):
            if mode=='phys_law_off' and not model.physical_knowledge_enabled:continue
            controlled=model(task.noisy,.5,prepare(mode))
            difference=float((controlled-baseline).square().mean().sqrt())
            if not difference>0:raise ValueError('Full-size intervention has no actual numerical effect: '+mode)
            changes[mode]=difference;del controlled
        donor=source_condition(evidence.input(data.get(1)))
        swapped=swap_reasoning(condition,donor)
        swapped_tokens=tokenizer(swapped,target_request=initial['caption'],presentation_seconds=seconds)
        controlled=model(task.noisy,.5,prepare(source=swapped,source_tokens=swapped_tokens))
        changes['reasoning_swapped']=float((controlled-baseline).square().mean().sqrt())
        if not changes['reasoning_swapped']>0:raise ValueError('Clean reasoning swap has no numerical effect')
        del controlled,baseline,task
        null=model.prepare_content(null_condition,null_text,video_times=initial['times'],target_request='')
        if null['source'] is not None:raise ValueError('Joint-null incorrectly executes physical conditions')
        latent=sample(model,noise,condition,null_condition,initial['text'],null_text,
            dict(steps=2,shift=5.,cfg=5.),video_times=initial['times'],
            target_request=initial['caption'],tokenizer=tokenizer)
        if not bool(torch.isfinite(latent).all()):raise ValueError('Actual full-size CFG sample is nonfinite')
    report=dict(status='full_whole_R_law_private_FFN_integration_passed',schema=cfg['version'],
        runtime_configuration=cfg,
        phys_law_enabled=model.physical_knowledge_enabled,
        training_law_samples=sum(session.law_arms),
        actual_gpu=gpu,elapsed_seconds=time.monotonic()-began,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,learned_parameters=sum(named[n].numel() for n in model.learned_names),
        original1600_batch4=True,actual_discarded_updates=3,phase_labels_not201_updates=True,
        Qwen_weights_not_trained=True,initial_native_max_error=native_error,
        all_five_physical_VO_FFN_enhancement_association_paths_learn=True,
        actual_empty_string_CFG_branch_updates_native_only=True,
        generation_updates=rows,process_gradients=calibration,source_statistics=source_statistics,
        inference_control_prediction_rms_changes=changes,full_size_two_step_CFG_finite=True,
        checkpoint_roundtrip=resume,check_weights_retained=False,formal_training_started=False,
        video_quality_or_metrics_proven=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','actual_gpu','peak_gib','learned_parameters')},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
