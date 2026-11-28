"""Two-GPU FULL_SHARD training for the independent R20IT6.5 block-difference variant."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.distributed import all_gather_object, all_reduce, barrier, destroy_process_group, init_process_group
from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP, FullOptimStateDictConfig,
                                    FullStateDictConfig, MixedPrecision, ShardingStrategy, StateDictType)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap  # noqa: F401
from physical_content.conditioning import training_inputs
from physical_content.data import TrainingData
from physical_content.model import PhysicalModel
from physical_content.process_supervision import process_loss
from physical_content.structural_route import patch_target
from physical_content.supervision import generation_loss
from physical_content.teacher import CachedReasoning
from physical_content.objectives import process_noise_weight
from runtime import source_contract
from train import lr_multiplier


class TrainingForward(nn.Module):
    """All trainable source preparation must execute inside the FSDP forward."""
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, noisy, sigma, evidence, text, times, target):
        content = self.core.prepare_content(evidence, text, video_times=times)
        return self.core(noisy, sigma, content, supervision=target)


def distributed_condition_schedule(train):
    """Pair ranks on each microstep so FSDP enters identical module collectives."""
    if train['condition_probabilities'] != {'joint': .95, 'text_only': .05}:
        raise ValueError('This two-rank schedule implements the declared 95/5 mixture')
    total = train['max_updates'] * train['gradient_accumulation']
    first_joint = train['interface_updates'] * train['gradient_accumulation']
    if total != 2400 or first_joint != 800:
        raise ValueError('Expected 2400 videos with 800 in the interface phase')
    starts = list(range(first_joint, total, 2))
    selected = random.Random(train['seed'] + 6505).sample(starts, 60)
    arms = ['joint'] * total
    for start in selected:
        arms[start] = arms[start + 1] = 'text_only'
    return tuple(arms)


def fsdp_wrap(core, device):
    options = dict(sharding_strategy=ShardingStrategy.FULL_SHARD,
                   mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
                                                    reduce_dtype=torch.float32,
                                                    buffer_dtype=torch.float32),
                   device_id=device, sync_module_states=True, use_orig_params=True,
                   limit_all_gathers=True)
    sites = set(core.injection_layers)
    for depth, block in enumerate(core.wan.blocks):
        if depth not in sites:
            core.wan.blocks[depth] = FSDP(block, **options)
    core.enhancement = FSDP(core.enhancement, **options)
    for site in core.physical_blocks:
        site.reader = FSDP(site.reader, **options)
        if site.execution is not None:
            site.execution = FSDP(site.execution, **options)
            site.difference = FSDP(site.difference, **options)
    return FSDP(TrainingForward(core), **options)


def objective(model, core, evidence, sample, text, sigma, noise, update):
    cfg = core.cfg['loss']
    noisy = (1 - sigma) * sample['latent'] + sigma * noise
    has_source = any(str(s).strip() for s in evidence.get('relations', []))
    route_weight = float(cfg['route_structure_weight'])
    target = (patch_target(sample['latent'], sample['valid'], core.wan.patch_size)
              if route_weight and has_source else None)
    prediction, extra = model(noisy, sigma, evidence, text, sample['times'], target)
    generation, terms = generation_loss(prediction, noise, sample['latent'], sample['valid'],
                                        't2v', **cfg['generation'])
    process = generation.new_zeros(())
    if has_source:
        process, _ = process_loss(noisy - sigma * prediction, sample['latent'], sample['valid'],
            spatial_cell=cfg['spatial_cell'], temporal_cell=cfg['temporal_cell'],
            temporal_gaps=cfg['temporal_gaps'], relation_cells=cfg['relation_cells'],
            query_chunk=cfg['state_query_chunk'], energy_floor=cfg['state_energy_floor'],
            spatial_weight=cfg['spatial_weight'], temporal_weight=cfg['temporal_weight'],
            relation_weight=cfg['relation_weight'])
    ramp = min(1., update / cfg['auxiliary_warmup'])
    weighted_process = ramp * cfg['process_weight'] * process_noise_weight(sigma, cfg) * process
    weighted_route = ramp * route_weight * 4 * sigma * (1 - sigma) * extra['route_structure']
    total = generation + weighted_process + weighted_route
    if not bool(torch.isfinite(total)):
        raise FloatingPointError('Nonfinite FSDP objective')
    readings = {key: float(value.detach()) for key, value in
                dict(generation=generation, fm=terms['fm'], tail=terms['tail'],
                     process=process, weighted_process=weighted_process,
                     weighted_route=weighted_route).items()}
    for depth, row in extra['writes'].items():
        for key, value in row.items():
            readings[f'layer{depth}_{key}'] = float(value.detach())
    return total, readings


def clip_roles(optimizer, maximum, device):
    by_role = {}
    for group in optimizer.param_groups:
        by_role.setdefault(group['role'], []).extend(group['params'])
    norms = {}
    for role, params in by_role.items():
        squared = torch.zeros((), device=device, dtype=torch.float64)
        for param in params:
            if param.grad is not None:
                squared += param.grad.detach().double().square().sum()
        all_reduce(squared)
        norm = squared.sqrt()
        if not bool(torch.isfinite(norm)):
            raise FloatingPointError(f'Nonfinite FSDP gradient in {role}')
        multiplier = min(1., maximum / (float(norm) + 1e-12))
        if multiplier < 1.:
            for param in params:
                if param.grad is not None:
                    param.grad.mul_(multiplier)
        norms[role] = float(norm)
    return norms


def save(model, core, optimizer, run, update, cursor, rank, world, *, dry_run=False):
    rng = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), python=random.getstate())
    all_rng = [None] * world
    all_gather_object(all_rng, rng)
    state_options = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    optim_options = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_options, optim_options):
        full = model.state_dict()
        optim = FSDP.optim_state_dict(model, optimizer)
    if rank == 0:
        learned = {name.removeprefix('core.'): value for name, value in full.items()
                   if name.startswith('core.') and name.removeprefix('core.') in core.learned_names}
        if set(learned) != set(core.learned_names):
            raise RuntimeError('FSDP checkpoint is missing trained parameters')
        record = dict(config=core.cfg, model=learned, constants=core.constants(),
                      optimizer=optim, update=update, cursor=cursor, rng=all_rng,
                      source_layers=list(core.injection_layers), lora_targets=core.video_lora_targets,
                      source_contract=source_contract(core.cfg))
        if not dry_run:
            temp = run / 'checkpoint.tmp.pt'
            torch.save(record, temp)
            os.replace(temp, run / 'latest.pt')
            if update == core.cfg['train']['max_updates']:
                os.link(run / 'latest.pt', run / f'step{update:04d}.pt')
    barrier(device_ids=[torch.cuda.current_device()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    rank, local_rank, world = (int(os.environ[name]) for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE'))
    if world != 2 or torch.cuda.device_count() != 2:
        raise RuntimeError('This experiment requires two visible GPUs and two FSDP ranks')
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    name = torch.cuda.get_device_name(device).upper().replace(' ', '')
    capacity = torch.cuda.get_device_properties(device).total_memory
    if not ((('A6000' in name or 'RTX6000ADA' in name) and capacity >= 44 * 2**30)
            or ('A100' in name and capacity >= 38 * 2**30)):
        raise RuntimeError(f'Expected two A100 40 GiB or A6000 48 GiB GPUs, received {name}')
    init_process_group('nccl', device_id=device)
    try:
        torch.set_num_threads(4)
        torch.manual_seed(cfg['train']['seed'])
        torch.cuda.manual_seed(cfg['train']['seed'])
        random.seed(cfg['train']['seed'] + rank)
        if cfg['version'] != 'R20IT6_5-DIFF-FSDP' or cfg['loss']['process_gradient_scope'] != 'all_trainable':
            raise ValueError('FSDP source contract differs from the declared variant')
        if (cfg['train']['max_updates'], cfg['train']['interface_updates'],
                cfg['train']['gradient_accumulation']) != (600, 200, 4):
            raise ValueError('Expected 200+400 updates and four global videos per update')
        data = TrainingData(cfg)
        arms = distributed_condition_schedule(cfg['train'])
        teacher = CachedReasoning(cfg)
        print(json.dumps(dict(kind='rank_ready', rank=rank, gpu=name)), flush=True)
        run = Path(cfg['paths']['run_dir'])
        if rank == 0:
            if (run / 'latest.pt').exists() and args.resume is None and not args.preflight:
                raise FileExistsError('This run already has a checkpoint; resume explicitly')
            run.mkdir(parents=True, exist_ok=True)
            configuration = run / 'config.json'
            if configuration.exists() and json.loads(configuration.read_text()) != cfg:
                raise ValueError('Existing run configuration differs from this source')
            configuration.write_text(json.dumps(cfg, ensure_ascii=False, indent=2))
        barrier(device_ids=[local_rank])
        if rank == 0:
            print(json.dumps(dict(kind='loading_model')), flush=True)
        core = PhysicalModel(cfg, device=str(device)).train()
        if rank == 0:
            print(json.dumps(dict(kind='model_loaded')), flush=True)
        if args.resume:
            record = torch.load(args.resume, map_location='cpu', weights_only=False, mmap=True)
            core.restore_weights(record)
        else:
            record = None
        groups = core.optim_groups()
        parameter_ids = {id(param) for group in groups for param in group['params']}
        model = fsdp_wrap(core, device)
        if rank == 0:
            print(json.dumps(dict(kind='fsdp_wrapped')), flush=True)
        after_ids = {id(param) for param in model.parameters()}
        if not parameter_ids <= after_ids:
            raise RuntimeError('FSDP changed trainable Parameter identities; optimizer grouping is invalid')
        optimizer = torch.optim.AdamW(groups, betas=(.9, .999), eps=1e-8, foreach=False)
        completed = int(record['update']) if record else 0
        if record:
            full_optim = FSDP.optim_state_dict_to_load(model, optimizer, record['optimizer'])
            optimizer.load_state_dict(full_optim)
            torch.set_rng_state(record['rng'][rank]['cpu'])
            torch.cuda.set_rng_state(record['rng'][rank]['cuda'])
            random.setstate(record['rng'][rank]['python'])
            if int(record['cursor']) != 4 * completed:
                raise ValueError('Resume cursor does not match global update count')
            del record, full_optim
        if completed == cfg['train']['max_updates']:
            if rank == 0:
                final = run / f'step{completed:04d}.pt'
                if not final.exists():
                    os.link(run / 'latest.pt', final)
            barrier(device_ids=[local_rank])
            return
        updates = ([1, 2, 201, 202, 203] if args.preflight else
                   range(completed + 1, cfg['train']['max_updates'] + 1))
        for update in updates:
            begin = time.monotonic()
            for group in optimizer.param_groups:
                role = group['role']
                group['lr'] = cfg['train']['peak_lrs'][role] * lr_multiplier(cfg, role, update)
            optimizer.zero_grad(set_to_none=True)
            averages = {}
            for micro in range(2):
                cursor = (update - 1) * 4 + micro * 2 + rank
                sample = data.get(cursor, device=str(device))
                draw = torch.rand(2, generator=torch.Generator().manual_seed(cfg['train']['seed'] * 1000003 + cursor))
                sigma = (cfg['train']['sigma_min'] + (cfg['train']['sigma_max'] - cfg['train']['sigma_min']) * draw[1]).to(device)
                noise = torch.randn(sample['latent'].shape, device=device,
                    generator=torch.Generator(device=device).manual_seed(cfg['train']['seed'] * 2000003 + cursor))
                arm = ('text_only' if update == 203 else 'joint') if args.preflight else arms[cursor]
                evidence, text = training_inputs(teacher, sample, arm)
                with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                    total, terms = objective(model, core, evidence, sample, text, sigma, noise, update)
                (total / 2).backward()
                for key, value in terms.items():
                    averages[key] = averages.get(key, 0.) + value / 2
                del sample, evidence, text, noise, total
            if update <= cfg['train']['interface_updates']:
                # A zero LR alone would still accumulate Adam moments for LoRA.
                # Remove those gradients so phase two starts with fresh moments.
                for group in optimizer.param_groups:
                    if group['role'] == 'wan_video_lora':
                        for param in group['params']:
                            param.grad = None
            norms = clip_roles(optimizer, cfg['train']['grad_clip_per_group'], device)
            if args.preflight and update in (2, 202):
                if not any(averages.get(f'layer{depth}_conditioned_block_difference_rms', 0.) > 1e-10
                           for depth in cfg['model']['difference_layers']):
                    raise RuntimeError('The physical-minus-Wan difference did not become active')
                if norms['physics_write'] <= 0 or norms['physics_block'] <= 0:
                    raise RuntimeError('Differential adapters or physical copy have no gradient')
            optimizer.step()
            if rank == 0:
                phase = 'physical_generation' if update <= 200 else 'joint'
                if update <= 2 or update % 10 == 0 or update in (200, 201, 600):
                    bar = '█' * round(20 * update / 600) + '·' * (20 - round(20 * update / 600))
                    print(f'[{bar}] {update}/600 ({100*update/600:.1f}%) {phase} '
                          f'FM={averages["fm"]:.4f} tail={averages["tail"]:.4f} '
                          f'process={averages["weighted_process"]:.4f}', flush=True)
                    print(json.dumps(dict(kind='train', update=update, phase=phase,
                                          seconds=time.monotonic() - begin,
                                          peak_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                                          gradients=norms, **averages)), flush=True)
            if not args.preflight and (update % cfg['train']['save_every'] == 0 or update == 600):
                save(model, core, optimizer, run, update, update * 4, rank, world)
            if rank == 0 and not args.preflight:
                (run / 'status.json').write_text(json.dumps(dict(status='complete' if update == 600 else 'training',
                                                                  update=update, cursor=update * 4)))
        if args.preflight:
            save(model, core, optimizer, run, 203, 812, rank, world, dry_run=True)
        if args.preflight and rank == 0:
            print(json.dumps(dict(kind='preflight_complete', updates=list(updates),
                                  peak_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                                  checkpoint_saved=False)), flush=True)
    finally:
        destroy_process_group()


if __name__ == '__main__':
    main()
