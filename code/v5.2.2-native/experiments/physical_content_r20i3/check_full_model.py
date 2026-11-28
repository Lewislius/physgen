"""One disposable full-size gradient/memory check before the fresh400 process."""
from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap
import torch
from physical_content.common import load_config, gpu_guard, atomic_json, design_hash
from physical_content.model import PhysicalModel
from physical_content.data import TrainingData
from physical_content.teacher import Teacher
from physical_content.objectives import backward_micro


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    gpu_guard(args.output.parent)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    started = time.monotonic()
    model = PhysicalModel(cfg)
    model.set_phase(0)
    assert not any(p.requires_grad for p in model.wan.parameters())
    # Full-size source-ownership audit before any optimizer step: the native
    # block copies and the shared C reader are the corresponding official
    # depth, never a layer-0 copy or a shared module.  The specific/value
    # additions must be exactly zero so the initial response is native.
    # PhysicalModel already verified the exact native block copies before the
    # main video LoRA was installed.  Here only the independent C reader's
    # source weights are re-checked against the corresponding text depth.
    for site, physical in zip(model.injection_layers, model.physical_blocks):
        native_text = model.wan.blocks[site].cross_attn
        torch.testing.assert_close(
            physical.conditioning.query.weight, native_text.q.weight.float(),
            atol=0, rtol=0)
        if native_text.q.bias is not None:
            torch.testing.assert_close(
                physical.conditioning.query.bias, native_text.q.bias.float(),
                atol=0, rtol=0)
        torch.testing.assert_close(
            physical.conditioning.key.weight, native_text.k.weight.float(),
            atol=0, rtol=0)
        torch.testing.assert_close(
            physical.conditioning.value.weight, native_text.v.weight.float(),
            atol=0, rtol=0)
        for name, module in (('specific_key', physical.conditioning.specific_key),
                             ('specific_value', physical.conditioning.specific_value),
                             ('query_update', physical.query_update),
                             ('key_update', physical.key_update),
                             ('value_update', physical.value_update)):
            if module.weight.any():
                raise AssertionError(f'{name} must start exactly zero at {site}')
        if physical.conditioning.video_to_content.weight.any():
            raise AssertionError('video_to_content must start exactly zero')
        if not torch.equal(physical.output.weight, torch.eye(physical.output.weight.shape[0],
                                                             device=physical.output.weight.device)):
            raise AssertionError('Physical output must start as identity')
        expected_gain = float(cfg['model']['write_gain_init'])
        if abs(float(physical.write_gain.detach()) - expected_gain) > 1e-6:
            raise AssertionError('Physical write gain differs from configuration')
        if not torch.equal(physical.read_norm.weight, torch.ones_like(physical.read_norm.weight)):
            raise AssertionError('Physical read norm must start at unit scale')
        if physical.read_norm.bias is not None:
            raise AssertionError('Physical read norm must be bias-free for exact zero C')
        for name in ('word_query', 'word_query_norm', 'word_key', 'word_value',
                     'word_query_update', 'word_key_update', 'word_time', 'word_local'):
            if hasattr(physical, name):
                raise AssertionError(f'Removed PWCA module still present: {name}')
    for left in range(len(model.physical_blocks)):
        for right in range(left + 1, len(model.physical_blocks)):
            for name in ('conditioning', 'native', 'output', 'query_update',
                         'key_update', 'value_update', 'read_norm', 'write_gain'):
                if getattr(model.physical_blocks[left], name) is \
                        getattr(model.physical_blocks[right], name):
                    raise AssertionError(
                        f'Physical modules are shared across depths: {left}/{right} {name}')
    # Exercise the most expensive, joint phase; none of these weights is saved.
    model.set_phase(cfg['train']['interface_updates'])
    opt = torch.optim.AdamW(model.optim_groups(), betas=(.9, .999), eps=1e-8, foreach=False)
    sequence = json.loads(Path(cfg['train']['sample_sequence']).read_text())
    # A nonempty positive condition exercises every reader. Empty inputs are
    # valid training cases but cannot establish key/query gradient coverage.
    sample = TrainingData(cfg).get(sequence['drop'].index(False))
    evidence = Teacher(cfg).input(sample)
    sigma, noise = torch.tensor(.5, device='cuda'), torch.randn_like(sample['latent'])
    required = ['enhancement.seed', 'enhancement.block.cross.q.weight',
                'enhancement.route_update.weight', 'enhancement.execute_update.weight',
                'enhancement.block.ffn.0.weight',
                'physical_blocks.0.conditioning.query.weight',
                'physical_blocks.0.conditioning.key.weight',
                'physical_blocks.0.conditioning.value.weight',
                'physical_blocks.0.conditioning.video_to_content.weight',
                'physical_blocks.0.conditioning.specific_key.weight',
                'physical_blocks.0.conditioning.specific_value.weight',
                'physical_blocks.0.query_update.weight',
                'physical_blocks.4.key_update.weight',
                'physical_blocks.0.value_update.weight',
                'physical_blocks.4.value_update.weight',
                'physical_blocks.0.read_norm.weight',
                'physical_blocks.0.native.self_attn.v.weight',
                'physical_blocks.0.native.cross_attn.k.weight',
                'physical_blocks.0.native.ffn.0.weight',
                'physical_blocks.0.output.weight',
                'physical_blocks.0.write_gain']
    named = dict(model.named_parameters())
    torch.cuda.reset_peak_memory_stats()
    records, reached = [], set()
    for index in range(4):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            # No route auxiliary in this check: measure real generation gradients.
            result = backward_micro(model, evidence, sample, sample['text'], sigma, noise, 0., 1)
        gradients = {name: (float(named[name].grad.norm()) if named[name].grad is not None else 0.)
                     for name in required}
        reached.update(name for name, norm in gradients.items() if norm > 0)
        norms = {}
        for role in cfg['train']['peak_lrs']:
            params = [p for group in opt.param_groups if group['role'] == role
                      for p in group['params'] if p.grad is not None]
            norms[role] = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        opt.step()
        record = dict(disposable_update=index+1, gradients=gradients, roles=norms,
                      generation=result['generation'],
                      write_relative_rms_mean=result['write_relative_rms_mean'],
                      write_relative_rms_max=result['write_relative_rms_max'],
                      route_centered_energy=result['route_centered_energy'],
                      c_specific_ratio=result['c_specific_ratio'],
                      peak_gib=torch.cuda.max_memory_allocated()/2**30)
        records.append(record)
        print(json.dumps(record), flush=True)
    if set(required)-reached:
        raise RuntimeError(f'Missing generation gradients: {sorted(set(required)-reached)}')
    model.base_bank.assert_frozen()
    for name in model.learned_names:
        model._role(name)
    atomic_json(dict(passed=True, records=records, seconds=time.monotonic()-started,
                     design_hash=design_hash(cfg), model=cfg['base']['model'],
                     parameters=sum(model.trainable_count().values()), checkpoint_saved=False,
                     quality_improvement_proven=False,
                     formal_initialization='separate official-fresh process'), args.output)


if __name__ == '__main__':
    main()
