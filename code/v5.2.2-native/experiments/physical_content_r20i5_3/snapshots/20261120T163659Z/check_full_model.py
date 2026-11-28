"""Disposable full-size real-data gradient and memory check before fresh training."""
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
from guidance import guided_velocity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    gpu_guard(args.output.parent)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    started = time.monotonic()
    model = PhysicalModel(cfg)
    model.set_phase(cfg["train"]["interface_updates"])
    optimizer = torch.optim.AdamW(model.optim_groups(), betas=(.9, .999),
                                  eps=1e-8, foreach=False)
    sequence = json.loads(Path(cfg["train"]["sample_sequence"]).read_text())
    # The reference sequence's stored drops belong to the historical 10% run.
    cursor = next(i for i in range(len(sequence['ids'])) if float(torch.rand(2,
        generator=torch.Generator().manual_seed(cfg['train']['seed']*1000003+i))[0])
        >= cfg['train']['condition_dropout'])
    sample = TrainingData(cfg).get(cursor)
    evidence = Teacher(cfg).input(sample)
    sigma, noise = torch.tensor(.5, device="cuda"), torch.randn_like(sample["latent"])
    required = [
        "enhancement.seed", "enhancement.query_project.weight",
        "enhancement.content_project.weight", "enhancement.source_query.weight",
        "enhancement.source_key.weight",
        "physical_blocks.0.conditioning.query.weight",
        "physical_blocks.0.conditioning.key.weight",
        "physical_blocks.0.conditioning.value.weight",
        "physical_blocks.0.conditioning.context_output.weight",
        "physical_blocks.0.conditioning.content_context.weight",
        "physical_blocks.0.conditioning.video_context.weight",
        "physical_blocks.0.query_update.weight", "physical_blocks.4.key_update.weight",
        "physical_blocks.0.condition_input.weight", "physical_blocks.4.query_base.weight",
        "physical_blocks.0.mix_output.weight", "physical_blocks.4.mix_physical.weight",
        "physical_blocks.0.native.self_attn.v.weight",
        "physical_blocks.0.native.ffn.0.weight", "physical_blocks.4.native.ffn.2.weight"]
    required += [f"physical_blocks.{i}.native.cross_attn.{projection}.weight"
                 for i in range(5) for projection in ('q', 'k', 'v', 'o')]
    required += [f"physical_blocks.{i}.native.norm3.weight" for i in range(5)]
    named = dict(model.named_parameters())
    torch.cuda.reset_peak_memory_stats()
    records, reached = [], set()
    for index in range(4):
        optimizer.zero_grad(set_to_none=True)
        # Final pass isolates actual generation gradients from all auxiliaries.
        state_weight = cfg["loss"]["order_weight"]
        if index == 3:
            cfg["loss"]["order_weight"] = 0.
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            result = backward_micro(model, evidence, sample, sample["text"],
                                    sigma, noise, 0., 1)
        cfg["loss"]["order_weight"] = state_weight
        gradients = {name: float(named[name].grad.norm()) if named[name].grad is not None else 0.
                     for name in required}
        reached.update(name for name, norm in gradients.items() if norm > 0)
        if index == 3 and any(norm <= 0 for norm in gradients.values()):
            raise RuntimeError("Generation gradients missing: " +
                               ", ".join(k for k, v in gradients.items() if v <= 0))
        for role in cfg["train"]["peak_lrs"]:
            parameters = [p for group in optimizer.param_groups if group["role"] == role
                          for p in group["params"] if p.grad is not None]
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        record = dict(disposable_update=index+1, gradients=gradients,
                      peak_gib=torch.cuda.max_memory_allocated()/2**30,
                      generation_only=index == 3, **result)
        records.append(record)
        print(json.dumps(record), flush=True)
    optimizer.zero_grad(set_to_none=True)
    null_text = torch.load(Path(cfg['paths']['cache'])/'base/null_text.pt',
                           map_location='cpu', weights_only=True).float()[None].cuda()
    null_evidence = Teacher(cfg).input(sample, drop=True)
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        content, groups = model.prepare_content(evidence, sample['text'])
        null_content, null_groups = model.prepare_content(null_evidence, null_text)
        guided = guided_velocity(model, (1-sigma)*sample['latent']+sigma*noise,
            sample.get('first'), sample['text'], null_text, sigma, content, groups,
            null_content, null_groups, sample['times'],
            text_scale=cfg['inference']['cfg'])
        if guided.shape != sample['latent'].shape or not torch.isfinite(guided).all():
            raise RuntimeError('Full-size two-arm inference failed')
    model.base_bank.assert_frozen()
    atomic_json(dict(passed=True, records=records, seconds=time.monotonic()-started,
                     design_hash=design_hash(cfg), parameters=sum(model.trainable_count().values()),
                     checkpoint_saved=False, quality_improvement_proven=False,
                     two_arm_full_size_finite=True,
                     formal_initialization="separate official-fresh process"), args.output)


if __name__ == "__main__":
    main()
