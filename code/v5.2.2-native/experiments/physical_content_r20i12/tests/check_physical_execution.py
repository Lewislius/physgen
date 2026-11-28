"""Behavioral checks for the unselected scene-grounded execution prototype."""
import copy
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.tests.foundations import cpu_attention, wm
from experiments.physical_content_r20i11.physical_content.physical_block import CooperativePhysicalBlock
from experiments.physical_content_r20i12.physical_content.physical_execution import PhysicalExecution


def main():
    torch.set_num_threads(2)
    torch.manual_seed(1128121)
    wm.flash_attention = cpu_attention
    wan = wm.WanModel(model_type='ti2v', in_dim=48, out_dim=48, dim=64,
        ffn_dim=128, freq_dim=16, text_dim=32, num_heads=4, num_layers=30, text_len=12)
    wan.eval().requires_grad_(False)
    depths = (0, 7, 14, 21, 28)
    sites = torch.nn.ModuleList([PhysicalExecution(wan.blocks[d], 96) for d in depths])
    state = torch.randn(1, 12, 64)
    modulation = torch.randn(1, 12, 6, 64) * .1
    lengths, grid = torch.tensor([12]), torch.tensor([[3, 2, 2]])
    words, carrier, context = torch.randn(1, 9, 96), torch.randn(1, 9, 64), torch.randn(1, 12, 64)
    args = (state, modulation, lengths, grid, wan.freqs, words, carrier)
    for depth, site in zip(depths, sites):
        for name, original in wan.blocks[depth].named_parameters():
            copied = dict(site.block.named_parameters())[name]
            torch.testing.assert_close(copied, original, atol=0, rtol=0)
            assert copied.data_ptr() != original.data_ptr()
    initial = {}
    for bf16 in (False, True):
        actual_input = state.bfloat16() if bf16 else state
        initial_args = (actual_input, modulation, lengths, grid, wan.freqs, words, carrier)
        with torch.no_grad(), torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16):
            for depth, site in zip(depths, sites):
                delta = site(*initial_args, native=wan.blocks[depth], context=context)
                assert torch.count_nonzero(delta) == 0
                ordinary = wan.blocks[depth](actual_input, modulation, lengths, grid, wan.freqs, context, None)
                actual = site.forward_native(wan.blocks[depth], actual_input, modulation,
                    lengths, grid, wan.freqs, context, words, carrier)
                torch.testing.assert_close(actual, ordinary, atol=0, rtol=0)
        initial['bf16' if bf16 else 'fp32'] = True
    # Compare the private FFN's real input with the original pretrained
    # block's FFN input, including its actual native caption attention.
    captured = {}
    def capture(key):
        def hook(module, operands):
            captured[key] = operands[0].detach().clone()
        return hook
    previous = CooperativePhysicalBlock(wan.blocks[0], 96)
    handles = [wan.blocks[0].ffn[0].register_forward_pre_hook(capture('native')),
               sites[0].block.ffn[0].register_forward_pre_hook(capture('physical')),
               previous.block.ffn[0].register_forward_pre_hook(capture('previous'))]
    try:
        with torch.no_grad():
            wan.blocks[0](state, modulation, lengths, grid, wan.freqs, context, None)
            sites[0](*args, native=wan.blocks[0], context=context)
            previous(*args)
    finally:
        for handle in handles:
            handle.remove()
    torch.testing.assert_close(captured['physical'], captured['native'], atol=0, rtol=0)
    previous_input_difference = float((captured['previous']-captured['native']).square().mean().sqrt())
    assert previous_input_difference > 0
    optimizer = torch.optim.AdamW(sites.parameters(), lr=1e-4, weight_decay=0.)
    target = torch.randn_like(state)
    first_gradients = {}
    for step in range(1, 4):
        optimizer.zero_grad(set_to_none=True)
        outputs = [s(*args, native=wan.blocks[d], context=context) for d, s in zip(depths, sites)]
        sum((state+v-target).square().mean() for v in outputs).backward()
        for index, site in enumerate(sites):
            for name in ('content', 'address'):
                gradient = getattr(site, name).weight.grad
                assert gradient is not None and bool(torch.isfinite(gradient).all()) and gradient.norm() > 0
                first_gradients.setdefault(f'{index}.{name}', step)
            for name in ('k', 'v', 'o'):
                gradient = getattr(site.block.cross_attn, name).weight.grad
                assert gradient is not None and bool(torch.isfinite(gradient).all()) and gradient.norm() > 0
                first_gradients.setdefault(f'{index}.reasoning_{name}', step)
            if any(p.grad is not None and p.grad.norm() > 0 for p in site.block.self_attn.parameters()):
                first_gradients.setdefault(f'{index}.video_attention', step)
        assert all(p.grad is None for p in wan.parameters())
        optimizer.step()
    assert all(first_gradients[f'{i}.video_attention'] == 2 for i in range(len(sites)))
    with torch.no_grad():
        site = sites[0]
        actual = site(*args, native=wan.blocks[0], context=context)
        assert actual.norm() > 0
        # A nonzero source read cannot bypass unavailable visual execution.
        no_visual = copy.deepcopy(site)
        no_visual.block.ffn[2].weight.zero_()
        assert no_visual.read_change(state, words, carrier).norm() > 0
        assert torch.count_nonzero(no_visual(*args, native=wan.blocks[0], context=context)) == 0
        # The complete source being absent cannot invent an appearance update.
        absent = site(state, modulation, lengths, grid, wan.freqs,
            torch.zeros_like(words), torch.zeros_like(carrier), native=wan.blocks[0], context=context)
        assert torch.count_nonzero(absent) == 0
        new_context = context + torch.randn_like(context)
        caption_effect = site(*args, native=wan.blocks[0], context=new_context)-actual
        assert caption_effect.norm() > 0
        removed_caption = site(*args, native=wan.blocks[0], context=context, mode='caption_grounding_off')
        assert (removed_caption-actual).norm() > 0
        small = copy.deepcopy(site)
        small.content.weight.mul_(1e-2)
        small.address.weight.mul_(1e-2)
        for name in ('k', 'v', 'o', 'norm_k'):
            original = dict(small.native_reasoning_reference[name].named_parameters())
            for pname, parameter in getattr(small.block.cross_attn, name).named_parameters():
                parameter.copy_(original[pname] + (parameter-original[pname])*1e-2)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            tiny = small(*args, native=wan.blocks[0], context=context)
        assert tiny.dtype == torch.float32 and torch.isfinite(tiny).all() and tiny.norm() > 0
        dtypes = []
        handle = site.block.ffn[0].register_forward_hook(
            lambda module, operands, output: dtypes.append((operands[0].dtype, output.dtype)))
        try:
            with torch.autocast('cpu', dtype=torch.bfloat16):
                site(*args, native=wan.blocks[0], context=context)
        finally:
            handle.remove()
        assert dtypes == [(torch.float32, torch.float32)], dtypes
    result = dict(status='passed_actual_small_Wan_execution_prototype',
        initial_native_equivalence=initial, corresponding_depths=list(depths),
        private_ffn_input_matches_actual_pretrained_caption_conditioned_ffn=True,
        previous_IT11_ffn_input_difference_rms=previous_input_difference,
        no_raw_read_bypass_when_visual_execution_unavailable=True,
        empty_complete_source_zero=True, frozen_native_caption_unchanged=True,
        first_nonzero_gradients=first_gradients, caption_changes_actual_physical_execution=True,
        small_bf16_change_survives=True,
        physical_visual_FFN_preserves_FP32_under_outer_BF16_autocast=True,
        full_model_integrated=False,
        full_size_checked=False, architecture_selected=False,
        formal_training_submitted=False, efficacy_proven=False)
    target = Path(__file__).resolve().parents[1]/'reports/physical_execution_prototype_check.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
