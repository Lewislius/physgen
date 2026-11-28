"""CPU design probe on 24 of the existing 1600 clean training latents."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/"physical_content_r20i3"))
from physical_content.supervision import generation_loss

BASE = ROOT / "physical_content_v7/data_revision_qwen38/runs/20261103_dataset/encoded/base"
SEQUENCE = ROOT / "physical_content_r19/preparation/sample_sequence_at.json"
NAMES = ("order8", "order4", "structure", "energy_only", "mse")


def describe(video, cell):
    # video is [T,C,H,W]. Each key is an observed state at a fixed image region.
    pooled = F.avg_pool2d(video, cell, cell, ceil_mode=True, count_include_pad=False)
    return F.normalize(pooled.permute(2, 3, 0, 1).flatten(0, 1), dim=-1, eps=1e-6)


def order_error(predicted, reference, cell):
    # Omit the special first causal-VAE slice from retrieval, including the key set.
    reference = describe(reference[1:], cell)
    predicted = describe(predicted[1:], cell)
    keys = reference.transpose(1, 2)
    real = (reference @ keys / 0.1).log_softmax(-1)
    generated = (predicted @ keys / 0.1).log_softmax(-1)
    return (real.exp() * (real - generated)).sum(-1).mean()


def spatial_bands(video):
    a, b = video[..., ::2, ::2], video[..., ::2, 1::2]
    c, d = video[..., 1::2, ::2], video[..., 1::2, 1::2]
    return torch.cat(((a+b-c-d)/2, (a-b+c-d)/2, (a-b-c+d)/2), dim=1)


def local_mean(value):
    return F.avg_pool2d(value, 2, 2, ceil_mode=True, count_include_pad=False)


def measurements(predicted, reference):
    a, b = spatial_bands(predicted), spatial_bands(reference)
    energy_error = ((local_mean(a.square())+1e-6).sqrt()
                    - (local_mean(b.square())+1e-6).sqrt()).abs().mean()
    denominator = local_mean((a.square()+b.square()).mean(1, keepdim=True)) + 0.04
    structure = (local_mean((a-b).square().mean(1, keepdim=True)) / denominator).mean()
    return (order_error(predicted, reference, 8), order_error(predicted, reference, 4),
            structure, energy_error, (predicted-reference).square().mean())


def rearrange_quadrants(video):
    # A within-cell permutation preserves every 8x8 mean. Outer incomplete cells stay intact.
    height, width = video.shape[-2:]
    h, w = height//8*8, width//8*8
    out = video.clone()
    grid = video[..., :h, :w].reshape(*video.shape[:-2], h//8, 2, 4, w//8, 2, 4)
    out[..., :h, :w] = grid.flip(-2).reshape(*video.shape[:-2], h, w)
    return out


def output_gradients(video, stalled, blurred):
    # A residual relative to the real FM target; the actual noise cancels here.
    sigma = 0.5
    residual = ((video-(stalled+blurred)/2)/sigma).detach().requires_grad_(True)
    predicted = video - sigma*residual
    video_layout = residual.transpose(0, 1)[None]
    zeros = torch.zeros_like(video_layout)
    generation, _ = generation_loss(video_layout, zeros, zeros,
                                    torch.ones(video.shape[-2:]), "t2v")
    _, order, structure, _, _ = measurements(predicted, video)
    losses = (generation, 0.30*0.5*order, 0.10*(1-sigma)*structure)
    gradients = [torch.autograd.grad(loss, residual, retain_graph=True)[0].flatten()
                 for loss in losses]
    base, *auxiliary = gradients
    return {name: {"norm_over_generation": float(g.norm()/base.norm()),
                   "cosine_with_generation": float(F.cosine_similarity(g[None], base[None]))}
            for name, g in zip(("ordered_output", "spatial_output"), auxiliary)}


def main():
    torch.set_num_threads(3)
    random = torch.Generator().manual_seed(1947)
    sequence = json.loads(SEQUENCE.read_text())["ids"]
    rows = {row["id"]: row for row in json.loads((BASE/"manifest.json").read_text())["records"]}
    names = [sequence[i] for i in np.linspace(0, len(sequence)-1, 24).round().astype(int)]
    cases = {}
    gradients = {}
    for name in names:
        geom = rows[name]["geometry"]
        assert geom["rh"] == geom["h"] and geom["rw"] == geom["w"]
        saved = torch.load(BASE/"vae"/(name+".pt"), map_location="cpu", weights_only=True)
        video = saved["latent"][0].transpose(0, 1).contiguous()
        stalled = video.clone()
        stalled[11:] = stalled[10]
        swapped = video.clone()
        swapped[5:10], swapped[14:19] = video[14:19], video[5:10]
        blurred = F.avg_pool2d(F.pad(video, (2, 2, 2, 2), mode="reflect"), 5, 1)
        noise = torch.randn(video.shape, generator=random)
        noise *= (stalled-video).square().mean().sqrt() / noise.square().mean().sqrt()
        low = F.avg_pool2d(video, 2, 2).repeat_interleave(2, -2).repeat_interleave(2, -1)
        static = video[7:8].expand_as(video)
        finer = video.clone()
        finer[11:] = rearrange_quadrants(video[11:])
        probes = {
            "clean": (video, video),
            "reversed_after_first": (torch.cat((video[:1], video[1:].flip(0))), video),
            "stalled_after_middle": (stalled, video),
            "two_interior_intervals_exchanged": (swapped, video),
            "spatial_blur": (blurred, video),
            "noise_matched_to_stall_mse": (video+noise, video),
            "spatial_high_bands_sign_flipped": (2*low-video, video),
            "late_within_cell_permutation": (finer, video),
            "static_reference_reversed": (static.flip(0), static),
        }
        cases[name] = {label: dict(zip(NAMES, map(float, measurements(x, y))))
                       for label, (x, y) in probes.items()}
        if (len(cases)-1) % 3 == 0:
            gradients[name] = output_gradients(video, stalled, blurred)
    labels = list(next(iter(cases.values())))
    medians = {label: {metric: float(np.median([case[label][metric] for case in cases.values()]))
                       for metric in NAMES} for label in labels}
    counts = {metric: sum(case["stalled_after_middle"][metric]
                          > case["noise_matched_to_stall_mse"][metric] for case in cases.values())
              for metric in ("order8", "order4")}
    print(json.dumps(dict(source="existing real training latents with artificial perturbations",
                          seed=1947, count=len(cases), sample_selection="evenly spaced in fixed 1600",
                          median=medians, stall_over_matched_noise=counts,
                          synthetic_output_gradient=gradients, cases=cases),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
