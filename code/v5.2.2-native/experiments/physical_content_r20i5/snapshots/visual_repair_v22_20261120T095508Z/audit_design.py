"""CPU design probe on 24 of the existing 1600 clean training latents."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import bootstrap
from physical_content.common import SCHEMA, load_config
from physical_content.supervision import generation_loss
from physical_content.process_supervision import ordered_state_loss

BASE = ROOT.parent / "physical_content_v7/data_revision_qwen38/runs/20261103_dataset/encoded/base"
SEQUENCE = ROOT.parent / "physical_content_r19/preparation/sample_sequence_at.json"
NAMES = ("order8", "order4", "mse")


def order_error(predicted, reference, cell):
    return ordered_state_loss(predicted.transpose(0, 1)[None],
                              reference.transpose(0, 1)[None],
                              torch.ones(reference.shape[-2:]), cell)


def measurements(predicted, reference):
    return (order_error(predicted, reference, 8), order_error(predicted, reference, 4),
            (predicted-reference).square().mean())


def rearrange_quadrants(video):
    # A within-cell permutation preserves every 8x8 mean. Outer incomplete cells stay intact.
    height, width = video.shape[-2:]
    h, w = height//8*8, width//8*8
    out = video.clone()
    grid = video[..., :h, :w].reshape(*video.shape[:-2], h//8, 2, 4, w//8, 2, 4)
    out[..., :h, :w] = grid.flip(-2).reshape(*video.shape[:-2], h, w)
    return out


def output_gradients(video, stalled, blurred, loss_cfg):
    # A residual relative to the real FM target; the actual noise cancels here.
    sigma = 0.5
    residual = ((video-(stalled+blurred)/2)/sigma).detach().requires_grad_(True)
    predicted = video - sigma*residual
    video_layout = residual.transpose(0, 1)[None]
    zeros = torch.zeros_like(video_layout)
    generation, _ = generation_loss(video_layout, zeros, zeros, torch.ones(video.shape[-2:]),
                                    "t2v", **loss_cfg["generation"])
    state = order_error(predicted, video, 4)
    weight = loss_cfg["order_weight"]*4*sigma*(1-sigma)/2
    base = torch.autograd.grad(generation, residual)[0].flatten()
    gradient = torch.autograd.grad(weight*state, residual)[0].flatten()
    return {"ordered_output": {
        "norm_over_generation": float(gradient.norm()/base.norm()),
        "cosine_with_generation": float(F.cosine_similarity(gradient[None], base[None]))}}


def main():
    torch.set_num_threads(3)
    loss_cfg = load_config(ROOT/"configs/r20it5.yaml")["loss"]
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
            "late_within_cell_permutation": (finer, video),
            "static_reference_reversed": (static.flip(0), static),
        }
        cases[name] = {label: dict(zip(NAMES, map(float, measurements(x, y))))
                       for label, (x, y) in probes.items()}
        if (len(cases)-1) % 3 == 0:
            gradients[name] = output_gradients(video, stalled, blurred, loss_cfg)
    labels = list(next(iter(cases.values())))
    medians = {label: {metric: float(np.median([case[label][metric] for case in cases.values()]))
                       for metric in NAMES} for label in labels}
    counts = {metric: sum(case["stalled_after_middle"][metric]
                          > case["noise_matched_to_stall_mse"][metric] for case in cases.values())
              for metric in ("order8", "order4")}
    print(json.dumps(dict(source="existing real training latents with artificial perturbations",
                          schema_version=SCHEMA, production_loss_functions=True,
                          seed=1947, count=len(cases), sample_selection="evenly spaced in fixed 1600",
                          median=medians, stall_over_matched_noise=counts,
                          synthetic_output_gradient=gradients, cases=cases),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
