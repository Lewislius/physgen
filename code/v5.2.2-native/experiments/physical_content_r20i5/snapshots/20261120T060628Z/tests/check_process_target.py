"""Check temporal information in the actual official full-width process target.

This uses existing training latents and perturbations, not generated videos.
Pooling here evaluates the declared loss; generation retains every video token.
"""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors import safe_open
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap
from physical_content.common import load_config
from physical_content.process_supervision import (
    state_match_log_probabilities, normalized_execution_target, pooled_states)


def main():
    torch.set_num_threads(3)
    cfg = load_config(ROOT/'configs/r20it5.yaml')
    folder = Path(cfg['paths']['wan_checkpoint'])
    index = json.loads((folder/'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
    with safe_open(folder/index['patch_embedding.weight'], framework='pt', device='cpu') as source:
        weight = source.get_tensor('patch_embedding.weight').float()
        bias = source.get_tensor('patch_embedding.bias').float()
    assert weight.shape == (3072, 48, 1, 2, 2)
    names = list(json.loads((ROOT/'design_probe.json').read_text())['cases'])
    generator = torch.Generator().manual_seed(1947)

    def state_features(video):
        # Normalization is nonlinear: it MUST precede spatial pooling.
        value = F.conv3d(video[None], weight, bias, stride=(1, 2, 2))
        value = normalized_execution_target(value)
        states, _ = pooled_states(value[:, :, 1:], torch.ones(value.shape[-2:]), 4)
        return states

    def probabilities(estimate, real, method):
        if method == 'relative_distance':
            return state_match_log_probabilities(estimate, real)
        estimate, real = F.normalize(estimate, dim=-1), F.normalize(real, dim=-1)
        keys = real.transpose(-1, -2)
        target = (real@keys/.1).log_softmax(-1)
        predicted = (estimate@keys/.1).log_softmax(-1)
        return predicted, target

    def error(estimate, real, method):
        predicted, target = probabilities(estimate, real, method)
        return float((target.exp()*(target-predicted)).sum(-1).mean())

    cases = {}
    for n, name in enumerate(names):
        z = torch.load(Path(cfg['paths']['cache'])/'base/vae'/f'{name}.pt',
                       map_location='cpu', weights_only=True)['latent'][0].float()
        real = state_features(z)
        if n == 0:
            # Independently check the declared normalization/pooling order.
            patch = F.conv3d(z[None], weight, bias, stride=(1, 2, 2))[0]
            tokens = F.layer_norm(patch.permute(1, 2, 3, 0), (3072,))
            pooled = F.avg_pool2d(tokens.permute(0, 3, 1, 2), 4, 4,
                                  ceil_mode=True, count_include_pad=False)
            exact = pooled.permute(2, 3, 0, 1).flatten(0, 1)[:, 1:]
            torch.testing.assert_close(real, exact, rtol=1e-4, atol=1e-5)
        stalled = z.clone()
        stalled[:, 11:] = stalled[:, 10:11]
        noise = torch.randn(z.shape, generator=generator)
        noise *= (stalled-z).square().mean().sqrt()/noise.square().mean().sqrt()
        # Patch temporal extent is 1 and normalization is per token, so this
        # exact copied-state result needs no second full-width convolution.
        held = real.clone()
        held[:, 10:] = held[:, 9:10]
        perturbed = state_features(z+noise)
        common = real.mean(1, keepdim=True).expand_as(real)
        cases[name] = {}
        for method in ('cosine_before', 'relative_distance'):
            _, log_probability = probabilities(real, real, method)
            entropy = -(log_probability.exp()*log_probability).sum(-1)
            constant = real[:, :1].expand_as(real)
            cases[name][method] = dict(
                native_target_normalized_entropy=float(entropy.mean()/np.log(real.shape[1])),
                constant_uniform_KL=float(np.log(real.shape[1])-entropy.mean()),
                exact=error(real, real, method), reverse=error(real.flip(1), real, method),
                stalled=error(held, real, method), matched_noise=error(perturbed, real, method),
                constant_mean_state=error(common, real, method),
                static_reference=error(constant.flip(1), constant, method))
    summary = {method: {key: float(np.median([v[method][key] for v in cases.values()]))
               for key in next(iter(cases.values()))[method]}
               for method in ('cosine_before', 'relative_distance')}
    result = dict(source='fixed channel-normalized official patch embedding and existing real training latents',
                  schema_version=cfg['schema_version'], normalization_before_spatial_pooling=True,
                  count=len(names), full_width=3072, median=summary, cases=cases,
                  stalled_over_matched_noise={method: sum(v[method]['stalled'] > v[method]['matched_noise']
                    for v in cases.values()) for method in summary},
                  production_target_equivalence_checked=True, quality_improvement_proven=False)
    path = ROOT/'reports/process_target_checks.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}))


if __name__ == '__main__':
    main()
