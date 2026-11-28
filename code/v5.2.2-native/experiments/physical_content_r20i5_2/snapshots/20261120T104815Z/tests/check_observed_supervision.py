"""Targeted loss/gradient checks on existing training latents, not video scores."""
import importlib.util
import json
from pathlib import Path
import statistics
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap
from physical_content.common import load_config
from physical_content.process_supervision import observed_state_loss, packed_states
from physical_content.supervision import generation_loss


def main():
    torch.set_num_threads(3)
    torch.manual_seed(1947)
    cfg = load_config(ROOT/'configs/r20it5.yaml')
    previous = bootstrap.BASE/'experiments/physical_content_r20i5/snapshots/20261120T060628Z/physical_content/process_supervision.py'
    spec = importlib.util.spec_from_file_location('old_process', previous)
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    sequence = json.loads(Path(cfg['train']['sample_sequence']).read_text())['ids']
    names = [sequence[i] for i in range(0, len(sequence), len(sequence)//8)][:8]

    # Independent packing reference includes fractional and partial edge support.
    x = torch.randn(1, 3, 5, 5, 7, requires_grad=True)
    valid = torch.ones(5, 7); valid[-1] = .5; valid[:, -1] = 0
    packed, weights = packed_states(x, valid, 4)
    reference = []
    for y in (0, 4):
        for z in (0, 4):
            p = F.pad(x[:, :, :, y:y+4, z:z+4], (0, max(0, z+4-7), 0, max(0, y+4-5)))
            m = F.pad(valid[y:y+4, z:z+4], (0, max(0, z+4-7), 0, max(0, y+4-5)))
            reference.append((p*m.sqrt()/m.mean().sqrt()).permute(0, 2, 1, 3, 4).flatten(2)[0])
    torch.testing.assert_close(packed, torch.stack(reference))
    torch.testing.assert_close(weights, torch.tensor([1., .5, .125, .0625]))

    cases = {}
    for name in names:
        true = torch.load(Path(cfg['paths']['cache'])/'base/vae'/f'{name}.pt',
                          map_location='cpu', weights_only=True)['latent'].float()
        valid = torch.ones(true.shape[-2:])
        # Same source support as training, including padded regions.
        manifest = Path(cfg['paths']['cache'])/'base/manifest.json'
        if name == names[0]:
            records = {r['id']: r for r in json.loads(manifest.read_text())['records']}
        from physgen_native.data import valid_grid
        valid = valid_grid(records[name], *true.shape[-2:]).float()
        stalled = true.clone(); stalled[:, :, 11:] = true[:, :, 10:11]
        reversed_video = true.clone(); reversed_video[:, :, 1:] = true[:, :, 1:].flip(2)
        blurred = F.avg_pool3d(F.pad(true, (1, 1, 1, 1, 0, 0), mode='replicate'), (1, 3, 3), stride=1)
        # Zero-mean within-cell corruption is exactly invisible to old pooling.
        parity = (torch.arange(true.shape[-1]) % 2)*2.-1
        interior = valid.clone()
        # Use only full valid 4x4 cells to make the analytic null test exact.
        interior = F.avg_pool2d(interior[None, None], 4, 4) == 1
        interior = F.interpolate(interior.float(), scale_factor=4, mode='nearest')[0, 0]
        interior = F.pad(interior, (0, true.shape[-1]-interior.shape[1], 0, true.shape[-2]-interior.shape[0]))
        corruption = .2*parity[None, None, None, None, :]*interior
        pattern_bad = true+corruption
        static = true[:, :, 1:2].expand_as(true).clone()
        examples = dict(correct=(true, true), stalled=(stalled, true),
            reversed=(reversed_video, true), blurred=(blurred, true),
            within_cell_corruption=(pattern_bad, true),
            correct_static=(static, static), incorrect_static=(static+.2, static))
        cases[name] = {}
        for kind, (estimate, target) in examples.items():
            estimate = estimate.detach().requires_grad_(True)
            value, parts = observed_state_loss(estimate, target, valid, 4)
            prior = old.ordered_state_loss(estimate, target, valid, 4)
            gradient, = torch.autograd.grad(value, estimate)
            descent_alignment = float((gradient*(estimate.detach()-target)).sum())
            prediction = -target-(estimate-target)/.5
            generation, _ = generation_loss(prediction, torch.zeros_like(target), target, valid, 't2v')
            g_generation, = torch.autograd.grad(generation, estimate)
            entry = dict(old=float(prior.detach()), new=float(value.detach()),
                         generation=float(generation.detach()),
                         corrective_gradient_dot=descent_alignment,
                         generation_corrective_dot=float((g_generation*(estimate.detach()-target)).sum()))
            if kind.startswith('correct'):
                assert abs(entry['new']) < 1e-6 and gradient.abs().max() < 1e-6, (name, kind, entry)
            elif kind == 'incorrect_static':
                # Time correspondence should not force motion into a static
                # reference. Existing generation loss supplies content correction.
                assert abs(entry['new']) < 1e-6
                assert entry['generation'] > 0 and entry['generation_corrective_dot'] > 0
            else:
                assert entry['new'] > 0 and descent_alignment > 0, (name, kind, entry)
            if kind in ('within_cell_corruption', 'incorrect_static'):
                assert abs(entry['old']) < 1e-5, (name, kind, entry)
            cases[name][kind] = entry
        noise = torch.randn_like(true)
        direction = .5*((stalled-true)+(blurred-true))
        ratios = {}
        for sigma in (.2, .5, .8):
            noisy = (1-sigma)*true+sigma*noise
            prediction = (noise-true-direction/sigma).detach().requires_grad_(True)
            generated = noisy-sigma*prediction
            # Exact identity: state reconstruction is a reweighted FM error.
            clean_error, _ = packed_states(generated-true, valid, 4)
            velocity_error, _ = packed_states(prediction-(noise-true), valid, 4)
            torch.testing.assert_close(clean_error, -sigma*velocity_error, rtol=1e-4, atol=2e-6)
            generation, _ = generation_loss(prediction, noise, true, valid, 't2v')
            state, _ = observed_state_loss(generated, true, valid, 4)
            weighted = .15*4*sigma*(1-sigma)*state
            g0, = torch.autograd.grad(generation, prediction, retain_graph=True)
            g1, = torch.autograd.grad(weighted, prediction)
            ratios[str(sigma)] = dict(relative_norm=float(g1.norm()/g0.norm().clamp_min(1e-12)),
                cosine=float(F.cosine_similarity(g0.flatten(), g1.flatten(), dim=0)))
        cases[name]['output_gradient'] = ratios
    medians = {kind: {key: statistics.median(c[kind][key] for c in cases.values())
                     for key in ('old', 'new', 'generation')}
               for kind in examples}
    result = dict(passed=True, training_latents=len(names), packed_reference=True,
        old_pooling_null_cases_fixed=True,
        static_content_errors_caught_by_existing_generation=True,
        process_corrupted_cases_corrective_gradient=f'{4*len(names)}/{4*len(names)}',
        state_reconstruction_equals_weighted_FM_checked=True,
        state_reconstruction_not_added_as_loss=True,
        median=medians, cases=cases,
        generated_quality_proven=False,
        scope='Artificial corruptions of existing real-video latents; not learned-model scores or proof of physical laws')
    result['gradient_ratios'] = {str(s): statistics.median(c['output_gradient'][str(s)]['relative_norm']
                                for c in cases.values()) for s in (.2, .5, .8)}
    path=ROOT/'reports/observed_supervision_checks.json'
    path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__ == '__main__':
    main()
