"""Real-key spatial/ordered-time KL and predicted spatial relations on the actual output."""
import itertools
import torch
from torch.nn import functional as F


def pack_regions(video, valid, cell):
    b, c, t, h, w = video.shape
    if b != 1 or valid.shape != (h, w) or cell <= 0:
        raise ValueError('Full video, geometric support and positive cell required')
    padding = (0, (-w) % cell, 0, (-h) % cell)
    support = F.unfold(F.pad(valid.float()[None, None], padding), cell, stride=cell).mean(1)[0]
    values = video.float()*valid.float().sqrt()[None, None, None]
    values = values.permute(0, 2, 1, 3, 4).reshape(b*t, c, h, w)
    values = F.unfold(F.pad(values, padding), cell, stride=cell)
    values = values/support.clamp_min(1e-8).sqrt()[None, None]
    gh, gw = (h+cell-1)//cell, (w+cell-1)//cell
    return values.transpose(1, 2).reshape(t, gh, gw, c*cell*cell), support.reshape(gh, gw)


def neighbors(shape, radius, device):
    t, h, w = shape
    coords = torch.stack(torch.meshgrid(torch.arange(t, device=device), torch.arange(h, device=device),
                                        torch.arange(w, device=device), indexing='ij'), -1).reshape(-1, 3)
    offsets = torch.tensor(list(itertools.product(range(-radius, radius+1), (-1, 0, 1), (-1, 0, 1))),
                           device=device)
    positions = coords[:, None]+offsets[None]
    limits = torch.tensor(shape, device=device)
    valid = ((positions >= 0) & (positions < limits)).all(-1)
    safe = torch.minimum(positions.clamp_min(0), limits-1)
    return safe[..., 0]*(h*w)+safe[..., 1]*w+safe[..., 2], valid


def local_kl(estimate, target, support, *, radius, chunk=64, energy_floor=.02):
    """Queries/keys retain all channels and patch coordinates; target carries no gradient."""
    if estimate.shape != target.shape or estimate.ndim != 4:
        raise ValueError('Expected matching [T,H,W,D] descriptors')
    target = target.detach().float()
    estimate = estimate.float()
    shape, dim = estimate.shape[:-1], estimate.shape[-1]
    keys_index, geometry = neighbors(shape, radius, estimate.device)
    weights = support.reshape(-1).repeat(shape[0]).float()
    p, r = estimate.reshape(-1, dim), target.reshape(-1, dim)
    total = p.sum()*0
    for start in range(0, len(p), chunk):
        end = min(len(p), start+chunk)
        idx = keys_index[start:end]
        key_weight = weights[idx]*geometry[start:end]
        count = key_weight.sum(-1).clamp_min(1e-8)
        real_keys = r[idx]
        center = (real_keys*key_weight[..., None]).sum(1)/count[:, None]
        centered = real_keys-center[:, None]
        scale = ((centered.square().mean(-1)*key_weight).sum(-1)/count
                 +energy_floor*(real_keys.square().mean(-1)*key_weight).sum(-1)/count).clamp_min(1e-6)
        norm_keys = centered.square().mean(-1)
        bias = key_weight.clamp_min(1e-30).log()
        pred_logits = (2*((p[start:end]-center)[:, None]*centered).mean(-1)-norm_keys)/scale[:, None]+bias
        true_logits = (2*((r[start:end]-center)[:, None]*centered).mean(-1)-norm_keys)/scale[:, None]+bias
        # At low sigma the two distributions are very close. Accumulate their
        # KL in FP64 so subsequent 1/sigma^2 unit conversion does not amplify
        # FP32 subtraction error. Full feature/key tensors stay FP32.
        logp, logq = pred_logits.double().log_softmax(-1), true_logits.double().log_softmax(-1)
        error = (logq.exp()*(logq-logp)).sum(-1).float()
        total = total+(error*weights[start:end]).sum()
    return total/weights.sum().clamp_min(1e-8)


def ordered_pair_kl(estimate, target, support, *, gaps=(1, 2, 4, 8), chunk=64, energy_floor=.02):
    values = []
    for gap in gaps:
        if gap <= 0:
            raise ValueError('Positive temporal intervals required')
        if estimate.shape[0]-gap < 1:
            continue
        # T2V predicts the initial latent as well. Concatenated state matching
        # compares each position with its own real target, so the causal VAE's
        # first-frame representation is not a reason to omit initial pairs.
        p = torch.cat((estimate[:-gap], estimate[gap:]), -1)
        r = torch.cat((target[:-gap], target[gap:]), -1)
        values.append(local_kl(p, r, support, radius=2, chunk=chunk, energy_floor=energy_floor))
    return torch.stack(values).mean() if values else estimate.sum()*0


def spatial_relation(estimate, target, support, *, chunk=64, energy_floor=.02):
    """Fixed-coordinate local Gram matching; not a physical causality label."""
    target = target.detach().float()
    estimate = estimate.float()
    shape, dim = estimate.shape[:-1], estimate.shape[-1]
    indices, geometry = neighbors(shape, 0, estimate.device)
    weights = support.reshape(-1).repeat(shape[0]).float()
    p, r = estimate.reshape(-1, dim), target.reshape(-1, dim)
    total = p.sum()*0
    for start in range(0, len(p), chunk):
        end = min(len(p), start+chunk)
        idx = indices[start:end]
        w = weights[idx]*geometry[start:end]
        count = w.sum(-1).clamp_min(1e-8)
        pred_relation = (p[start:end, None]*p[idx]).mean(-1)
        true_relation = (r[start:end, None]*r[idx]).mean(-1)
        true_energy = (r[idx].square().mean(-1)*w).sum(-1)/count
        denominator = (true_relation.square()*w).sum(-1)/count+energy_floor*true_energy.square()+1e-6
        error = ((pred_relation-true_relation).square()*w).sum(-1)/count/denominator
        total = total+(error*weights[start:end]).sum()
    return total/weights.sum().clamp_min(1e-8)


def process_loss(predicted_clean, real, valid, *, spatial_cell=2, temporal_cell=4,
                 temporal_gaps=(1, 2, 4, 8), relation_cells=(2, 4, 8), query_chunk=64,
                 energy_floor=.02, spatial_weight=.25,temporal_weight=.25,relation_weight=0.):
    if predicted_clean.shape != real.shape or query_chunk <= 0:
        raise ValueError('Predicted and real latent geometry must match')
    if any(not (0<=float(weight)<float('inf')) for weight in (spatial_weight,temporal_weight,relation_weight)):
        raise ValueError('Process coefficients must be finite and nonnegative')
    with torch.autocast(predicted_clean.device.type, enabled=False):
        packed = {}
        cells=set()
        if spatial_weight:cells.add(spatial_cell)
        if temporal_weight:cells.add(temporal_cell)
        if relation_weight:cells.update(relation_cells)
        for cell in cells:
            pred, support = pack_regions(predicted_clean, valid, cell)
            truth, _ = pack_regions(real.detach(), valid, cell)
            packed[cell] = pred, truth, support
        zero=predicted_clean.new_zeros((),dtype=torch.float32)
        spatial=(local_kl(*packed[spatial_cell],radius=0,chunk=query_chunk,energy_floor=energy_floor)
                 if spatial_weight else zero)
        temporal=(ordered_pair_kl(*packed[temporal_cell],gaps=temporal_gaps,
                                 chunk=query_chunk,energy_floor=energy_floor) if temporal_weight else zero)
        relation=(torch.stack([spatial_relation(*packed[cell],chunk=query_chunk,
                                               energy_floor=energy_floor) for cell in relation_cells]).mean()
                  if relation_weight else zero)
        kl = (spatial+temporal)/2
        # These are objective coefficients, not probabilities. Removing one
        # objective must not silently increase the remaining two coefficients.
        total=spatial_weight*spatial+temporal_weight*temporal+relation_weight*relation
    return total, dict(spatial_state=spatial, temporal_pair=temporal, spatial_relation=relation, state_kl=kl)
