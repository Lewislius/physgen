"""Task-parameterized flow matching and the four-scale top-25% tail."""
import math

import torch
from torch.nn import functional as F


def _error(prediction, noise, clean, task):
    target = noise - clean
    if task == 'i2v':
        prediction, target = prediction[:, :, 1:], target[:, :, 1:]
    elif task != 't2v':
        raise ValueError(task)
    return (prediction.float() - target.float()).square().mean(1)


def generation_loss(prediction, noise, clean, valid, task,
                    tail_weight=0.2, tail_fraction=0.25, endpoint_weight=0.1):
    error = _error(prediction, noise, clean, task)
    mask = valid.float()[None, None].expand_as(error)
    support_all = mask.sum()
    if not bool(support_all > 0):
        raise ValueError('Valid unknown-video region is empty')
    mean = (error * mask).sum() / support_all.clamp_min(1)
    t, h, w = error.shape[-3:]
    windows = [
        (1, h, w),
        (min(4, t), h, w),
        (min(4, t), max(1, h // 5), max(1, w // 4)),
        (t, max(1, h // 5), max(1, w // 4)),
    ]
    terms = []
    for window in windows:
        weighted = F.avg_pool3d((error * mask)[:, None], window,
                                stride=window, ceil_mode=True)
        support = F.avg_pool3d(mask[:, None], window, stride=window, ceil_mode=True)
        values = (weighted / support.clamp_min(1e-8))[support > 0]
        if values.numel() == 0:
            raise ValueError(f'Empty valid support in tail window {window}')
        count = max(1, math.ceil(values.numel() * tail_fraction))
        terms.append(values.topk(count).values.mean())
    tail = torch.stack(terms).mean()
    ending=error[:,-min(4,error.shape[1]):]
    ending_mask=mask[:,-ending.shape[1]:]
    endpoint=(ending*ending_mask).sum()/ending_mask.sum().clamp_min(1)
    if not 0<=endpoint_weight<1:raise ValueError('Invalid endpoint emphasis')
    main=(1-tail_weight)*mean+tail_weight*tail
    return (1-endpoint_weight)*main+endpoint_weight*endpoint, dict(fm=mean,tail=tail,endpoint=endpoint)


def flow_matching(prediction, noise, clean, valid, task):
    error = _error(prediction, noise, clean, task)
    mask = valid.float()[None, None].expand_as(error)
    return (error * mask).sum() / mask.sum().clamp_min(1)
