"""Unsubmitted full-source runtime construction from local official foundations.

The selected private-FFN and caption Q/K interfaces are wired here while
formal training is held for full-size integration. No MQ feature normalization,
project checkpoint, new text generation, or feature-cache rewrite is loaded.
"""
import copy
import math
from pathlib import Path
import sys
import types

import torch

from experiments.physical_content_r20i8.physical_content.pretrained import load_qwen_text
from experiments.physical_content_r20i8.physical_content.conditions import SourceConditionTokenizer
from experiments.physical_content_r20i8.physical_content.model import SourcePhysicalWan


def validate_config(cfg):
    if cfg['version'] != SourcePhysicalWan.schema or cfg['task'] != 't2v':
        raise ValueError('The source recipe must match the actual T2V model')
    train, base, spec = cfg['train'], cfg['base'], cfg['model']
    if set(spec) != {'qwen_width','wan_width','injection_layers',
                     'source_tail_layers','source_lora_rank'}:
        raise ValueError('Source configuration contains an unused or missing model setting')
    if 'query_optimizer_eps' in train:
        raise ValueError('This model has no old MQ query optimizer')
    if (train['max_updates'], train['unique_samples'],
            train['gradient_accumulation'], train['phase_boundary']) != (400, 1600, 4, 200):
        raise ValueError('Use original1600/batch4/200+200')
    if (train['condition_probabilities'] != {'joint': .95, 'joint_null': .05}
            or train['task_probabilities'] != {'uniform': 1.}
            or train['interface_updates'] != 0):
        raise ValueError('Use ordinary joint training and the two IT6 CFG arms')
    if (set(base) != {'video_lora_rank','video_lora_alpha','caption_lora_rank',
                      'caption_lora_alpha','caption_lora_targets','freeze_text_vo'}
            or base['video_lora_rank'] != 32 or base['video_lora_alpha'] != 32
            or base['caption_lora_rank'] != 16 or base['caption_lora_alpha'] != 16
            or base['caption_lora_targets'] != ['q','k'] or base['freeze_text_vo'] is not True):
        raise ValueError('Use native video rank32 and caption Q/K-only rank16; V/O stay frozen')
    if tuple(spec['injection_layers']) != (0, 7, 14, 21, 28):
        raise ValueError('Use the five actual reviewed block depths')
    if (spec['qwen_width'] < 1 or spec['wan_width'] < 1
            or spec['source_tail_layers'] < 1 or spec['source_lora_rank'] < 1):
        raise ValueError('Declare the complete source and native feature widths')
    if cfg['loss']['generation'] != dict(tail_weight=.2, tail_fraction=.25, fine_tail=True):
        raise ValueError('FM/tail declarations must match the executed objective')
    if set(train['peak_lrs']) != {
            'native_video_lora', 'native_caption_lora', 'source_adaptation', 'physical_ffn', 'source_read'}:
        raise ValueError('Use the prepared source/private-FFN parameter roles')
    if any(not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0
           for rate in train['peak_lrs'].values()):
        raise ValueError('Do not silently freeze a declared learned source/physical/native role')
    if Path(cfg['paths']['wan_checkpoint']).name != 'Wan2.2-TI2V-5B':
        raise ValueError('The video foundation remains official Wan2.2-TI2V-5B')


def _load_wan(cfg, device):
    expected = (Path(cfg['paths']['wan_code'])/'wan').resolve()
    if 'wan' in sys.modules:
        paths = {Path(p).resolve() for p in getattr(sys.modules['wan'], '__path__', ())}
        if expected not in paths:
            raise ValueError('A different Wan implementation is already imported')
    else:
        package = types.ModuleType('wan')
        package.__path__ = [str(expected)]
        sys.modules['wan'] = package
    loaded = sys.modules.get('wan.modules.model')
    if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(expected):
        raise ValueError('Imported Wan model code differs from the declared foundation')
    from physgen_native.generator import load_wan
    return load_wan(cfg, device)


def build_runtime(cfg, device='cuda', *, wan=None, text_model=None, tokenizer=None):
    """Return the actual model and its matching unchanged-source tokenizer.

    Explicitly supplied small foundations are used by the real-module CPU
    integration check. Normal construction loads the declared local official
    models. In either case, dimensions and the source template must agree.
    """
    validate_config(cfg)
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            cfg['paths']['qwen_checkpoint'], local_files_only=True)
    if wan is None:
        wan = _load_wan(cfg, device)
    if text_model is None:
        text_model = load_qwen_text(cfg['paths']['qwen_checkpoint'], device)
    spec = cfg['model']
    if wan.dim != spec['wan_width'] or text_model.config.hidden_size != spec['qwen_width']:
        raise ValueError('Foundation and declared complete feature widths differ')
    model = SourcePhysicalWan(wan, text_model,
        chat_template=tokenizer.chat_template, tail_layers=spec['source_tail_layers'],
        source_rank=spec['source_lora_rank'], rank=cfg['base']['video_lora_rank'],
        caption_rank=cfg['base']['caption_lora_rank'], caption_alpha=cfg['base']['caption_lora_alpha'],
        sites=spec['injection_layers'],
        checkpointing=cfg['train']['gradient_checkpointing']).to(device)
    model.cfg = copy.deepcopy(cfg)
    parameters = dict(model.named_parameters())
    if set(model.learned_names) != {n for n, p in parameters.items() if p.requires_grad}:
        raise ValueError('An intended source/physical/native parameter is frozen')
    if any(parameters[n].dtype != torch.float32 for n in model.learned_names):
        raise TypeError('All learned source/physical/native parameters must remain FP32')
    for block in model.wan.blocks:
        for name, parameter in block.cross_attn.named_parameters():
            expected = name in ('q.lora_a','q.lora_b','k.lora_a','k.lora_b')
            if parameter.requires_grad != expected:
                raise ValueError('Caption adaptation differs from the declared Q/K-only adapters')
    source_tokens = SourceConditionTokenizer(tokenizer, device=device)
    if source_tokens.normal.chat_template != model.extractor.chat_template:
        raise ValueError('Source tokenizer and loaded model use different chat templates')
    return model, source_tokens
