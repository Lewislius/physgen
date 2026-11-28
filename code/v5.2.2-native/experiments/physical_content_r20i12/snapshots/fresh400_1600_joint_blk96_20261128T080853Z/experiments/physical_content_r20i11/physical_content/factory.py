"""Fresh official foundations and the explicit development IT11 contract."""
import copy
from pathlib import Path

import torch

from .model import CooperativePhysicalWan
from .source import ReasoningTokenizer
from experiments.physical_content_r20i9_2.physical_content.pretrained import load_qwen_text
from experiments.physical_content_r20i9_2.physical_content.factory import _load_wan


def validate_config(cfg):
    if cfg['version'] != CooperativePhysicalWan.schema or cfg['task'] != 't2v':
        raise ValueError('Wrong redesigned model recipe')
    t, m = cfg['train'], cfg['model']
    if (t['max_updates'], t['unique_samples'], t['gradient_accumulation'],
            t['phase_boundary'], t['save_every']) != (400, 1600, 4, 200, 100):
        raise ValueError('Use existing1600, batch4, 200+200, checkpoints every100')
    if t['condition_probabilities'] != {'joint': .95, 'joint_null': .05}:
        raise ValueError('Train the full and matching CFG-null conditions')
    if tuple(m['injection_layers']) != (0, 7, 14, 21, 28):
        raise ValueError('Five independent corresponding native depths are required')
    if (m['qwen_parameter_updates'] is not False or m['qwen_lora'] is not False
            or m['source_context'] != 'complete_reasoning_only'
            or m['selected_native_sa_ffn_full_training'] is not False
            or m['independent_physical_block_full_training'] is not True):
        raise ValueError('The declared source and actual native execution must agree')
    if cfg['base'] != dict(video_lora_rank=32, video_lora_alpha=32, native_caption_trainable=False):
        raise ValueError('Native caption frozen; other video blocks use visual rank32')
    if cfg['loss'] != {'generation': dict(tail_weight=.2, tail_fraction=.25, fine_tail=True),
                       'process': dict(weight=.1, grid=[8,12], temperature=.2,
                                       gradient_scope='physical_source_and_execution')}:
        raise ValueError('Use the declared full-video generation and process correspondence objectives')
    if set(t['peak_lrs']) != {'native_video_lora', 'physical_execution',
                             'source_enhancement', 'physical_interface'}:
        raise ValueError('Learning rates must describe all and only learned roles')
    if Path(cfg['paths']['wan_checkpoint']).name != 'Wan2.2-TI2V-5B':
        raise ValueError('Keep the official Wan2.2 foundation')
    if cfg.get('use_phys_law') is not False:
        raise ValueError('This redesigned candidate does not consume law')
    if cfg['evaluation']['prompt_variants'] != ['original']:
        raise ValueError('Generate and score original prompts')


def build_runtime(cfg, device='cuda', *, wan=None, text_model=None, tokenizer=None):
    validate_config(cfg)
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg['paths']['qwen_checkpoint'], local_files_only=True)
    wan = _load_wan(cfg, device) if wan is None else wan
    text_model = load_qwen_text(cfg['paths']['qwen_checkpoint'], device) if text_model is None else text_model
    if (wan.dim != cfg['model']['wan_width']
            or text_model.config.hidden_size != cfg['model']['qwen_width']):
        raise ValueError('Declared foundation width does not match the loaded model')
    model = CooperativePhysicalWan(wan, text_model, chat_template=tokenizer.chat_template,
        rank=cfg['base']['video_lora_rank'], sites=cfg['model']['injection_layers'],
        checkpointing=cfg['train']['gradient_checkpointing']).to(device)
    model.cfg = copy.deepcopy(cfg)
    if any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad):
        raise TypeError('Every learned master weight must retain FP32 storage')
    return model, ReasoningTokenizer(tokenizer, device)
