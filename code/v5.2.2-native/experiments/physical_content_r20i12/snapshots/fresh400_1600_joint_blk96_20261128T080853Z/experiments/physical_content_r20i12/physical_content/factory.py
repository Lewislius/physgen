"""Official fresh foundations for the developing IT12 candidate."""
import copy
from pathlib import Path

import torch

from .model import SceneGroundedPhysicalWan
from .caption_views import FRACTIONS
from experiments.physical_content_r20i11.physical_content.source import ReasoningTokenizer
from experiments.physical_content_r20i9_2.physical_content.pretrained import load_qwen_text
from experiments.physical_content_r20i9_2.physical_content.factory import _load_wan


def validate_config(cfg):
    if cfg['version'] != SceneGroundedPhysicalWan.schema or cfg['task'] != 't2v':
        raise ValueError('Select this actual scene-grounded T2V architecture')
    train, model = cfg['train'], cfg['model']
    if (train['max_updates'], train['unique_samples'], train['gradient_accumulation'],
            train['phase_boundary'], train['save_every']) != (400, 1600, 4, 200, 100):
        raise ValueError('Use the existing1600, effectivebatch4 and400 updates with save100')
    if train['condition_probabilities'] != {'joint': .95, 'joint_null': .05}:
        raise ValueError('Keep the matching conditional and unconditional CFG arms')
    if (train['native_caption_views']['variants'] != FRACTIONS
            or set(train['native_caption_views']) != {'variants', 'plan'}):
        raise ValueError('Use the declared existing-text native caption conditioning')
    if (tuple(model['injection_layers']) != (0, 7, 14, 21, 28)
            or model['qwen_parameter_updates'] is not False or model['qwen_lora'] is not False
            or model['source_context'] != 'complete_reasoning_only'
            or model['selected_native_sa_ffn_full_training'] is not False
            or model['independent_physical_block_full_training'] is not True):
        raise ValueError('Full source and corresponding independent physical execution must agree')
    if cfg['base'] != dict(video_lora_rank=32, video_lora_alpha=32, native_caption_trainable=False):
        raise ValueError('Native visual LoRA and immutable caption prior are required')
    if cfg['loss'] != {'generation': dict(tail_weight=.2, tail_fraction=.25, fine_tail=True),
                       'process': dict(weight=.1, grid=[8,12], temperature=.2,
                                       gradient_scope='physical_source_and_execution')}:
        raise ValueError('Use the declared generation and physical process objectives')
    if set(train['peak_lrs']) != {'native_video_lora', 'physical_execution',
                                 'source_enhancement', 'physical_interface'}:
        raise ValueError('Each learned role must have an explicit learning rate')
    if (Path(cfg['paths']['wan_checkpoint']).name != 'Wan2.2-TI2V-5B'
            or cfg.get('use_phys_law') is not False
            or cfg['evaluation']['prompt_variants'] != ['original']):
        raise ValueError('Keep official Wan2.2 and the selected original-caption/source scope')
    if cfg['quality_preview'] != dict(initial_full_size_update=0, live_updates=[25, 100],
            cases=['VP004', 'VP008'], official_scoring=False, checkpoint_selection=False):
        raise ValueError('Use the declared live-model quality observations without early selection')


def build_runtime(cfg, device='cuda', *, wan=None, text_model=None, tokenizer=None):
    validate_config(cfg)
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg['paths']['qwen_checkpoint'], local_files_only=True)
    wan = _load_wan(cfg, device) if wan is None else wan
    text_model = load_qwen_text(cfg['paths']['qwen_checkpoint'], device) if text_model is None else text_model
    if (wan.dim != cfg['model']['wan_width']
            or text_model.config.hidden_size != cfg['model']['qwen_width']):
        raise ValueError('Use the declared actual foundation dimensions')
    model = SceneGroundedPhysicalWan(wan, text_model, chat_template=tokenizer.chat_template,
        rank=cfg['base']['video_lora_rank'], sites=cfg['model']['injection_layers'],
        checkpointing=cfg['train']['gradient_checkpointing']).to(device)
    model.cfg = copy.deepcopy(cfg)
    if any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad):
        raise TypeError('Learned master parameters must remain FP32')
    return model, ReasoningTokenizer(tokenizer, device)
