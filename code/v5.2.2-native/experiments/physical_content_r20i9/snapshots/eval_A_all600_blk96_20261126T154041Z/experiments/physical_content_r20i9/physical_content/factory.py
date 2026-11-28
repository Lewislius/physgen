"""Construct IT9 from the existing local official Wan and frozen Qwen."""
import copy
import math
from pathlib import Path
import sys
import types

import torch

from .pretrained import load_qwen_text
from .conditions import SourceConditionTokenizer,WholeSourceConditionTokenizer
from .model import SourcePhysicalWan
from .whole_reasoning_model import WholeReasoningPhysicalWan


def validate_config(cfg):
    if cfg['version'] not in (SourcePhysicalWan.schema,WholeReasoningPhysicalWan.schema) or cfg['task'] != 't2v':
        raise ValueError('The declared recipe must match this actual T2V model')
    whole=cfg['version']==WholeReasoningPhysicalWan.schema
    knowledge=cfg.get('use_phys_law',True)
    if not isinstance(knowledge,bool):raise TypeError('Declare phys_law use explicitly as a boolean')
    train, base, spec = cfg['train'], cfg['base'], cfg['model']
    expected={'qwen_width','wan_width','injection_layers','metaqueries','qwen_parameter_updates','qwen_lora'}
    if whole:expected|={'contextual_metaqueries','physical_iterations'}
    if set(spec) != expected:
        raise ValueError('Unused or missing physical model settings')
    if whole and (spec['contextual_metaqueries']!=64 or spec['physical_iterations']!=2):
        raise ValueError('Use independent contextual64/physical64 and two source-grounded iterations')
    if (spec['metaqueries'] != 64 or spec['qwen_parameter_updates'] is not False
            or spec['qwen_lora'] is not False):
        raise ValueError('Use shared64 MQ and keep all original Qwen weights frozen')
    if (train['max_updates'], train['unique_samples'], train['gradient_accumulation'],
            train['phase_boundary']) != (400, 1600, 4, 200):
        raise ValueError('Use original1600/batch4/200+200')
    if (train['condition_probabilities'] != {'joint': .95, 'joint_null': .05}
            or train['task_probabilities'] != {'uniform': 1.}
            or train['interface_updates'] != 0):
        raise ValueError('Train ordinary joint full-video FM and both IT6 CFG arms')
    if 'phys_law_fraction' in train and train['phys_law_fraction'] != (1. if knowledge else 0.):
        raise ValueError('A uses law in every complete condition; B never uses law')
    if base != dict(video_lora_rank=32, video_lora_alpha=32, native_caption_trainable=False):
        raise ValueError('Train native visual rank32, with no native caption weight updates')
    if tuple(spec['injection_layers']) != (0, 7, 14, 21, 28):
        raise ValueError('Use the five actual matched Wan block depths')
    if spec['qwen_width'] < 1 or spec['wan_width'] < 1:
        raise ValueError('Declare the full source and video feature widths')
    if cfg['loss']['generation'] != dict(tail_weight=.2, tail_fraction=.25, fine_tail=True):
        raise ValueError('The generation objective differs from FM/tail')
    roles = {'native_video_lora', 'metaquery', 'physical_enhancement', 'physical_association',
             'physical_ffn', 'source_read'}
    if whole:
        roles.add('physical_fusion')
        expected_loss={'generation','process'}|({'physical_concepts'} if knowledge else set())
        if (set(cfg['loss'])!=expected_loss or (knowledge and
                cfg['loss']['physical_concepts']!={'weight':.02,'target_view':'complete_phys_law'})):
            raise ValueError('Weak source labels supervise the actual complete phys_law condition')
        for key in (('wisa_physical_annotations','phys_law_revisions') if knowledge else ()):
            if not Path(cfg['paths'][key]).is_file():raise FileNotFoundError(cfg['paths'][key])
        if not knowledge and any(cfg['paths'].get(key) for key in
                ('wisa_physical_annotations','phys_law_revisions','inference_physical_knowledge')):
            raise ValueError('No law text or annotation paths belong to the no-law variant')
    if set(train['peak_lrs']) != roles:
        raise ValueError('Learning rates must cover exactly the actual learned module roles')
    if any(not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0
           for rate in train['peak_lrs'].values()):
        raise ValueError('Every declared learned role needs a finite positive learning rate')
    if Path(cfg['paths']['wan_checkpoint']).name != 'Wan2.2-TI2V-5B':
        raise ValueError('The foundation remains official Wan2.2-TI2V-5B')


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
        raise ValueError('The imported Wan implementation differs from its declared source')
    from physgen_native.generator import load_wan
    return load_wan(cfg, device)


def build_runtime(cfg, device='cuda', *, wan=None, text_model=None, tokenizer=None):
    validate_config(cfg)
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg['paths']['qwen_checkpoint'], local_files_only=True)
    if wan is None:
        wan = _load_wan(cfg, device)
    if text_model is None:
        text_model = load_qwen_text(cfg['paths']['qwen_checkpoint'], device)
    spec = cfg['model']
    if wan.dim != spec['wan_width'] or text_model.config.hidden_size != spec['qwen_width']:
        raise ValueError('Actual foundation widths and configuration disagree')
    whole=cfg['version']==WholeReasoningPhysicalWan.schema
    kind=WholeReasoningPhysicalWan if whole else SourcePhysicalWan
    extra=({'physical_iterations':spec['physical_iterations'],
            'physical_knowledge_enabled':cfg.get('use_phys_law',True)} if whole else {})
    model = kind(wan, text_model, chat_template=tokenizer.chat_template,
        queries=spec['metaqueries'], rank=cfg['base']['video_lora_rank'],
        sites=spec['injection_layers'], checkpointing=cfg['train']['gradient_checkpointing'],**extra).to(device)
    model.cfg = copy.deepcopy(cfg)
    parameters = dict(model.named_parameters())
    if set(model.learned_names) != {n for n, p in parameters.items() if p.requires_grad}:
        raise ValueError('A declared physical/MQ/visual parameter is accidentally frozen')
    if any(parameters[n].dtype != torch.float32 for n in model.learned_names):
        raise TypeError('Learned module parameters must retain FP32 storage')
    if any(p.requires_grad for p in model.extractor.foundation.parameters()):
        raise ValueError('No original Qwen parameter may be trained')
    if any(p.requires_grad for b in model.wan.blocks for p in b.cross_attn.parameters()):
        raise ValueError('Physical reader V/O must be independent of frozen caption V/O')
    source_tokens = (WholeSourceConditionTokenizer if whole else SourceConditionTokenizer)(tokenizer,device=device)
    if source_tokens.normal.chat_template != model.extractor.chat_template:
        raise ValueError('Source tokenizer and model use different official chat templates')
    return model, source_tokens
