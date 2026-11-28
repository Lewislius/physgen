"""Local official foundation loading and learned-state ownership; no submission."""
from collections import defaultdict
import copy
import json
from pathlib import Path
import sys
import types

import torch

from analysis.r20it7_parallel_ffn_20261125.metaqueries import reasoning_prefix
from analysis.r20it7_parallel_ffn_20261125.model import MetaQueryPhysicalWan


def validate_config(cfg):
    if cfg['version'] != MetaQueryPhysicalWan.schema or cfg['task'] != 't2v':
        raise ValueError('Configuration and executed model schema must agree')
    t = cfg['train']
    if (t['max_updates'], t['unique_samples'], t['gradient_accumulation'], t['phase_boundary']) != (400,1600,4,200):
        raise ValueError('The authorized budget is original1600/batch4/200+200')
    if t['condition_probabilities'] != {'joint': .95, 'joint_null': .05}:
        raise ValueError('Both CFG condition arms must be trained')
    if t['task_probabilities'] != {'uniform': 1.0} or t['interface_updates'] != 0:
        raise ValueError('Use ordinary full-video joint training from update one')
    if cfg['base']['freeze_text_qkvo'] is not True or cfg['base']['video_lora_rank'] != 32:
        raise ValueError('Caption attention remains frozen; native video LoRA rank is 32')
    if tuple(cfg['model']['injection_layers']) != (0,7,14,21,28):
        raise ValueError('Use the five reviewed native depths')
    if cfg['loss']['generation'] != {'tail_weight': .2, 'tail_fraction': .25, 'fine_tail': True}:
        raise ValueError('Declared generation settings differ from the implemented FM/tail')


def load_qwen_text(checkpoint, device='cuda'):
    """Load only the existing Qwen3-VL LANGUAGE model, no vision/lm head.

    Exact named tensors are loaded from the original local shards. Avoid
    from_pretrained prefix guessing or silently randomized missing weights.
    No vocabulary resize, downloads, new text generation or cache writes.
    """
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel
    root = Path(checkpoint)
    configuration = Qwen3VLTextConfig(**json.loads((root/'config.json').read_text())['text_config'])
    configuration._attn_implementation = 'sdpa'
    with init_empty_weights():
        model = Qwen3VLTextModel(configuration)
    mapping = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    shards = defaultdict(list)
    for name, parameter in model.named_parameters():
        original = 'model.language_model.'+name
        if original not in mapping:
            raise ValueError('Official Qwen checkpoint omits '+original)
        shards[mapping[original]].append((name, original, tuple(parameter.shape)))
    for shard, records in shards.items():
        with safe_open(str(root/shard), framework='pt', device='cpu') as source:
            for name, original, shape in records:
                tensor = source.get_tensor(original)
                if tuple(tensor.shape) != shape:
                    raise ValueError('Official Qwen tensor has wrong shape: '+original)
                set_module_tensor_to_device(model, name, device, value=tensor, dtype=torch.bfloat16)
    if any(p.is_meta for p in model.parameters()):
        raise ValueError('A frozen language tensor was not materialized')
    return model.eval().requires_grad_(False).to(device)


def build_model(cfg, device='cuda', *, wan=None, text_model=None, normalization=None):
    validate_config(cfg)
    if wan is None:
        if 'wan' not in sys.modules:
            package = types.ModuleType('wan')
            package.__path__ = [str(Path(cfg['paths']['wan_code'])/'wan')]
            sys.modules['wan'] = package
        from physgen_native.generator import load_wan
        wan = load_wan(cfg, device)
    if text_model is None:
        text_model = load_qwen_text(cfg['paths']['qwen_checkpoint'], device)
    if normalization is None:
        normalization = torch.load(cfg['paths']['interface_output'], map_location='cpu', weights_only=True)
    spec = cfg['model']
    model = MetaQueryPhysicalWan(wan, text_model, normalization,
        source_width=spec['qwen_width'], source_heads=spec['q_heads'],
        queries_per_site=spec['queries_per_site'], sites=spec['injection_layers'],
        rank=cfg['base']['video_lora_rank'], checkpointing=cfg['train']['gradient_checkpointing']).to(device)
    model.cfg = copy.deepcopy(cfg)
    model.learned_names = tuple(n for n,p in model.named_parameters() if p.requires_grad)
    if any(p.dtype != torch.float32 for n,p in model.named_parameters() if n in model.learned_names):
        raise TypeError('Every learned matrix and query must have FP32 storage')
    if any(p.requires_grad for b in model.wan.blocks for p in b.cross_attn.parameters()):
        raise ValueError('The native caption path must not be accidentally adapted')
    return model


class PrefixTokenizer:
    """Only tokenization of unchanged cached text, never new reasoning."""
    def __init__(self, checkpoint, device='cuda', *, tokenizer=None):
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        self.tokenizer, self.device = tokenizer, device

    def __call__(self, evidence):
        if not any(str(s).strip() for s in evidence['relations']):
            return None
        # A MetaQuery prefix must contain the very same complete physical
        # description represented by the word/native source tensors.
        words = [w for relation in evidence['relations'] for w in relation.split()]
        if words != evidence['word_strings']:
            raise ValueError('MetaQuery text and execution source words differ')
        encoded = self.tokenizer(reasoning_prefix(evidence), add_special_tokens=False,
                                 truncation=False, return_tensors='pt')
        ids = encoded['input_ids']
        if ids.shape[1] == 0:
            raise ValueError('Empty tokenized physical prefix')
        return ids.to(self.device)


def model_record(model, cfg):
    parameters = dict(model.named_parameters())
    return dict(schema=model.schema, config=copy.deepcopy(cfg), source_layers=list(model.sites),
        lora_targets=list(model.lora_targets),
        model={n:parameters[n].detach().cpu().clone() for n in model.learned_names},
        constants={n:getattr(model,n).detach().cpu().clone() for n in ('source_mean','source_scale')})


def restore_model(model, cfg, record):
    if (record['schema'] != model.schema or record['config'] != cfg
            or record['source_layers'] != list(model.sites)
            or record['lora_targets'] != list(model.lora_targets)):
        raise ValueError('Checkpoint does not match the executed design/configuration')
    named = dict(model.named_parameters())
    if (set(record['model']) != set(model.learned_names)
            or set(record['constants']) != {'source_mean','source_scale'}):
        raise ValueError('Checkpoint omits or adds learned state')
    for name, value in record['model'].items():
        if value.shape != named[name].shape or value.dtype != named[name].dtype:
            raise ValueError('Learned state shape/precision mismatch: '+name)
    with torch.no_grad():
        for name, value in record['model'].items():
            named[name].copy_(value)
        for name, value in record['constants'].items():
            target = getattr(model, name)
            if target.shape != value.shape or target.dtype != value.dtype:
                raise ValueError('Source normalization differs')
            target.copy_(value)
