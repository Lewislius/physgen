"""IT7 parameter ownership and exact model-state restoration.

This module does not submit, start or schedule training. A candidate snapshot
includes all designated learned parameters, even while a phase freezes LoRA.
"""
import copy
from pathlib import Path
import sys
import types
import torch
from .architecture import PhysicalVideoModel
from .lora import install_video_lora, assert_native_text_frozen

SCHEMA = 'R20IT7-conditioned-native-ffn-v8'


class PhysicalModel(PhysicalVideoModel):
    def __init__(self, cfg, device='cuda', *, wan=None, interface=None):
        if wan is None:
            if cfg.get('version') != SCHEMA:
                raise ValueError('Run configuration must match the executed IT7 design revision')
            if 'wan' not in sys.modules:
                package = types.ModuleType('wan')
                package.__path__ = [str(Path(cfg['paths']['wan_code'])/'wan')]
                package.__package__ = 'wan'
                sys.modules['wan'] = package
            from physgen_native.generator import load_wan
            wan = load_wan(cfg,device)
        if interface is None:
            interface = torch.load(cfg['paths']['interface_output'],map_location='cpu',weights_only=True)
        spec = cfg['model']
        super().__init__(wan,interface,qwen_width=spec['qwen_width'],q_heads=spec['q_heads'],
            sites=spec['injection_layers'],
            checkpointing=cfg['train']['gradient_checkpointing'])
        self.to(device)
        self.video_lora_targets = install_video_lora(self.wan,cfg)
        self.cfg = copy.deepcopy(cfg)
        assert_native_text_frozen(self.wan)
        self.learned_names = tuple(n for n,p in self.named_parameters() if p.requires_grad)
        if any(p.dtype != torch.float32 for n,p in self.named_parameters() if n in self.learned_names):
            raise TypeError('All learned parameter storage must be FP32; activations may use BF16')

    def train(self, mode=True):
        super().train(mode)
        self.wan.eval()
        return self

    @staticmethod
    def role(name):
        if name.startswith('wan.') and name.endswith(('.lora_a','.lora_b')):
            return 'wan_video_lora'
        if name.startswith('enhancement.kv.value_updates.'):
            return 'physics_write'
        if name.startswith('enhancement.'):
            return 'enhancement'
        if name.startswith('physical_blocks.'):
            return 'physics_read'
        raise ValueError(f'Undeclared learned parameter: {name}')

    def optim_groups(self):
        named, groups = dict(self.named_parameters()), {}
        for name in self.learned_names:
            parameter = named[name]
            role = self.role(name)
            groups.setdefault((role,parameter.ndim >= 2),[]).append(parameter)
        return [dict(params=parameters,role=role,
            lr=self.cfg['train']['peak_lrs'][role],
            weight_decay=self.cfg['train']['matrix_weight_decay'] if decay else 0.)
            for (role,decay),parameters in groups.items()]

    def set_phase(self, update):
        joint = update > self.cfg['train']['interface_updates']
        named = dict(self.named_parameters())
        for name in self.learned_names:
            named[name].requires_grad_(joint if name.startswith('wan.') else True)
        self.wan.eval()
        return 'joint' if joint else 'physical_generation'

    def model_record(self):
        named = dict(self.named_parameters())
        return dict(schema=SCHEMA, config=copy.deepcopy(self.cfg),
            source_layers=list(self.injection_layers), lora_targets=list(self.video_lora_targets),
            model={n:named[n].detach().cpu().clone() for n in self.learned_names},
            constants={k:getattr(self.enhancement,k).detach().cpu().clone() for k in ('mean','scale')})

    def restore_weights(self, record):
        if record['schema'] != SCHEMA or record['config'] != self.cfg:
            raise ValueError('Checkpoint belongs to a different executed design')
        if record['source_layers'] != list(self.injection_layers) or record['lora_targets'] != self.video_lora_targets:
            raise ValueError('Checkpoint layer assignments differ')
        named = dict(self.named_parameters())
        if set(record['model']) != set(self.learned_names) or set(record['constants']) != {'mean','scale'}:
            raise ValueError('Checkpoint omits or adds a learned parameter/normalization constant')
        for name,value in record['model'].items():
            if value.shape != named[name].shape:
                raise ValueError(f'Checkpoint parameter shape mismatch: {name}')
        for name,value in record['constants'].items():
            if value.shape != getattr(self.enhancement,name).shape:
                raise ValueError(f'Checkpoint normalization shape mismatch: {name}')
        with torch.no_grad():
            for name,value in record['model'].items():
                named[name].copy_(value)
            for name,value in record['constants'].items():
                getattr(self.enhancement,name).copy_(value)
