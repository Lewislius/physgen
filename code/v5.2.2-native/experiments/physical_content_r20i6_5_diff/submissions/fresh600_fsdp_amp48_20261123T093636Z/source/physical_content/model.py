"""Official-fresh post-IT6.4 candidate ownership, phases and checkpoint contract."""
import torch
from physgen_native.generator import load_wan
from .architecture import PhysicalVideoModel
from .lora import install_video_lora, assert_native_text_frozen
from .wan_loader import ensure_wan_namespace


class PhysicalModel(PhysicalVideoModel):
    def __init__(self, cfg, device='cuda', wan=None, interface=None):
        if wan is None:
            ensure_wan_namespace(cfg)
            wan = load_wan(cfg, device)
        if interface is None:
            interface = torch.load(cfg['paths']['interface_output'],map_location='cpu',weights_only=True)
        devices = [torch.device(device).index or 0] if str(device).startswith('cuda') else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(cfg['train']['seed'])
            spec = cfg['model']
            super().__init__(wan,interface,qwen_width=spec['qwen_width'],q_heads=spec['q_heads'],
                rounds=spec['content_rounds'],sites=spec['injection_layers'],
                execution_sites=spec['execution_layers'],routing_sites=spec['routing_layers'],
                spatial_only_sites=spec['spatial_only_layers'],query_chunk=spec['local_query_chunk'],
                local_checkpointing=spec['local_checkpointing'],
                checkpointing=cfg['train']['gradient_checkpointing'])
            actual_difference=[depth for depth,site in zip(self.injection_layers,self.physical_blocks)
                               if site.difference is not None]
            if actual_difference!=spec['difference_layers']:
                raise ValueError('Differential physical block depths disagree with the design')
            source_time_layers=[depth for depth,site in zip(self.injection_layers,self.physical_blocks)
                if site.execution is not None and site.execution.time_condition is not None]
            if source_time_layers!=spec['source_time_layers']:
                raise ValueError('Reasoning-conditioned time layers differ from the configuration')
            self.to(device)
            self.video_lora_targets = install_video_lora(self.wan,cfg)
        self.cfg = cfg
        assert_native_text_frozen(self.wan)
        self.learned_names = tuple(n for n,p in self.named_parameters() if p.requires_grad)

    @staticmethod
    def role(name):
        if name.startswith('wan.'):
            return 'wan_video_lora'
        if name.startswith('enhancement.'):
            return 'enhancement'
        if '.difference.block.' in name:
            return 'physics_block'
        if '.difference.' in name:
            return 'physics_write'
        if any(key in name for key in ('.reader.','.local.')):
            return 'physics_read'
        if '.execution.' in name and not any(key in name for key in ('.condition.','.visual.','.output.')):
            return 'physics_interaction'
        if '.caption_route.' in name or '.execution.' in name:
            return 'physics_write'
        raise ValueError(f'Trainable parameter has no declared role: {name}')

    def optim_groups(self):
        named = dict(self.named_parameters())
        groups = {}
        for name in self.learned_names:
            param = named[name]
            role = self.role(name)
            groups.setdefault((role,param.ndim>=2),[]).append(param)
        return [dict(params=params,role=role,name=f'{role}:{int(decay)}',
            lr=self.cfg['train']['peak_lrs'][role],
            weight_decay=self.cfg['train']['matrix_weight_decay'] if decay else 0.)
            for (role,decay),params in groups.items()]

    def set_phase(self, update):
        joint = update > self.cfg['train']['interface_updates']
        names = set(self.learned_names)
        for name,param in self.wan.named_parameters():
            if 'wan.'+name in names:
                param.requires_grad_(joint)
        self.wan.eval()
        return 'joint' if joint else 'physical_generation'

    def trainable_state(self):
        named = dict(self.named_parameters())
        return {n:named[n].detach() for n in self.learned_names}

    def constants(self):
        return {n:getattr(self,n).detach().cpu() for n in ('condition_mean','condition_scale')}

    def restore_weights(self, record):
        from runtime import source_contract
        if record['config'] != self.cfg:
            raise ValueError('Checkpoint configuration differs from the executed design')
        if record.get('source_contract') != source_contract(self.cfg):
            raise ValueError('Checkpoint source differs from this training/inference implementation')
        if record.get('source_layers') != list(self.injection_layers):
            raise ValueError('Checkpoint physical depths differ from execution depths')
        if record.get('lora_targets') != self.video_lora_targets:
            raise ValueError('Checkpoint video adapter targets differ')
        if set(record['constants']) != {'condition_mean','condition_scale'}:
            raise ValueError('Checkpoint is missing the trained input normalization')
        named = dict(self.named_parameters())
        if set(record['model']) != set(self.learned_names):
            raise ValueError('Checkpoint parameter ownership differs')
        for name,value in record['model'].items():
            if named[name].shape != value.shape:
                raise ValueError(f'Checkpoint shape mismatch: {name}')
        with torch.no_grad():
            for name,value in record['model'].items():
                named[name].copy_(value)
            for name,value in record['constants'].items():
                getattr(self,name).copy_(value)
