"""Official-fresh IT6.3 ownership and optimizer groups."""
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
                queries=spec['q_tokens'],rounds=spec['content_rounds'],sites=spec['injection_layers'],
                routing_sites=spec['routing_layers'],execution_sites=spec['execution_layers'],
                global_sites=spec['global_context_layers'],window=spec['local_attention_size'],
                query_batch=spec['local_query_batch'],detail_alpha_init=spec['detail_alpha_init'],
                detail_hidden=spec['detail_hidden'],
                checkpointing=cfg['train']['gradient_checkpointing'])
            self.to(device)
            self.video_lora_targets = install_video_lora(self.wan,cfg)
        self.cfg = cfg
        assert_native_text_frozen(self.wan)
        self.learned_names = tuple(n for n,p in self.named_parameters() if p.requires_grad)

    @staticmethod
    def role(name):
        if '.schedule.' in name:
            return 'noise_schedule'
        if name.startswith('detail_head.'):
            return 'image_detail'
        if name.startswith('wan.'):
            return 'wan_video_lora'
        if name.startswith('enhancement.'):
            return 'enhancement'
        if any(key in name for key in ('.reader.','.context_reader.','.local.','.temporal.')):
            return 'physics_read'
        return 'physics_write'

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
        if record['config']['version'] != self.cfg['version']:
            raise ValueError('Checkpoint design version differs')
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
