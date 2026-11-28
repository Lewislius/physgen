"""Full-word source extraction integrated with the current private FFN basis.

The IT8 design has been selected after the completed MQ controls. Formal
training is still held for full-size integration. No cached-source rewrite
or change to the completed MQ experiment is made.
"""
import copy

import torch
from torch import nn

from analysis.r20it7_parallel_ffn_20261125.model import (
    MetaQueryPhysicalWan, PhysicalSite, install_native_lora)
from analysis.r20it8_source_adaptation_20261125.source_encoder import (
    ReasoningPhysicalExtractor)
from experiments.physical_content_r20i7.physical_content.lora import FrozenBaseLoRALinear


def install_caption_lora(wan, rank, alpha):
    """Adapt native caption Q/K, retaining the official V/O and base biases."""
    if rank <= 0 or alpha <= 0:
        raise ValueError('Caption adapters need a positive rank and scale')
    targets = []
    for depth, block in enumerate(wan.blocks):
        for name in ('q', 'k'):
            base = getattr(block.cross_attn, name)
            if not isinstance(base, nn.Linear):
                raise TypeError('Wrap an official caption projection exactly once')
            setattr(block.cross_attn, name, FrozenBaseLoRALinear(base, rank, alpha))
            targets.append(f'blocks.{depth}.cross_attn.{name}')
        if any(p.requires_grad for name in ('v', 'o')
               for p in getattr(block.cross_attn, name).parameters()):
            raise ValueError('Caption value/output maps must remain frozen')
    return tuple(targets)


class SourcePhysicalWan(MetaQueryPhysicalWan):
    """Complete source words, private pretrained extraction and private sites.

    Only the already checked whole-video Wan forward is inherited. New model
    instances own their adapters/physical FFNs; no learned modules are borrowed
    from a trained MQ model. The old normalization and random queries are absent.
    """

    schema = 'R20IT8-pretrained-source-private-FFN-caption-QK-v4'
    modes = ('normal', 'off', 'source_mean_values',
             'physical_source_adapters_off', 'reading_instruction_off', 'caption_adapters_off')

    def __init__(self, wan, text_model, *, chat_template, tail_layers=8,
                 source_rank=32, rank=32, sites=(0, 7, 14, 21, 28),
                 checkpointing=True, caption_rank=16, caption_alpha=16):
        nn.Module.__init__(self)
        self.wan = wan.requires_grad_(False)
        self.sites = tuple(sites)
        if (not self.sites or len(set(self.sites)) != len(self.sites)
                or any(depth < 0 or depth >= len(wan.blocks) for depth in self.sites)):
            raise ValueError('Use distinct actual Wan block depths')
        if wan.patch_size[0] != 1:
            raise ValueError('Actual timestamps require the native time patch one')
        self.extractor = ReasoningPhysicalExtractor(text_model,
            chat_template=chat_template, sites=self.sites, tail_layers=tail_layers,
            rank=source_rank, alpha=source_rank, checkpointing=checkpointing)
        # Copy each official same-depth Wan site before installing native LoRA.
        self.physical_sites = nn.ModuleList([
            PhysicalSite(wan.blocks[depth], self.extractor.width) for depth in self.sites])
        self.lora_targets = install_native_lora(wan, rank)
        self.caption_lora_targets = install_caption_lora(wan, caption_rank, caption_alpha)
        self.native_rank = int(rank)
        self.caption_rank, self.caption_alpha = int(caption_rank), float(caption_alpha)
        self.caption_lora_b_names = tuple('wan.'+name+'.lora_b'
                                          for name in self.caption_lora_targets)
        self.checkpointing = bool(checkpointing)
        self.learned_names = tuple(name for name, parameter in self.named_parameters()
                                   if parameter.requires_grad)

    def train(self, mode=True):
        nn.Module.train(self, mode)
        self.wan.eval()
        self.extractor.train(mode)
        return self

    def prepare_content(self, evidence, text, *, video_times, source_tokens=None,
                        mode='normal'):
        if mode not in self.modes:
            raise ValueError('Unknown full-source intervention')
        if mode not in ('normal', 'off') and (self.training or torch.is_grad_enabled()):
            raise ValueError('Source interventions are inference controls only')
        text = text[0] if text.ndim == 3 and text.shape[0] == 1 else text
        if text.ndim != 2 or not 0 < len(text) <= self.wan.text_len:
            raise ValueError('Use the complete original native caption input')
        if (video_times.ndim != 2 or video_times.shape[0] != 1 or video_times.shape[1] < 2
                or not bool(torch.isfinite(video_times).all())
                or not bool((video_times[:, 1:] > video_times[:, :-1]).all())):
            raise ValueError('Use actual ordered full-video latent presentation times')
        with torch.no_grad():
            padded = torch.cat((text, text.new_zeros(self.wan.text_len-len(text), text.shape[1])))
            caption = self.wan.text_embedding(padded[None])

        present = any(str(line).strip() for line in evidence['relations']) and mode != 'off'
        source, native = None, None
        if present:
            if source_tokens is None:
                raise ValueError('The complete reasoning needs its source-only token mapping')
            if source_tokens.reasoning_text != '\n'.join(evidence['relations']):
                raise ValueError('Source tokens and native values belong to different reasoning')
            native = evidence['native_condition'].detach().float()
            if native.ndim == 2:
                native = native[None]
            if (native.ndim != 3 or native.shape[0] != 1 or native.shape[1] == 0
                    or native.shape[-1] != self.wan.dim
                    or source_tokens.word_indices.numel() != native.shape[1]):
                raise ValueError('Each original source word needs its native value anchor')
            source = self.extractor(source_tokens,
                adapters_enabled=mode != 'physical_source_adapters_off',
                reading_instruction_enabled=mode != 'reading_instruction_off')
            # These are already native Qwen RMS-normalized tail outputs. Do
            # not apply request+R feature statistics from the old frozen cache.
            if (len(source) != len(self.sites)
                    or any(word.shape != (1, native.shape[1], self.extractor.width)
                           for word in source)):
                raise ValueError('Every site must retain all corresponding source words')
        return dict(context=caption, source=source, native_words=native,
                    video_times=video_times, mode=mode)

    def forward(self, noisy, sigma, content, *, checkpointing=None):
        # This control is inference-only. A stateless call substitutes only
        # caption LoRA B with zeros, using the unchanged official attention
        # forward/backend. No persistent enable flag or checkpoint selector
        # can leak from the control into normal training or CFG's other arm.
        if content['mode'] == 'caption_adapters_off' and not content.get('_base_caption_call', False):
            if self.training or torch.is_grad_enabled():
                raise ValueError('Disabling learned caption adapters is an inference control')
            parameters = dict(self.named_parameters())
            replacements = {name: torch.zeros_like(parameters[name])
                            for name in self.caption_lora_b_names}
            control = dict(content, _base_caption_call=True)
            return torch.func.functional_call(self, replacements, (noisy, sigma, control),
                dict(checkpointing=checkpointing), strict=False)
        return super().forward(noisy, sigma, content, checkpointing=checkpointing)

    @property
    def model_recipe(self):
        return dict(schema=self.schema, sites=list(self.sites), native_rank=self.native_rank,
            caption_adaptation=dict(targets=list(self.caption_lora_targets),
                rank=self.caption_rank, alpha=self.caption_alpha, value_output_frozen=True),
            source_recipe=self.extractor.source_recipe,
            source_values='same-word native reasoning anchors times source content',
            fusion='current independent same-depth FFN conditional-minus-reference',
            wan_dim=int(self.wan.dim), wan_layers=len(self.wan.blocks),
            patch_size=list(self.wan.patch_size),
            runtime_configuration=copy.deepcopy(getattr(self, 'cfg', None)))

    def learned_checkpoint(self):
        parameters = dict(self.named_parameters())
        return dict(model_recipe=copy.deepcopy(self.model_recipe), parameters={
            name: parameters[name].detach().cpu().clone() for name in self.learned_names})

    def load_learned_checkpoint(self, state):
        if not isinstance(state, dict) or set(state) != {'model_recipe', 'parameters'}:
            raise ValueError('Restore the full learned model with its source/fusion recipe')
        if state['model_recipe'] != self.model_recipe:
            raise ValueError('Checkpoint and current source/fusion configuration differ')
        parameters = dict(self.named_parameters())
        expected = {name: parameters[name] for name in self.learned_names}
        saved = state['parameters']
        if not isinstance(saved, dict) or set(saved) != set(expected):
            raise ValueError('The complete learned model state does not match')
        for name, parameter in expected.items():
            value = saved[name]
            if (not isinstance(value, torch.Tensor) or value.shape != parameter.shape
                    or value.dtype != parameter.dtype or not bool(torch.isfinite(value).all())):
                raise ValueError(f'Invalid learned model parameter: {name}')
        with torch.no_grad():
            for name, parameter in expected.items():
                parameter.copy_(saved[name])
