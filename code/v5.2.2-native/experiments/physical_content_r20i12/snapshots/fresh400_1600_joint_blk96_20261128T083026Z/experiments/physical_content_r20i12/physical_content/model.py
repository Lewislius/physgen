"""Whole-video candidate with scene-grounded source execution at actual depths."""
from torch import nn

from .physical_execution import PhysicalExecution
from experiments.physical_content_r20i11.physical_content.model import CooperativePhysicalWan
from experiments.physical_content_r20i11.physical_content.source import CompleteReasoningEnhancement
from experiments.physical_content_r20i9_2.physical_content.lora import FrozenBaseLoRALinear


class SceneGroundedPhysicalWan(CooperativePhysicalWan):
    schema = 'R20IT12-scene-grounded-physical-generation-v2'
    modes = ('normal', 'off', 'reasoning_swapped', 'source_mean_values',
             'physical_video_context_off', 'caption_grounding_off')

    def __init__(self, wan, text_model, *, chat_template, rank=32,
                 sites=(0, 7, 14, 21, 28), checkpointing=True):
        nn.Module.__init__(self)
        self.wan = wan.eval().requires_grad_(False)
        self.sites = tuple(sites)
        if (not self.sites or len(set(self.sites)) != len(self.sites)
                or any(d < 0 or d >= len(wan.blocks) for d in self.sites)
                or wan.patch_size[0] != 1):
            raise ValueError('Use distinct corresponding complete-video depths')
        self.extractor = CompleteReasoningEnhancement(text_model, chat_template)
        # All private blocks must be copied BEFORE adding any backbone LoRA.
        self.physical_sites = nn.ModuleList([
            PhysicalExecution(wan.blocks[d], self.extractor.width) for d in self.sites])
        self.native_rank, self.checkpointing = int(rank), bool(checkpointing)
        for block in wan.blocks:
            for name in ('q', 'k', 'v', 'o'):
                setattr(block.self_attn, name,
                        FrozenBaseLoRALinear(getattr(block.self_attn, name), rank, rank))
            for index in (0, 2):
                block.ffn[index] = FrozenBaseLoRALinear(block.ffn[index], rank, rank)
        self.learned_names = tuple(n for n, p in self.named_parameters() if p.requires_grad)
        if any(n.startswith('extractor.foundation.') for n in self.learned_names):
            raise ValueError('Original Qwen remains immutable')
        if any(p.requires_grad for b in wan.blocks for p in b.cross_attn.parameters()):
            raise ValueError('The shared native scene-caption path remains frozen')

    @property
    def model_recipe(self):
        result = super().model_recipe
        result.update(execution='scene_grounded_visual_FFN_change_before_same_native_attention',
            raw_reasoning_read_added_to_hidden=False,
            physical_ffn_base='private_video_attention_plus_frozen_corresponding_native_caption_attention',
            physical_ffn_arithmetic='fp32_normalization_up_activation_difference_down',
            caption_in_reasoning_memory=False,
            physical_caption_grounding='same frozen native scene path, used only inside the common FFN base')
        return result
