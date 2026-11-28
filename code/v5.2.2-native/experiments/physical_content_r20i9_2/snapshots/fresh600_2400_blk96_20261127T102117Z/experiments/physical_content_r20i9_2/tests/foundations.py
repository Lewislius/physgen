"""Small official-class foundations for implementation checks, not benchmarks."""
import sys
import types

import torch
from torch.nn import functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextConfig, Qwen3VLTextModel

wan_package = types.ModuleType('wan')
wan_package.__path__ = ['/home/liuzhirui/model/Wan2.2/wan']
sys.modules['wan'] = wan_package
# The package initializer imports the unused T5 loader, which queries CUDA
# at import time. The CPU fixture loads the real WanModel and attention files.
wan_modules = types.ModuleType('wan.modules')
wan_modules.__path__ = [wan_package.__path__[0] + '/modules']
sys.modules['wan.modules'] = wan_modules
import wan.modules.model as wm


def foundation(vocab_size=128):
    config = Qwen3VLTextConfig(hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=32, num_key_value_heads=8,
        head_dim=8, vocab_size=vocab_size, attention_dropout=0., use_cache=False,
        rope_scaling={'rope_type': 'default', 'mrope_section': [1, 1, 2], 'mrope_interleaved': True})
    config._attn_implementation = 'sdpa'
    return Qwen3VLTextModel(config).to(dtype=torch.bfloat16)


def cpu_attention(q, k, v, k_lens=None, **kwargs):
    if k_lens is not None and not bool((k_lens == k.shape[1]).all()):
        raise ValueError('The fixture does not use padded sequences')
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
        v.transpose(1, 2)).transpose(1, 2)
