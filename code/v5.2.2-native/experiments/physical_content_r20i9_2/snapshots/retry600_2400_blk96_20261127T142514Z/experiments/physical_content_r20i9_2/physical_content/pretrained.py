"""Load the unchanged existing official Qwen language weights."""
from collections import defaultdict
import json
from pathlib import Path

import torch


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
