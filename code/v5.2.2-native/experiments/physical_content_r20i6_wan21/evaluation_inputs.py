"""Fixed40/full60 captions and Qwen evidence, with Wan2.1-native inputs."""
import json
from pathlib import Path
import torch
from bootstrap import BASE

FIXED = BASE/'experiments/physical_content_v7/videophy60/protocol.json'


def read(path):
    return json.loads(Path(path).read_text())


def protocol(suite, selected=None):
    if suite not in ('videophy40', 'videophy60'):
        raise ValueError('Only the prepared Wan2.1 fixed40/full60 protocol is supported')
    record = read(FIXED)
    cases = record['cases']
    if suite == 'videophy40':
        cases = [c for c in cases if int(c['id'][2:]) <= 40]
    if selected:
        chosen = set(selected)
        cases = [c for c in cases if c['id'] in chosen]
        if len(chosen) != len(selected) or len(cases) != len(chosen):
            raise ValueError('Cases differ from the fixed protocol')
    record['fps'] = 16
    return record, cases


def load_case(case, cfg, record, suite, device='cuda', with_reasoning=True):
    if suite not in ('videophy40', 'videophy60'):
        raise ValueError(suite)
    conditions = torch.load(Path(case['prepared_inputs'])/'conditions.pt', map_location='cpu', weights_only=True, mmap=True)
    prefix = 'videophy40' if int(case['id'][2:]) <= 40 else 'videophy60'
    source = Path(cfg['paths']['inference_evidence'])/f'{prefix}_{case["id"]}'
    evidence = []
    for arm in ('positive', 'negative') if with_reasoning else ():
        value = torch.load(source/f'{arm}.pt', map_location='cpu', weights_only=True)
        expected = case['caption'] if arm == 'positive' else ''
        if (value['caption'] != expected or value['scope'] != 'request_only'
                or value['revision'] != cfg['data']['cache_revision']
                or value['sample'] != f'{prefix}_{case["id"]}'):
            raise ValueError('Cached Wan2.1 reasoning provenance differs')
        if {'image', 'first_image', 'memory', 'relation_vectors'} & set(value):
            raise ValueError('Image/future conditions cannot enter T2V')
        if tuple(value['native_condition'].shape) != (value['words'].shape[0], cfg['model']['width']):
            raise ValueError('Native word width/identity differs from Wan2.1')
        evidence.append({k:v.to(device) if torch.is_tensor(v) else v for k,v in value.items()})
    if not with_reasoning:
        evidence = [None, None]
    text = {k:conditions[k].float().to(device) for k in ('text', 'null_text')}
    if any(v.shape[-1] != 4096 or v.shape[-2] > 512 for v in text.values()):
        raise ValueError('Invalid UMT5 caption cache')
    seed = int(case.get('generation_seed', cfg['inference']['seed']))
    shape = (1, *cfg['data']['latent_shape'])
    # Match the established Wan2.1 CUDA draw; never resize Wan2.2 noise.
    noise_path = Path(cfg['paths']['eval_noise_cache'])/(case['id']+'.pt')
    if noise_path.exists():
        saved = torch.load(noise_path, map_location='cpu', weights_only=True)
        if saved['seed'] != seed or tuple(saved['noise'].shape) != shape:
            raise ValueError('Saved Wan2.1 noise differs from this protocol')
        noise = saved['noise'].to(device)
    else:
        if torch.device(device).type != 'cuda':
            raise ValueError('Prepare fixed noise using the actual CUDA generator')
        noise = torch.randn(shape, generator=torch.Generator(device=device).manual_seed(seed),
                            device=device, dtype=torch.float32)
        noise_path.parent.mkdir(parents=True, exist_ok=True)
        temp = noise_path.with_suffix('.partial.pt')
        torch.save(dict(seed=seed, noise=noise.cpu(), base='Wan2.1-T2V-1.3B'), temp)
        temp.replace(noise_path)
    return dict(evidence=evidence[0], null_evidence=evidence[1], noise=noise, seed=seed, **text)
