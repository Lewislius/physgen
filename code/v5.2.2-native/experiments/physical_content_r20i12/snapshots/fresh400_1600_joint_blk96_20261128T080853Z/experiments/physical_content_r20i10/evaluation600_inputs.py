"""Original ALL600 inputs for IT10, with timestamps matching 16 fps output.

Reuse the existing prompts, complete reasoning, native text values and noise.
Cached Qwen/request features are not execution inputs for the IT10 model.
No cache is written, and HARD180 remains a subset of the same 600 videos.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'experiments/physical_content_r20i2_prophy600'


def protocol(reference=REFERENCE):
    reference = Path(reference)
    record = json.loads((reference / 'protocol.json').read_text())
    cases = record['cases']
    sampling = record['sampling']
    expected = dict(steps=50, shift=5.0, guidance=5.0, fps=16, frames=81,
                    width=832, height=480, solver='shifted_euler',
                    seed_policy='42+index')
    if (len(cases) != 600
            or [case['id'] for case in cases] != [f'PV{i:04d}' for i in range(1, 601)]
            or [case['index'] for case in cases] != list(range(600))
            or sum(str(case['is_hard']) == '1' for case in cases) != 180
            or any(sampling.get(key) != value for key, value in expected.items())
            or any(not isinstance(case['caption'], str) or not case['caption'].strip()
                   for case in cases)):
        raise ValueError('Expected the existing original ALL600/HARD180 protocol')
    return record


def load_case(case, *, reference=REFERENCE, device='cuda'):
    import torch
    from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition

    folder = Path(reference) / 'cache' / case['id']
    ready = json.loads((folder / 'ready.json').read_text())
    conditions = torch.load(folder / 'conditions.pt', map_location='cpu', weights_only=True)
    noise = torch.load(folder / 'noise.pt', map_location='cpu', weights_only=True)
    if (ready['caption'] != case['caption'] or ready['scope'] != 'request_only'
            or ready['seed'] != 42 + case['index']
            or tuple(noise.shape) != (1, 48, 21, 30, 52)
            or noise.dtype != torch.float32):
        raise ValueError('Original prompt, T2V scope, persisted seed or noise differs')
    evidence = []
    for arm in ('positive', 'negative'):
        stored = torch.load(folder / f'{arm}.pt', map_location='cpu', weights_only=True)
        if (stored['caption'] != (case['caption'] if arm == 'positive' else '')
                or stored['scope'] != 'request_only'
                or {'image', 'first_image', 'first_rgb', 'input_canvas',
                    'memory', 'relation_vectors'} & set(stored)):
            raise ValueError('Only original request-only text conditions may enter generation')
        content = source_condition(stored)
        if any(str(line).strip() for line in content['relations']):
            if content['native_condition'].shape != (len(content['word_strings']), 3072):
                raise ValueError('Complete reasoning and native word values differ')
            content['reasoning_source_sample'] = case['id']
        evidence.append({key: value.to(device) if torch.is_tensor(value) else value
                         for key, value in content.items()})
    # Wan's first latent slice corresponds to frame 0; later slices occur
    # every four output frames. The 81-frame MP4 occupies 81/16 seconds,
    # while its first-to-last frame timestamp span is 80/16 = 5 seconds.
    # The old cache uses 24 fps timestamps; do not reuse those in IT10.
    video_times = torch.arange(21, dtype=torch.float32, device=device)[None] * (4 / 16)
    return dict(
        evidence=evidence[0], null_evidence=evidence[1],
        noise=noise.to(device), text=conditions['text'].float().to(device),
        null_text=conditions['null_text'].float().to(device), video_times=video_times,
        seed=ready['seed'], time_metadata=dict(
            fps=16, frames=81, first_frame_seconds=0.0, last_frame_seconds=5.0,
            presentation_duration_seconds=81 / 16,
            model_time_source='output frame timestamps at16fps; native temporal stride4',
            cached_reasoning_duration_seconds=ready.get('duration'),
            cached_reasoning_text_unchanged=True, cached_times_used=False))
