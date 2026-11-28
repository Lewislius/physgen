"""Paths and unchanged ProPhy ALL600 inputs for the completed IT7 MQ model."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SETTINGS = json.loads((HERE / 'settings.json').read_text())
BASE = Path(SETTINGS['project_root'])
SOURCE = Path(SETTINGS['source'])
CHECKPOINT = Path(SETTINGS['checkpoint'])
OUTPUT = Path(SETTINGS['output'])
REFERENCE = BASE / 'experiments/physical_content_r20i2_prophy600'
CACHE = REFERENCE / 'cache'
sys.path.insert(0, str(SOURCE))


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def protocol():
    record = read(REFERENCE / 'protocol.json')
    cases = record['cases']
    if (len(cases) != 600 or len({c['id'] for c in cases}) != 600
            or sum(str(c['is_hard']) == '1' for c in cases) != 180):
        raise ValueError('Expected the unchanged ALL600 and HARD180 prompt list')
    return record


def load_case(case, device='cuda'):
    import torch
    folder = CACHE / case['id']
    conditions = torch.load(folder / 'conditions.pt', map_location='cpu', weights_only=True)
    noise = torch.load(folder / 'noise.pt', map_location='cpu', weights_only=True)
    ready = read(folder / 'ready.json')
    evidence = []
    for arm in ('positive', 'negative'):
        value = torch.load(folder / (arm + '.pt'), map_location='cpu', weights_only=True)
        if value['caption'] != (case['caption'] if arm == 'positive' else '') or value['scope'] != 'request_only':
            raise ValueError('Cached reasoning caption/scope differs: ' + case['id'])
        if {'image', 'first_image', 'first_rgb', 'input_canvas', 'memory', 'relation_vectors'} & set(value):
            raise ValueError('Only request-only physical evidence may enter generation')
        if not (value['words'].shape[0] == value['native_condition'].shape[0] == len(value['word_strings'])):
            raise ValueError('Qwen/native physical source words do not correspond')
        if arm == 'positive' and [w for s in value['relations'] for w in s.split()] != value['word_strings']:
            raise ValueError('MetaQuery prefix and cached physical words differ')
        value = dict(value, reasoning_source_sample=case['id'])
        evidence.append({k: v.to(device) if torch.is_tensor(v) else v for k, v in value.items()})
    if (tuple(noise.shape) != (1, 48, 21, 30, 52) or tuple(conditions['times'].shape) != (21,)
            or ready['caption'] != case['caption'] or ready['seed'] != 42 + case['index']):
        raise ValueError('Original ProPhy inputs or persisted noise seed differ')
    return dict(evidence=evidence[0], null_evidence=evidence[1],
                noise=noise.float().to(device), text=conditions['text'].float().to(device),
                null_text=conditions['null_text'].float().to(device),
                video_times=conditions['times'].float()[None].to(device), seed=ready['seed'])


def aggregate(rows):
    if not rows or any(r[k] not in range(6) for r in rows for k in ('sa', 'pc')):
        raise ValueError('Expected complete official AutoEval scores in 0..5')
    count = len(rows)
    sa = sum(r['sa'] >= 4 for r in rows)
    pc = sum(r['pc'] >= 4 for r in rows)
    joint = sum(r['sa'] >= 4 and r['pc'] >= 4 for r in rows)
    return dict(count=count, sa_mean=sum(r['sa'] for r in rows) / count,
                pc_mean=sum(r['pc'] for r in rows) / count,
                sa_pass_count=sa, pc_pass_count=pc, joint_count=joint,
                sa_pass_rate=sa / count, pc_pass_rate=pc / count, joint_pass_rate=joint / count)
