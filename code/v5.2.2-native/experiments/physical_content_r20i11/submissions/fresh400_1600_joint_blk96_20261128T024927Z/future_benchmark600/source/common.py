"""Existing original-caption ALL600 inputs; no preparation or model changes."""
import copy
import csv
import json
import os
from pathlib import Path

# Data stay in the shared project when these small helpers are copied into
# an immutable submission directory. Model code is selected separately.
BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
REFERENCE = BASE / 'experiments/physical_content_r20i2_prophy600'
CACHE = REFERENCE / 'cache'
VERSION = 'R20IT11-cooperative-physical-generation-v2'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def protocol():
    reference = read(REFERENCE / 'protocol.json')
    cases = reference['cases']
    with Path(reference['dataset']).open() as handle:
        # The CSV has3397 scored videos and600 exact prompt strings. Preserve
        # the existing first-occurrence prompt order and annotation choice.
        # Do not strip captions: two official entries differ by trailing space.
        first = {}
        for row in csv.DictReader(handle):
            first.setdefault(row['caption'], row)
        official = list(first.values())
    if (len(cases) != 600 or len(official) != 600
            or len({c['id'] for c in cases}) != 600
            or sum(str(c['is_hard']) == '1' for c in cases) != 180):
        raise ValueError('Expected the existing official ALL600/HARD180 list')
    for index, (case, row) in enumerate(zip(cases, official)):
        if (case['index'] != index or case['id'] != f'PV{index+1:04d}'
                or case['caption'] != row['caption']
                or str(case['is_hard']) != row['is_hard']):
            raise ValueError('Original caption/order/HARD membership differs')
    fields = ('id', 'index', 'source_id', 'physvid_key', 'caption',
              'category', 'action', 'is_hard')
    return reference, [{k: c[k] for k in fields if k in c} for c in cases]


def partition(cases, shard, count):
    if type(count) is not int or not 1 <= count <= 4 or not 0 <= shard < count:
        raise ValueError('Use one to four disjoint whole-video workers')
    return [case for case in cases if case['index'] % count == shard]


def make_plan(cfg, source, checkpoint):
    if cfg['version'] != VERSION or cfg['task'] != 't2v' or cfg.get('use_phys_law') is not False:
        raise ValueError('Use the declared reasoning-only IT11 T2V model')
    reference, cases = protocol()
    policy = copy.deepcopy(cfg['inference'])
    expected = (50, 5., 5., 81, 480, 832, 'shifted_euler', False, 1, 16)
    actual = tuple(policy[k] for k in ('steps', 'shift', 'cfg', 'num_frames',
        'height', 'width', 'sampler', 'clamp_first', 'best_of_n', 'all600_fps'))
    if actual != expected or any(policy[k] != reference['sampling'][other]
            for k, other in (('steps', 'steps'), ('shift', 'shift'), ('cfg', 'guidance'))):
        raise ValueError('Use the declared original-caption Euler50/CFG5 protocol')
    return dict(cases=cases, suite='all600', task='t2v', mode='normal', fps=16,
        checkpoint=str(Path(checkpoint).resolve()), checkpoint_step=400,
        revision=cfg['version'], sampling=policy,
        evaluation=dict(reference['evaluation'], joint_threshold=4),
        scope='IT11 original-caption T2V; official ALL600/HARD180',
        model=dict(name=cfg['version'], source=str(Path(source).resolve()),
                   base_checkpoint=cfg['paths']['wan_checkpoint']),
        source_protocol=str(REFERENCE / 'protocol.json'), source_cache=str(CACHE),
        generation_prompts='original_videophy2_caption',
        scoring_prompts='original_videophy2_caption',
        source_context='complete_reasoning_only; no cached Qwen/request features',
        phys_law_enabled=False, best_of_n=1,
        noise_policy='existing persisted FP32 noise, seed42+case.index',
        time_conditioning='latent RGB frame indices0,4,...80 divided by actual16fps',
        last_frame_seconds=5., exported_video_seconds=81/16,
        score_parser='existing official VideoPhy2 parser including zero fallback',
        hard180_policy='official is_hard subset of these same600 videos')


def load_case(case, device='cuda'):
    import torch
    from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition
    folder = CACHE / case['id']
    ready = read(folder / 'ready.json')
    conditions = torch.load(folder / 'conditions.pt', map_location='cpu', weights_only=True)
    noise = torch.load(folder / 'noise.pt', map_location='cpu', weights_only=True)
    if (ready['caption'] != case['caption'] or ready['scope'] != 'request_only'
            or ready['seed'] != 42 + case['index']
            or noise.shape != (1, 48, 21, 30, 52)):
        raise ValueError('Existing original-caption input/noise identity differs')
    evidence = []
    for arm in ('positive', 'negative'):
        raw = torch.load(folder / f'{arm}.pt', map_location='cpu', weights_only=True)
        if (raw['caption'] != (case['caption'] if arm == 'positive' else '')
                or raw['scope'] != 'request_only'
                or {'image', 'first_image', 'first_rgb', 'input_canvas',
                    'memory', 'relation_vectors', 'phys_law'} & set(raw)):
            raise ValueError('Use only complete existing request-only reasoning')
        value = source_condition(raw)
        if arm == 'positive':
            if (not value['relations'] or value['native_condition'].shape
                    != (len(value['word_strings']), 3072)):
                raise ValueError('Complete reasoning and native word values must agree')
        elif any(str(s).strip() for s in value['relations']):
            raise ValueError('The actual CFG-negative condition must contain no physics')
        evidence.append({k: v.to(device) if torch.is_tensor(v) else v for k, v in value.items()})
    # Old conditions.times end at3.33s. They are retained on disk but do not
    # describe the16fps video generated by this new adapter.
    times = torch.arange(0, 81, 4, dtype=torch.float32, device=device)[None] / 16
    return dict(evidence=evidence[0], null_evidence=evidence[1],
        noise=noise.float().to(device), text=conditions['text'].float().to(device),
        null_text=conditions['null_text'].float().to(device), video_times=times,
        seed=ready['seed'])


def identity(plan, case):
    return dict(checkpoint=plan['checkpoint'], checkpoint_step=400,
        revision=plan['revision'], model_source=plan['model']['source'],
        case=case['id'], caption=case['caption'], generation_caption=case['caption'],
        mode='normal', sampling=plan['sampling'], fps=16, prompt_variant='original',
        seed=42+case['index'], time_conditioning=plan['time_conditioning'])


def aggregate(rows):
    if not rows or any(type(r[k]) is not int or not 0 <= r[k] <= 5
                       for r in rows for k in ('sa', 'pc')):
        raise ValueError('Expected complete official scores in0..5')
    n = len(rows)
    counts = dict(sa_pass_count=sum(r['sa'] >= 4 for r in rows),
                  pc_pass_count=sum(r['pc'] >= 4 for r in rows),
                  joint_count=sum(r['sa'] >= 4 and r['pc'] >= 4 for r in rows))
    return dict(count=n, sa_mean=sum(r['sa'] for r in rows)/n,
        pc_mean=sum(r['pc'] for r in rows)/n, **counts,
        sa_pass_rate=counts['sa_pass_count']/n, pc_pass_rate=counts['pc_pass_count']/n,
        joint_pass_rate=counts['joint_count']/n)
