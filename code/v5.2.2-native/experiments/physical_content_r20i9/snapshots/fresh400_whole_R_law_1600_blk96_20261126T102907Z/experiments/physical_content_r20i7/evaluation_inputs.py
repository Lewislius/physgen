"""Existing fixed40/60 text, noise and complete request-only reasoning."""
import copy
import json
from pathlib import Path
import torch

BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
FIXED = BASE/'experiments/physical_content_v7/videophy60/protocol.json'
PAIRED = tuple(f'VP{i:03d}' for i in (2,4,5,9,10,13,15,16,17,18,24,25,26,27,34,38))


def read(path):
    return json.loads(Path(path).read_text())


def protocol(suite, selected=None):
    if suite not in ('videophy40','videophy60'):
        raise ValueError('Only the currently requested fixed40/60 suites are enabled')
    record = read(FIXED)
    fields = ('id','caption','category','action','prepared_inputs','initial_noise','output',
              'geometry','seed','generation_seed')
    # Historical records also carry images and old clauses. They are not
    # request-only T2V inputs, and are not copied into this experiment's plan.
    cases = [{k:case[k] for k in fields if k in case} for case in record['cases']
             if suite == 'videophy60' or int(case['id'][2:]) <= 40]
    if selected is not None:
        if len(set(selected)) != len(selected):
            raise ValueError('A paired case must appear once')
        chosen = set(selected)
        cases = [case for case in cases if case['id'] in chosen]
        if len(cases) != len(chosen):
            raise ValueError('Selected cases differ from the fixed protocol')
    return record,cases


def sampling_policy(cfg, reference):
    policy = copy.deepcopy(cfg['inference'])
    for key,other in (('steps','steps'),('shift','shift'),('cfg','guidance')):
        if policy[key] != reference['sampling'][other]:
            raise ValueError('Sampling differs from the existing comparison protocol')
    if ((policy['num_frames'],policy['height'],policy['width']) != (81,480,832)
            or policy['fixed40_60_fps'] != reference['fps'] or reference['fps'] != 24
            or policy['sampler'] != 'shifted_euler' or policy['clamp_first']
            or policy['best_of_n'] != 1):
        raise ValueError('Use full T2V at the existing fixed40/60 geometry and frame rate')
    return policy


def load_case(case, cfg, *, device='cuda'):
    folder = Path(case['prepared_inputs'])
    cached = torch.load(folder/'conditions.pt',map_location='cpu',weights_only=True,mmap=True)
    noise = torch.load(case['initial_noise'],map_location='cpu',weights_only=True)
    if tuple(noise.shape) != (1,48,21,30,52):
        raise ValueError('Persisted full-video noise differs from Wan2.2 fixed40/60')
    prefix = 'videophy40' if int(case['id'][2:]) <= 40 else 'videophy60'
    source = Path(cfg['paths']['inference_evidence'])/f'{prefix}_{case["id"]}'
    evidence=[]
    for arm in ('positive','negative'):
        value = torch.load(source/f'{arm}.pt',map_location='cpu',weights_only=True)
        if value['caption'] != (case['caption'] if arm == 'positive' else '') or value['scope'] != 'request_only':
            raise ValueError('Reasoning cache does not match the requested caption')
        if {'image','first_image','first_rgb','input_canvas','memory','relation_vectors'} & set(value):
            raise ValueError('Images or future evidence cannot enter T2V')
        lengths = (value['words'].shape[0],value['native_condition'].shape[0],len(value['word_strings']))
        if len(set(lengths)) != 1:
            raise ValueError('Reasoning keys, values and source identities must correspond')
        value = dict(value,reasoning_source_sample=case['id'])
        evidence.append({k:v.to(device) if torch.is_tensor(v) else v for k,v in value.items()})
    times = torch.arange(0,81,4,device=device,dtype=torch.float32)[None]/24
    return dict(evidence=evidence[0],null_evidence=evidence[1],noise=noise.float().to(device),
                text=cached['text'].float().to(device),null_text=cached['null_text'].float().to(device),
                video_times=times,seed=int(case.get('generation_seed',case.get('seed',42))))


def make_plan(cfg, reference, cases, checkpoint, suite, mode):
    policy = sampling_policy(cfg,reference)
    return dict(cases=cases,suite=suite,checkpoint=str(Path(checkpoint).resolve()),
        source_checkpoint=str(Path(checkpoint).resolve()),checkpoint_step=cfg['train']['max_updates'],
        revision=cfg['version'],mode=mode,task='t2v',fps=24,
        scope='request-only T2V with persisted prompt and noise using IT6 two-pass CFG',
        training_source=cfg['train']['sample_sequence'],sampling=policy,
        evaluation=copy.deepcopy(reference['evaluation']),
        model=dict(name=cfg['version'],base_checkpoint=cfg['paths']['wan_checkpoint'],
                   source=str(Path(__file__).resolve().parent),task='t2v'),
        source_protocol='historical fixed40/60',noise_policy='existing persisted per-case FP32 noise',
        conditioning='complete contextual reasoning word features; no images or future conditions',
        reasoning_encoding_context='request plus complete reasoning; only reasoning output rows enter physical memory',
        swap_scope=('whole donor cached physical condition including donor encoding context; '
                    'native target caption and video noise retained' if mode=='reasoning_swapped' else None))
