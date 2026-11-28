"""Reuse existing fixed40/60 and ALL600 caches; no preprocessing or teachers."""
import json
from pathlib import Path
import torch
from bootstrap import BASE

FIXED=BASE/'experiments/physical_content_v7/videophy60/protocol.json'
FULL=BASE/'experiments/physical_content_r20i2_prophy600/protocol.json'


def read(path):
    return json.loads(Path(path).read_text())


def protocol_fps(suite):
    if suite not in ('videophy40', 'videophy60', 'all600'):
        raise ValueError(suite)
    return 16 if suite == 'all600' else 24


def protocol(suite,selected=None):
    record=read(FULL if suite=='all600' else FIXED)
    if suite=='all600':record['cache']=str(FULL.parent/'cache')
    cases=record['cases']
    if suite=='videophy40':cases=[c for c in cases if int(c['id'][2:])<=40]
    elif suite not in ('videophy60','all600'):raise ValueError(suite)
    if selected:
        chosen=set(selected)
        cases=[c for c in cases if c['id'] in chosen]
        if len(cases)!=len(chosen):raise ValueError('Cases differ from the fixed protocol')
    return record,cases


def load_case(case,cfg,record,suite,device='cuda',with_reasoning=True):
    if suite=='all600':
        folder=Path(record['cache'])/case['id']
        conditions=torch.load(folder/'conditions.pt',map_location='cpu',weights_only=True)
        noise_path=folder/'noise.pt'
        evidence_folder=folder
        seed=int(read(folder/'ready.json')['seed'])
    else:
        folder=Path(case['prepared_inputs'])
        conditions=torch.load(folder/'conditions.pt',map_location='cpu',weights_only=True,mmap=True)
        noise_path=Path(case['initial_noise'])
        prefix='videophy40' if int(case['id'][2:])<=40 else 'videophy60'
        evidence_folder=Path(cfg['paths']['inference_evidence'])/f'{prefix}_{case["id"]}'
        seed=42
    evidence=[]
    for arm in ('positive','negative') if with_reasoning else ():
        value=torch.load(evidence_folder/f'{arm}.pt',map_location='cpu',weights_only=True)
        expected=case['caption'] if arm=='positive' else ''
        if value['caption']!=expected or value['scope']!='request_only':
            raise ValueError('Cached condition does not match the requested T2V input')
        if {'image','first_image','memory','relation_vectors'}&set(value):
            raise ValueError('Image-conditioned or future evidence cannot enter T2V')
        if value['words'].shape[0]!=value['native_condition'].shape[0]:
            raise ValueError('Full-source native/Qwen word correspondence differs')
        evidence.append({k:v.to(device) if torch.is_tensor(v) else v for k,v in value.items()})
    if not with_reasoning:evidence=[None,None]
    text={key:conditions[key].float().to(device) for key in ('text','null_text')}
    noise=torch.load(noise_path,map_location='cpu',weights_only=True).float().to(device)
    frames = cfg['inference']['num_frames']
    times = torch.arange(0, frames, 4, device=device, dtype=torch.float32)[None]/protocol_fps(suite)
    if noise.shape[2] != times.shape[1]:
        raise ValueError('Persisted noise and causal VAE endpoint times disagree')
    return dict(evidence=evidence[0],null_evidence=evidence[1],noise=noise,seed=seed,
                video_times=times,**text)
