"""Independent text/physics guidance; source-disabled passes retain the caption."""
import torch


def guided_velocity(empty,text,joint,*,text_cfg,physics_cfg):
    return empty+text_cfg*(text-empty)+physics_cfg*(joint-text)


@torch.no_grad()
def sample(model,noise,evidence,null_evidence,text,null_text,policy,*,video_times,
           mode='normal',progress=None):
    joint=model.prepare_content(evidence,text,video_times=video_times)
    text_only=model.prepare_content(null_evidence,text,video_times=video_times)
    empty=model.prepare_content(null_evidence,null_text,video_times=video_times)
    if text_only['physical_present'] or empty['physical_present']:
        raise ValueError('Null physical cache must disable only the physical path')
    if 'physics_cfg' not in policy:
        raise ValueError('Physical guidance must be explicitly configured')
    x=noise.clone()
    grid=torch.linspace(1,0,policy['steps']+1,device=x.device)
    grid=policy['shift']*grid/(1+(policy['shift']-1)*grid)
    for index in range(policy['steps']):
        vn,_=model(x,grid[index],empty,mode='off')
        vt,_=model(x,grid[index],text_only,mode='off')
        if mode=='off' or not joint['physical_present']:
            vc=vt
        else:
            vc,_=model(x,grid[index],joint,mode=mode)
        velocity=guided_velocity(vn,vt,vc,text_cfg=policy['cfg'],physics_cfg=policy['physics_cfg'])
        x=x+(grid[index+1]-grid[index])*velocity
        if progress is not None and (index+1)%10==0:progress(index+1)
    return x
