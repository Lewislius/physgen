"""IT6 two-pass CFG with complete and unconditional conditions."""
import torch


@torch.no_grad()
def sample(model,noise,evidence,null_evidence,text,null_text,policy,*,video_times,
           mode='normal',progress=None):
    positive=model.prepare_content(evidence,text,video_times=video_times)
    negative=model.prepare_content(null_evidence,null_text,video_times=video_times)
    x=noise.clone()
    grid=torch.linspace(1,0,policy['steps']+1,device=x.device)
    grid=policy['shift']*grid/(1+(policy['shift']-1)*grid)
    for index in range(policy['steps']):
        conditional,_=model(x,grid[index],positive,mode=mode)
        unconditional,_=model(x,grid[index],negative,mode=mode)
        velocity=unconditional+policy['cfg']*(conditional-unconditional)
        x=x+(grid[index+1]-grid[index])*velocity
        if progress is not None and (index+1)%10==0:progress(index+1)
    return x
