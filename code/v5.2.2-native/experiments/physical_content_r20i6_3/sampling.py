"""Two-arm default; optional correctly separated text/physics guidance."""
import torch


@torch.no_grad()
def sample(model,noise,evidence,null_evidence,text,null_text,policy,*,mode='normal',progress=None):
    times=torch.arange(noise.shape[2],device=noise.device,dtype=torch.float32)[None]*4/policy['fps']
    content=model.prepare_content(evidence,text,physical_present=True,video_times=times)
    null=model.prepare_content(null_evidence,null_text,physical_present=False,video_times=times)
    # Equal scales telescope to two-arm CFG exactly; avoid an unnecessary
    # third network evaluation and floating-point cancellation in that case.
    separate=(policy.get('guidance','two_arm')=='separate'
              and float(policy['physics_cfg'])!=float(policy['cfg']))
    text_only=model.prepare_content(null_evidence,text,physical_present=False,video_times=times) if separate else None
    x=noise.clone();grid=torch.linspace(1,0,policy['steps']+1,device=x.device)
    grid=policy['shift']*grid/(1+(policy['shift']-1)*grid)
    for index in range(policy['steps']):
        positive,_=model(x,grid[index],content,mode=mode)
        negative,_=model(x,grid[index],null,mode=mode)
        if separate:
            caption,_=model(x,grid[index],text_only,mode=mode)
            velocity=negative+policy['cfg']*(caption-negative)+policy['physics_cfg']*(positive-caption)
        else:velocity=negative+policy['cfg']*(positive-negative)
        x=x+(grid[index+1]-grid[index])*velocity
        if progress is not None and (index+1)%10==0:progress(index+1)
    return x
