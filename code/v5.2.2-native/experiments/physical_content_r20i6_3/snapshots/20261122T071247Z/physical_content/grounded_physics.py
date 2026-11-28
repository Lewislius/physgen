"""IT6.3: caption-value routing and context-conditioned native FFN execution.

Full source C, full native width, real 3-D neighborhoods and unchanged RoPE.
No whole-block difference or extra text values; one native FFN execution.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .adaptation import NoiseSchedule

EXECUTION_MODES = ('normal','off','local_features_off','content_context_off',
                   'routing_off','execution_off','context_read_off','schedule_off','detail_off')


def split_heads(value, heads):
    return value.unflatten(-1, (heads, value.shape[-1]//heads)).transpose(1, 2)


def video_shape(state, grid):
    if state.shape[0] != 1 or grid.shape != (1, 3):
        raise ValueError('One complete video per microbatch')
    t,h,w=map(int,grid[0])
    if state.shape[1]!=t*h*w:raise ValueError('Lost native [T,H,W] geometry')
    return t,h,w


def time_coordinates(state, grid, times):
    t,h,w=video_shape(state,grid)
    if times is None or tuple(times.shape)!=(1,t):
        raise ValueError('Supply real latent-endpoint times, independently of diffusion sigma')
    seconds=times[0].to(device=state.device,dtype=torch.float32)
    if not torch.isfinite(seconds).all() or (seconds[1:]<seconds[:-1]).any():
        raise ValueError('Video timestamps must be finite and ordered')
    half=state.shape[-1]//2
    frequency=torch.exp(torch.arange(half,device=state.device).float()*(-math.log(10000.)/max(1,half-1)))
    angles=(seconds-seconds[0])[:,None]*frequency[None]*2*math.pi
    return torch.cat((angles.sin(),angles.cos()),-1).repeat_interleave(h*w,0)[None]


class LocalContext(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.norm=nn.LayerNorm(width,elementwise_affine=False)
        self.conv=nn.Conv3d(width,width,3,padding=1,padding_mode='replicate',groups=width,bias=False)

    def forward(self,state,grid):
        t,h,w=video_shape(state,grid)
        volume=self.norm(state).transpose(1,2).reshape(1,state.shape[-1],t,h,w)
        return self.conv(volume).flatten(2).transpose(1,2)


class PhysicalReader(nn.Module):
    def __init__(self,block,contextual=False):
        super().__init__();a=block.cross_attn;self.heads=a.num_heads
        self.query_norm=copy.deepcopy(block.norm3).float()
        for name in ('q','k','v','o','norm_q','norm_k'):
            setattr(self,name,copy.deepcopy(getattr(a,name)).float())
        self.local_query=nn.Linear(block.dim,block.dim,bias=False)
        self.time_query=nn.Linear(block.dim,block.dim,bias=False)
        self.read_norm=nn.LayerNorm(block.dim,bias=False)
        nn.init.zeros_(self.local_query.weight);nn.init.zeros_(self.time_query.weight)
        if contextual:
            self.context_norm=nn.LayerNorm(block.dim,elementwise_affine=False)
            self.context_query=nn.Linear(block.dim,block.dim,bias=False)
            nn.init.eye_(self.context_query.weight)

    def forward(self,state,local,memory,grid,times,*,visual_context=None):
        f=self.query_norm(state)+self.local_query(local)+self.time_query(time_coordinates(state,grid,times))
        if hasattr(self,'context_query'):
            if visual_context is None:
                raise ValueError('Contextual reading must use its actual video context')
            f=f+self.context_query(self.context_norm(visual_context))
        elif visual_context is not None:
            raise ValueError('Unconfigured visual-context reader')
        q=split_heads(self.norm_q(self.q(f)),self.heads)
        k=split_heads(self.norm_k(self.k(memory)),self.heads)
        v=split_heads(self.v(memory),self.heads)
        read=F.scaled_dot_product_attention(q,k,v)
        return self.read_norm(self.o(read.transpose(1,2).flatten(2)))


def routing_attention(attention, features, context, route_query, route_key, text_length):
    """Exact QK+B with native V/O, without allocating a full attention bias.

    Concatenate the two dot-product factors; explicitly retain the ORIGINAL
    head scale. Pad V with zeros for FlashAttention's equal-head-dim contract.
    Padding gets no new routing bias, but keeps the native attention policy.
    """
    from wan.modules.model import flash_attention
    b,n,d=features.shape[0],attention.num_heads,attention.head_dim
    q=attention.norm_q(attention.q(features)).reshape(b,-1,n,d)
    k=attention.norm_k(attention.k(context)).reshape(b,-1,n,d)
    v=attention.v(context).reshape(b,-1,n,d)
    qr=route_query.reshape(b,-1,n,d).to(q.dtype)
    kr=route_key.reshape(b,-1,n,d).to(k.dtype)
    valid=torch.arange(context.shape[1],device=context.device)<text_length
    kr=kr*valid[None,:,None,None]
    result=flash_attention(torch.cat((q,qr),-1),torch.cat((k,kr),-1),
        F.pad(v,(0,d)),softmax_scale=d**-0.5)
    return attention.o(result[...,:d].flatten(2))


def neighborhood_indices(grid,device,size):
    t,h,w=map(int,grid[0]);radius=size//2
    if size<1 or size%2!=1:raise ValueError('Odd positive 3-D window required')
    coords=torch.stack(torch.meshgrid(torch.arange(t,device=device),torch.arange(h,device=device),
        torch.arange(w,device=device),indexing='ij'),-1).reshape(-1,3)
    axis=torch.arange(-radius,radius+1,device=device)
    offsets=torch.stack(torch.meshgrid(axis,axis,axis,indexing='ij'),-1).reshape(-1,3)
    neighbor=coords[:,None,:]+offsets[None]
    bounds=torch.tensor((t,h,w),device=device)
    valid=((neighbor>=0)&(neighbor<bounds)).all(-1)
    clipped=torch.minimum(neighbor.clamp_min(0),bounds-1)
    indices=(clipped[...,0]*h+clipped[...,1])*w+clipped[...,2]
    return indices,valid


def local_attention_3d(q,k,v,grid,size=5,query_batch=128):
    """Centered sliding 3-D attention, no flatten-axis window or cyclic wrap.

    Query batching is a memory schedule, not video/condition segmentation.
    Every query has exactly its valid 3-D neighbors in the original full video.
    """
    if q.shape[0]!=1:raise ValueError('Whole-video microbatch must be one')
    indices,valid=neighborhood_indices(grid,q.device,size)
    def read(q_part,all_k,all_v,index,mask):
        keys=all_k[0,index].permute(0,2,1,3)
        values=all_v[0,index].permute(0,2,1,3)
        query=q_part[0].unsqueeze(2)
        answer=F.scaled_dot_product_attention(query,keys,values,attn_mask=mask[:,None,None,:])
        return answer.squeeze(2)[None]
    parts=[]
    for begin in range(0,q.shape[1],query_batch):
        end=min(q.shape[1],begin+query_batch)
        args=(q[:,begin:end],k,v,indices[begin:end],valid[begin:end])
        parts.append(checkpoint(read,*args,use_reentrant=False)
            if torch.is_grad_enabled() and any(x.requires_grad for x in (q,k,v)) else read(*args))
    return torch.cat(parts,1)


class ContentVideoContext(nn.Module):
    def __init__(self,block,global_context,window=5,query_batch=128):
        super().__init__()
        self.attention=copy.deepcopy(block.self_attn).float().requires_grad_(True)
        self.norm=copy.deepcopy(block.norm1).float()
        self.query_condition=nn.Linear(block.dim,block.dim,bias=False)
        self.key_condition=nn.Linear(block.dim,block.dim,bias=False)
        nn.init.zeros_(self.query_condition.weight);nn.init.zeros_(self.key_condition.weight)
        self.global_context=global_context;self.window=window;self.query_batch=query_batch

    def forward(self,native_input,read,grid,freqs,shift,scale,lengths):
        from wan.modules.model import rope_apply,flash_attention
        a=self.attention;video_shape(native_input,grid)
        # The official copy sees this depth's actual PRE-self-attention state.
        f=self.norm(native_input).float()*(1+scale)+shift
        shape=(1,native_input.shape[1],a.num_heads,a.head_dim)
        q=a.norm_q(a.q(f)+self.query_condition(read)).reshape(shape)
        k=a.norm_k(a.k(f)+self.key_condition(read)).reshape(shape)
        v=a.v(f).reshape(shape)
        q=rope_apply(q,grid,freqs).to(v.dtype);k=rope_apply(k,grid,freqs).to(v.dtype)
        if self.global_context:out=flash_attention(q,k,v,k_lens=lengths)
        else:out=local_attention_3d(q,k,v,grid,self.window,self.query_batch)
        return a.o(out.flatten(2))


class PhysicalExecution(nn.Module):
    def __init__(self,block,*,routing=False,execution=False,global_context=False,
                 window=5,query_batch=128):
        super().__init__();d=block.dim
        if routing==execution:raise ValueError('Each declared site has one execution responsibility')
        self.routing_enabled=routing;self.execution_enabled=execution
        self.local=LocalContext(d);self.reader=PhysicalReader(block).requires_grad_(True)
        self.schedule=NoiseSchedule()
        if routing:
            self.route_query=nn.Linear(d,d,bias=False)
            self.route_key=copy.deepcopy(block.cross_attn.k).float().requires_grad_(True)
            nn.init.zeros_(self.route_query.weight)  # key is nonzero: route learns immediately
        if execution:
            self.temporal=ContentVideoContext(block,global_context,window,query_batch)
            # A separate, independently learned read, AFTER content association.
            # Do not broadcast a frame average or reuse the initial reader's weights.
            self.context_reader=PhysicalReader(block,contextual=True).requires_grad_(True)
            self.condition=nn.Linear(d,d,bias=False)
            self.visual=nn.Linear(3*d,d,bias=False)
            self.ffn_update=nn.Linear(d,d,bias=False)
            nn.init.zeros_(self.ffn_update.weight)

    def forward(self,native,state,mod,lengths,grid,freqs,context,memory,*,
                source_present=True,caption_present=True,
                text_length=None,mode='normal',video_times=None,diffusion_sigma=None):
        if mode not in EXECUTION_MODES:
            raise ValueError(mode)
        shift,scale,gate,fs,fc,fg=(native.modulation.unsqueeze(0)+mod.float()).unbind(2)
        update=native.self_attn(native.norm1(state).float()*(1+scale)+shift,lengths,grid,freqs)
        post_self=state.float()+update.float()*gate
        active=source_present and mode!='off'
        if active and diffusion_sigma is None:
            raise ValueError('Physical schedule requires the actual diffusion sigma')
        strength=self.schedule(diffusion_sigma) if active and mode!='schedule_off' else 1.
        if active and self.routing_enabled and mode!='routing_off':
            local=self.local(post_self,grid)
            if mode=='local_features_off':local=local*0
            read=self.reader(post_self,local,memory,grid,video_times)
            text_update=routing_attention(native.cross_attn,native.norm3(post_self),context,
                strength*self.route_query(read),native.cross_attn.norm_k(self.route_key(context)),text_length)
        else:text_update=native.cross_attn(native.norm3(post_self),context,None)
        semantic=post_self+text_update
        features=native.norm2(semantic).float()*(1+fc)+fs
        operand=torch.zeros_like(features)
        if active and self.execution_enabled and mode!='execution_off':
            local=self.local(semantic,grid)
            if mode=='local_features_off':local=local*0
            read=self.reader(semantic,local,memory,grid,video_times)
            temporal=self.temporal(state,read,grid,freqs,shift,scale,lengths)
            if mode=='content_context_off':temporal=temporal*0
            if mode!='context_read_off':
                read=self.context_reader(semantic,local,memory,grid,video_times,visual_context=temporal)
            operand=strength*self.ffn_update(F.silu(self.condition(read))*
                self.visual(torch.cat((features,local,temporal),-1)))
        # The pretrained FFN is already token-local. Use its actual normalized
        # input/temporal modulation and ONE execution, not a free output write.
        result=semantic+native.ffn(features+operand).float()*fg
        ratio=operand.detach().square().mean().sqrt()/features.detach().square().mean().sqrt().clamp_min(1e-8)
        return result,ratio
