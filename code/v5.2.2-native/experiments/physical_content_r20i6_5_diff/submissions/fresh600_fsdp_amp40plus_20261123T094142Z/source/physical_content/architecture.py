"""Post-IT6.4 candidate; the formal training pipeline remains unsubmitted."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from physgen_native.context_alignment import native_text_context
from physgen_native.generator import sinusoidal_embedding_1d
from .content import SourceMemory
from .execution import PhysicalSite, MODES


class PhysicalVideoModel(nn.Module):
    def __init__(self, wan, interface, *, qwen_width=4096, q_heads=32, rounds=2,
                 sites=(0,7,14,21,28), routing_sites=(0,7), execution_sites=(14,21,28),
                 spatial_only_sites=(28,), query_chunk=64, checkpointing=True,local_checkpointing=None):
        super().__init__()
        self.wan = wan.requires_grad_(False).eval()
        self.checkpointing = checkpointing
        self.injection_layers = tuple(sites)
        self.routing_layers = tuple(routing_sites)
        self.execution_layers = tuple(execution_sites)
        self.spatial_only_layers = tuple(spatial_only_sites)
        if (len(set(sites)) != len(sites) or any(i<0 or i>=len(wan.blocks) for i in sites)
                or set(routing_sites) & set(execution_sites)
                or set(sites) != set(routing_sites) | set(execution_sites)
                or not set(spatial_only_sites) <= set(execution_sites)):
            raise ValueError('Invalid distinct depth assignments')
        self.register_buffer('condition_mean',interface['mean'].float())
        self.register_buffer('condition_scale',interface['scale'].float())
        if not bool(torch.isfinite(self.condition_scale).all()) or bool((self.condition_scale<=0).any()):
            raise ValueError('Invalid cached source normalization')
        self.enhancement = SourceMemory(qwen_width,wan.dim,q_heads,rounds)
        self.physical_blocks = nn.ModuleList([PhysicalSite(wan.blocks[depth],
            route_caption=depth in routing_sites,execute=depth in execution_sites,
            temporal=depth not in spatial_only_sites,chunk=query_chunk,
            checkpointing=checkpointing if local_checkpointing is None else local_checkpointing) for depth in sites])
        # Each constructor activates its trainable copies explicitly. The reader
        # and local V/O are intentionally frozen source/native value operators.
        # A blanket requires_grad_(True) would silently break this design.

    def train(self, mode=True):
        super().train(mode)
        self.wan.eval()
        return self

    def prepare_memory(self,evidence):
        words=(evidence['words'].detach().float()-self.condition_mean)/self.condition_scale
        request=(evidence['request_words'].detach().float()-self.condition_mean)/self.condition_scale
        values=evidence['native_condition'].detach().float()
        values=values[None] if values.ndim==2 else values
        keys=self.enhancement(words,request,values[0] if words.ndim==2 else values)
        return keys,values

    def prepare_content(self,evidence,text,*,video_times):
        text=text[None] if text.ndim==2 else text
        if not 0<text.shape[1]<=self.wan.text_len:
            raise ValueError('Original text length differs from the native interface')
        with torch.no_grad():
            context=native_text_context(self.wan,text.to(next(self.wan.text_embedding.parameters()).dtype))
        present=any(str(s).strip() for s in evidence.get('relations',[]))
        return dict(memory=self.prepare_memory(evidence) if present else None,context=context,
                    physical_present=present,video_times=video_times,text_length=text.shape[1])

    @staticmethod
    def execute_site(native,site,state,modulation,lengths,grid,freqs,content,target,mode):
        input_state=state
        shift,scale,gate,fs,fc,fg=(native.modulation.unsqueeze(0)+modulation.float()).unbind(2)
        features=native.norm1(state).float()*(1+scale)+shift
        state=state.float()+native.self_attn(features,lengths,grid,freqs).float()*gate
        native_query=native.norm3(state)
        semantic=state+native.cross_attn(native_query,content['context'],None)
        read,local,source_log_probability,source_values,reasoning_words=site.read(
            semantic,content['memory'],grid,content['video_times'])
        caption_delta=torch.zeros_like(semantic)
        if site.caption_route is not None and mode!='semantic_routing_off':
            caption_delta=site.caption_route(native.cross_attn,native_query,content['context'],
                                             read,content['text_length'])
            semantic=semantic+caption_delta
        output=semantic+native.ffn(native.norm2(semantic).float()*(1+fc)+fs).float()*fg
        delta=torch.zeros_like(output)
        route=output.sum()*0
        if site.execution is not None and mode!='local_execution_off':
            local_interaction,route=site.execution(output,local,read,grid,freqs,source_log_probability,source_values,target,
                                      reasoning_words=reasoning_words,video_times=content['video_times'])
            delta,difference_diagnostics=site.difference(input_state,output,modulation,lengths,grid,freqs,
                                                          content['context'],read,local,local_interaction)
        else:
            difference_diagnostics=torch.zeros(2,device=output.device,dtype=output.dtype)
        denominator=output.detach().square().mean().sqrt().clamp_min(1e-8)
        diagnostics=torch.stack((caption_delta.detach().square().mean().sqrt()/denominator,
                                 delta.detach().square().mean().sqrt()/denominator,
                                 difference_diagnostics[0],difference_diagnostics[1]))
        return output+delta,route,diagnostics

    def forward(self,noisy,sigma,content,*,mode='normal',supervision=None):
        if noisy.shape[0]!=1 or mode not in MODES:
            raise ValueError('One full video and a supported mode required')
        wan=self.wan
        wan.freqs=wan.freqs.to(noisy.device)
        x=wan.patch_embedding(noisy)
        geometry=tuple(x.shape[2:])
        if content['video_times'].shape!=(1,geometry[0]):
            raise ValueError('Presentation times and video geometry disagree')
        if supervision is not None and supervision.geometry!=geometry:
            raise ValueError('Supervision must use the actual Wan patch geometry')
        x=x.flatten(2).transpose(1,2)
        position=sigma.expand(x.shape[1])*1000
        with torch.autocast(noisy.device.type,enabled=False):
            embedding=wan.time_embedding(sinusoidal_embedding_1d(wan.freq_dim,position).float()[None])
            modulation=wan.time_projection(embedding).unflatten(-1,(6,wan.dim))
        grid=torch.tensor([geometry],dtype=torch.long)
        lengths=torch.tensor([x.shape[1]],dtype=torch.long)
        sites=dict(zip(self.injection_layers,self.physical_blocks))
        route_terms,writes=[],{}
        for depth,native in enumerate(wan.blocks):
            if depth in sites and content['physical_present'] and mode!='off':
                # Appearance similarity is only a candidate spatial-structure
                # target. It must not label cross-time physical interactions.
                site_target=supervision if depth in self.spatial_only_layers else None
                args=(native,sites[depth],x,modulation,lengths,grid,wan.freqs,content,site_target,mode)
                x,route,diagnostics=(checkpoint(self.execute_site,*args,use_reentrant=False)
                    if self.checkpointing and torch.is_grad_enabled() else self.execute_site(*args))
                if (site_target is not None and sites[depth].execution is not None
                        and mode!='local_execution_off'):
                    route_terms.append(route)
                writes[str(depth)]=dict(caption_routing_rms=diagnostics[0],local_execution_rms=diagnostics[1],
                                        neutral_block_gap_rms=diagnostics[2],conditioned_block_difference_rms=diagnostics[3])
            else:
                args=(x,modulation,lengths,grid,wan.freqs,content['context'],None)
                x=(checkpoint(native,*args,use_reentrant=False)
                   if self.checkpointing and torch.is_grad_enabled() else native(*args))
        prediction=wan.unpatchify(wan.head(x,embedding),grid)[0][None].float()
        route_loss=torch.stack(route_terms).mean() if route_terms else prediction.sum()*0
        return prediction,dict(route_structure=route_loss,writes=writes)
