"""Official Wan only: no project weights, LoRA or physical branch."""
import math
import torch
from torch import nn
from physgen_native.generator import load_wan
from physical_content.wan_loader import ensure_wan_namespace


class NativeBaseline(nn.Module):
    def __init__(self,cfg,device='cuda',wan=None):
        super().__init__()
        if wan is None:
            ensure_wan_namespace(cfg)
            wan=load_wan(cfg,device)
        self.wan=wan.eval().requires_grad_(False)

    def prepare_content(self,evidence,text):
        return text[None] if text.ndim==2 else text

    def forward(self,noisy,sigma,content,mode='normal'):
        if mode!='normal':raise ValueError('Native baseline has no physical modes')
        length=math.prod(noisy.shape[2:])//math.prod(self.wan.patch_size)
        return self.wan([noisy[0]],sigma.reshape(1)*1000,[content[0]],length)[0][None],{}
