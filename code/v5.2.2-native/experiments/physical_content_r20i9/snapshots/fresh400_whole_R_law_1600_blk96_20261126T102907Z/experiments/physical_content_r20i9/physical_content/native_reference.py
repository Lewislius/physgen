"""Matched official Wan reference with no learned project parameters."""
import torch
from torch import nn

from .wan_base import WanVideoBase


class NativeWanReference(WanVideoBase):
    modes=('off',)

    def __init__(self,wan):
        nn.Module.__init__(self)
        self.wan=wan.eval().requires_grad_(False)
        self.sites=self.association_sites=()
        self.checkpointing=False

    def prepare_content(self,evidence,text,*,video_times,target_request,source_tokens=None,mode='off'):
        if mode!='off' or source_tokens is not None:
            raise ValueError('The official reference uses the native caption without project physics')
        text=text[0] if text.ndim==3 else text
        if text.ndim!=2 or not 0<len(text)<=self.wan.text_len:
            raise ValueError('Use the complete expanded native T5 caption')
        padded=torch.cat((text,text.new_zeros(self.wan.text_len-len(text),text.shape[1])))
        context=self.wan.text_embedding(padded[None])
        return dict(context=context,source=None,native_words=None,video_times=video_times,mode=mode)
