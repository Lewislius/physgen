"""Existing request-only source caches; no model invocation or target teacher."""
from pathlib import Path
import torch
from .data import find_input


class CachedReasoning:
    def __init__(self,cfg,device='cuda'):
        if cfg['task']!='t2v' or cfg['input']['evidence_scope']!='request_only':
            raise ValueError('This candidate consumes request-only T2V evidence')
        self.cfg,self.device=cfg,device

    def input(self,sample,drop=False):
        name=sample['id']+('_null' if drop else '_text')
        evidence=torch.load(find_input(self.cfg,name),map_location='cpu',weights_only=True)
        words=torch.load(Path(self.cfg['paths']['words_cache'])/f'{name}.pt',map_location='cpu',weights_only=True)
        native=torch.load(Path(self.cfg['paths']['native_words_cache'])/f'{name}.pt',map_location='cpu',weights_only=True)
        if (evidence.get('scope')!='request_only' or evidence.get('sample')!=sample['id']
                or evidence.get('caption')!=('' if drop else sample['caption'])):
            raise ValueError('Reasoning cache does not match the original request')
        if (native.get('scope')!='request_only' or native.get('sample')!=sample['id']
                or native['word_strings']!=words['word_strings']
                or native['native_words'].shape[0]!=words['words'].shape[0]):
            raise ValueError('Native values and Qwen keys must refer to exactly the same source words')
        if words.get('relations',evidence['relations'])!=evidence['relations']:
            raise ValueError('Reasoning and word cache contain different source text')
        if 'request_words' not in evidence:
            raise ValueError('Use the already-prepared request-word cache')
        if {'memory','relation_vectors','image','first_image','first_rgb','input_canvas'} & set(evidence):
            raise ValueError('T2V source cache contains image/future evidence')
        evidence.update({k:words[k] for k in ('words','word_groups','word_positions')})
        evidence['native_condition']=native['native_words']
        return {k:v.to(self.device) if torch.is_tensor(v) else v for k,v in evidence.items()}
