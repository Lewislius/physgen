"""Separate whole-reasoning physical extraction from request-context extraction.

The two learned64-query banks share only the immutable original Qwen weights.
Their input contexts and forward calls are separate. No request token, cached
request feature, or request-prefix KV is supplied to the physical branch.
This module is under the user's formal-training hold, not a released model.
"""
from dataclasses import dataclass
import re

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


SCHEMA = 'R20IT9-whole-reasoning-dual64-frozen-Qwen-v1'


@dataclass(frozen=True)
class WholeReasoningInput:
    input_ids: torch.Tensor
    role: str
    full_reasoning: str
    request_context: str | None
    chat_template: str
    text_memory_indices: torch.Tensor | None = None
    word_memory_indices: torch.Tensor | None = None


@dataclass(frozen=True)
class WholeReasoningInputs:
    contextual: WholeReasoningInput
    physical: WholeReasoningInput
    knowledge: WholeReasoningInput | None = None


class WholeReasoningTokenizer:
    def __init__(self, tokenizer, *, device='cuda'):
        self.tokenizer, self.device = tokenizer, device
        self.chat_template = tokenizer.chat_template
        if not isinstance(self.chat_template,str) or not self.chat_template:
            raise ValueError('Use the existing official Qwen chat template')

    def __call__(self, evidence, *, target_request, physical_knowledge=None):
        if not isinstance(target_request,str):
            raise TypeError('The semantic context needs an explicit actual request')
        lines=evidence['relations']
        if not lines or not all(isinstance(line,str) and line.strip() for line in lines):
            raise ValueError('The caller skips extraction for an absent physical condition')
        reasoning='\n'.join(lines)
        if 'word_strings' in evidence and reasoning.split()!=evidence['word_strings']:
            raise ValueError('Keep the complete original reasoning, without sentence selection')
        def encode(body,role,request,physical_text,physical_start):
            # No long fixed physical instructions compete with the actual R.
            # The physical user body is EXACTLY the complete reasoning.
            text=self.tokenizer.apply_chat_template(
                [dict(role='user',content=body)],tokenize=False,add_generation_prompt=True)
            marker='\x00'
            if marker in body:raise ValueError('Unexpected boundary marker in the original source')
            probe=self.tokenizer.apply_chat_template([dict(role='user',content=marker)],
                tokenize=False,add_generation_prompt=True)
            before,separator,after=probe.partition(marker)
            if not separator or marker in after or text!=before+body+after:
                raise ValueError('The official template changed the complete user text')
            encoded=self.tokenizer(text,add_special_tokens=False,truncation=False,
                return_offsets_mapping=True,return_tensors='pt')
            offsets=encoded['offset_mapping'][0]
            begin=len(before)+physical_start;end=begin+len(physical_text)
            indices=((offsets[:,1]>begin)&(offsets[:,0]<end)).nonzero().flatten()
            if indices.numel()==0:raise ValueError('The complete physical text has no retained source tokens')
            word_indices=[]
            for word in re.finditer(r'\S+',physical_text):
                overlap=((offsets[:,1]>begin+word.start())&
                         (offsets[:,0]<begin+word.end())).nonzero().flatten()
                if overlap.numel()==0:
                    raise ValueError('An original reasoning word lost its native-value mapping')
                word_indices.append(overlap[-1])
            return WholeReasoningInput(encoded['input_ids'].to(self.device),role,
                physical_text,request,self.chat_template,indices.to(self.device),
                torch.stack(word_indices).to(self.device))
        header='Request:\n'+target_request+'\nPhysical explanation:\n'
        contextual=encode(header+reasoning,'request_context',target_request,reasoning,len(header))
        physical=encode(reasoning,'reasoning_only',None,reasoning,0)
        knowledge=None
        if physical_knowledge is not None:
            if not isinstance(physical_knowledge,str) or not physical_knowledge.strip():
                raise ValueError('Optional physical knowledge must be a complete nonempty explanation')
            # A separate physical-text view, not a longer R+caption prefix.
            knowledge=encode(physical_knowledge,'physical_knowledge_only',None,physical_knowledge,0)
        return WholeReasoningInputs(contextual,physical,knowledge)


class WholeReasoningExtraction(nn.Module):
    """Each physical query sees the complete R, with no caption in its context."""
    def __init__(self, text_model, *, chat_template, queries=64, checkpointing=True):
        super().__init__()
        if queries!=64:
            raise ValueError('The candidate has one contextual64 and one independent physical64 bank')
        if getattr(text_model.config,'attention_dropout',0.)!=0.:
            raise ValueError('Keep the existing deterministic frozen foundation')
        self.foundation=text_model.requires_grad_(False).eval()
        self.width=text_model.config.hidden_size
        self.chat_template=chat_template
        self.checkpointing=bool(checkpointing)
        device=text_model.get_input_embeddings().weight.device
        self.contextual_queries=nn.Parameter(torch.empty(queries,self.width,device=device,dtype=torch.float32))
        self.physical_queries=nn.Parameter(torch.empty(queries,self.width,device=device,dtype=torch.float32))
        nn.init.normal_(self.contextual_queries,std=text_model.config.initializer_range)
        nn.init.normal_(self.physical_queries,std=text_model.config.initializer_range)

    def train(self,mode=True):
        super().train(mode);self.foundation.eval();return self

    def _read(self,tokens,queries):
        if (tokens.chat_template!=self.chat_template or tokens.input_ids.ndim!=2
                or tokens.input_ids.shape[0]!=1 or tokens.input_ids.shape[1]==0
                or tokens.text_memory_indices is None or tokens.text_memory_indices.numel()==0
                or tokens.word_memory_indices is None or tokens.word_memory_indices.numel()==0):
            raise ValueError('Use the complete matching official source input')
        with torch.no_grad():
            prefix=self.foundation.get_input_embeddings()(tokens.input_ids)
        features=torch.cat((prefix,queries.to(prefix.dtype)[None]),dim=1)
        count=features.shape[1]
        allowed=torch.ones(count,count,device=features.device,dtype=torch.bool).tril()
        attention=features.new_zeros(1,1,count,count).masked_fill(~allowed,float('-inf'))
        positions=torch.arange(count,device=features.device)[None]
        def execute(x,mask,pos):
            # A fresh call and explicit no-cache policy are important: a
            # request-prefix KV must never enter the R-only physical branch.
            return self.foundation(inputs_embeds=x,attention_mask=mask,position_ids=pos,
                use_cache=False,return_dict=True).last_hidden_state
        output=(checkpoint(execute,features,attention,positions,use_reentrant=False)
                if self.training and self.checkpointing and torch.is_grad_enabled()
                else execute(features,attention,positions))
        # Prefix physical-text rows never depend on future MQ input vectors;
        # the original Qwen is frozen. They remain immutable full-text evidence.
        return (output[:,-queries.shape[0]:].float(),
                output[:,tokens.text_memory_indices].detach().float(),
                output[:,tokens.word_memory_indices].detach().float())

    def forward(self,inputs):
        if not isinstance(inputs,WholeReasoningInputs):
            raise TypeError('Pass the separately constructed complete-R contexts')
        semantic,physical=inputs.contextual,inputs.physical
        if (semantic.role!='request_context' or physical.role!='reasoning_only'
                or physical.request_context is not None
                or not isinstance(semantic.request_context,str)
                or physical.full_reasoning!=semantic.full_reasoning):
            raise ValueError('The R-only branch must not consume request-context inputs')
        contextual,_,_=self._read(semantic,self.contextual_queries)
        physics,memory,words=self._read(physical,self.physical_queries)
        result=dict(contextual=contextual,physical=physics,physical_text_memory=memory,
            reasoning_word_memory=words)
        if inputs.knowledge is not None:
            knowledge=inputs.knowledge
            if knowledge.role!='physical_knowledge_only' or knowledge.request_context is not None:
                raise ValueError('The knowledge view must not consume request-context inputs')
            # Same physical reading task, separately executed on the original
            # WISA explanation. No third learned query family or Qwen update.
            result['knowledge'],result['knowledge_text_memory'],_=self._read(knowledge,self.physical_queries)
        return result

    def source_recipe(self):
        return dict(schema=SCHEMA,contextual_queries=64,physical_queries=64,
            qwen_parameter_updates=False,qwen_lora=False,
            contextual_input='current request plus complete reasoning',
            physical_input='complete reasoning only; no request or request-prefix KV',
            knowledge_view='optional complete WISA phys_law, separately read with the physical64 bank',
            physical_output='query states after seeing the entire explanation, not early word-prefix states',
            chat_template=self.chat_template)
