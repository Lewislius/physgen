"""Unsubmitted source-module training interface; original400/1600/bs4 budget."""
import copy
import math
import random

import torch

from experiments.physical_content_r20i9.physical_content.training_utils import condition_schedule, knowledge_schedule, lr_multiplier
from experiments.physical_content_r20i9.physical_content.objectives import video_objective
from experiments.physical_content_r20i7.physical_content.objectives import flow_task
from experiments.physical_content_r20i9.physical_content.conditions import source_condition


def role(name):
    if name.startswith('wan.') and name.endswith(('.lora_a','.lora_b')):
        if '.cross_attn.' in name:
            raise ValueError('Native caption adapters are absent from IT9')
        return 'native_video_lora'
    if name in ('extractor.queries','extractor.contextual_queries','extractor.physical_queries'):
        return 'metaquery'
    if name.startswith('enhancements.'):
        return 'physical_enhancement'
    if name.startswith('fusions.'):
        return 'physical_fusion'
    if name.startswith('associations.'):
        return 'physical_association'
    if name.startswith('physical_sites.'):
        return 'physical_ffn' if '.ffn.' in name else 'source_read'
    raise ValueError('Undeclared learned parameter: '+name)


class TrainingSession:
    def __init__(self, model, train, loss, data, evidence, tokenizer, null_text, *, autocast=True,
                 physical_knowledge=None):
        if (train['max_updates'],train['unique_samples'],train['gradient_accumulation'],
                train['phase_boundary']) != (400,1600,4,200):
            raise ValueError('Use the authorized original1600/batch4/200+200 budget')
        if train['condition_probabilities'] != {'joint':.95,'joint_null':.05}:
            raise ValueError('Train the two IT6 CFG condition arms throughout both phases')
        if train['task_probabilities'] != {'uniform':1.} or train['interface_updates'] != 0:
            raise ValueError('All modules use ordinary full-video joint training from step one')
        whole=hasattr(model,'source_concept_loss')
        knowledge=whole and getattr(model,'physical_knowledge_enabled',True)
        expected_loss={'generation','process'}|({'physical_concepts'} if knowledge else set())
        if (set(loss) != expected_loss
                or loss['generation'] != dict(tail_weight=.2, tail_fraction=.25, fine_tail=True)
                or set(loss['process']) != {'weight', 'warmup_updates'}):
            raise ValueError('Declared losses must match the actual FM/tail/process objective')
        configured = getattr(model, 'cfg', None)
        if configured is not None and (configured['train'] != train or configured['loss'] != loss):
            raise ValueError('The runtime training recipe differs from the checkpointed model recipe')
        if any(not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0
               for rate in train['peak_lrs'].values()):
            raise ValueError('Each declared learned role needs a finite positive learning rate')
        self.model,self.train,self.loss = model,copy.deepcopy(train),copy.deepcopy(loss)
        self.physical_knowledge=physical_knowledge
        if not knowledge and physical_knowledge is not None:
            raise ValueError('No annotations may enter the no-phys_law variant')
        if knowledge and self.physical_knowledge is None:
            from experiments.physical_content_r20i9.physical_content.physical_knowledge import WISAPhysicalKnowledge
            self.physical_knowledge=WISAPhysicalKnowledge(model.cfg['paths']['wisa_physical_annotations'],
                model.cfg['paths']['phys_law_revisions'])
        self.data,self.evidence,self.tokenizer = data,evidence,tokenizer
        self.device = next(model.parameters()).device
        self.null_text = null_text.to(self.device)
        self.arms = condition_schedule(train)
        self.law_arms=(knowledge_schedule(train,self.arms) if knowledge else (False,)*len(self.arms))
        if len(self.arms) != len(data):
            raise ValueError('Training arms and the original sample sequence differ')
        self.named = dict(model.named_parameters())
        if set(model.learned_names) != {n for n,p in self.named.items() if p.requires_grad}:
            raise ValueError('A declared learned source/physical/native parameter is frozen')
        groups = {}
        for name in model.learned_names:
            parameter = self.named[name]
            if parameter.dtype != torch.float32:
                raise ValueError('Every learned parameter must retain FP32 storage')
            groups.setdefault((role(name),parameter.ndim >= 2),[]).append(parameter)
        if set(train['peak_lrs']) != {r for r,_ in groups}:
            raise ValueError('Learning-rate groups must match this source-based model')
        self.optimizer = torch.optim.AdamW([
            dict(params=parameters,role=r,lr=train['peak_lrs'][r],eps=1e-8,
                 weight_decay=train['matrix_weight_decay'] if decay else 0.)
            for (r,decay),parameters in groups.items()],betas=(.9,.999),foreach=False)
        self.completed,self.cursor,self.autocast = 0,0,bool(autocast)

    def step(self):
        t,l = self.train,self.loss
        update = self.completed+1
        if update > t['max_updates']:
            raise ValueError('All declared updates are already complete')
        self.model.train()
        for group in self.optimizer.param_groups:
            group['lr'] = t['peak_lrs'][group['role']]*lr_multiplier(t,update)
        self.optimizer.zero_grad(set_to_none=True)
        averages,examples,active = {},[],0
        law_count=sum(self.law_arms[self.cursor:self.cursor+t['gradient_accumulation']])
        for micro in range(t['gradient_accumulation']):
            cursor = self.cursor+micro
            sample = self.data.get(cursor,device=self.device)
            null = self.arms[cursor] == 'joint_null'
            evidence = source_condition(self.evidence.input(sample,drop=null))
            targets=available=None
            if self.physical_knowledge is not None and self.law_arms[cursor]:
                evidence,targets,available=self.physical_knowledge.attach(evidence,sample)
            request = '' if null else sample['caption']
            seconds = float(sample['times'][0,-1]-sample['times'][0,0])
            tokens = self.tokenizer(evidence, target_request=request,
                                    presentation_seconds=seconds)
            draw = torch.rand(2,generator=torch.Generator().manual_seed(t['seed']*1000003+cursor))[1]
            sigma = (t['sigma_min']+(t['sigma_max']-t['sigma_min'])*draw).to(self.device)
            noise = torch.randn(sample['latent'].shape,device=self.device,
                generator=torch.Generator(device=self.device).manual_seed(t['seed']*2000003+cursor))
            task = flow_task(sample['latent'],noise,sigma)
            with torch.autocast(self.device.type,dtype=torch.bfloat16,
                                enabled=self.autocast,cache_enabled=False):
                content = self.model.prepare_content(evidence,self.null_text if null else sample['text'],
                    video_times=sample['times'],target_request=request,source_tokens=tokens)
                prediction = self.model(task.noisy,sigma,content)
                total,parts = video_objective(prediction,task,sample['latent'],sample['valid'],
                    update=update,process_weight=l['process']['weight'],
                    process_warmup=l['process']['warmup_updates'],physical_present=not null)
                if 'physical_concepts' in l:
                    concepts=(self.model.source_concept_loss(content,targets,available)
                        *t['gradient_accumulation']/law_count
                        if targets is not None else total.new_zeros(()))
                    weighted=l['physical_concepts']['weight']*concepts
                    total=total+weighted
                    parts.update(physical_concepts=concepts,weighted_physical_concepts=weighted)
            (total/t['gradient_accumulation']).backward()
            for key,value in dict(total=total,**parts).items():
                averages[key] = averages.get(key,0.)+float(value.detach())/t['gradient_accumulation']
            active += not null
            examples.append(dict(id=sample['id'],condition=self.arms[cursor],sigma=float(sigma),
                                 phys_law_present=self.law_arms[cursor]))
            if 'physical_concepts' in l:del concepts,weighted
            del content,prediction,parts,total,sample,evidence,tokens,noise,task,targets,available
        grouped = {}
        for group in self.optimizer.param_groups:
            grouped.setdefault(group['role'],[]).extend(group['params'])
        gradients = {r:float(torch.linalg.vector_norm(torch.stack([
            p.grad.float().norm() for p in parameters if p.grad is not None])))
            if any(p.grad is not None for p in parameters) else 0.
            for r,parameters in grouped.items()}
        total_norm = torch.nn.utils.clip_grad_norm_([self.named[n] for n in self.model.learned_names],
            t['optimizer_gradient_clip'],error_if_nonfinite=True)
        self.optimizer.step()
        self.completed,self.cursor = update,self.cursor+t['gradient_accumulation']
        averages['process_per_joint'] = (averages['process']*t['gradient_accumulation']/active
                                         if active else None)
        return dict(update=update,cursor=self.cursor,
            phase='joint_adaptation' if update <= t['phase_boundary'] else 'joint_convergence',
            examples=examples,gradients=gradients,unclipped_gradient_norm=float(total_norm),**averages)

    def record(self):
        return dict(model=self.model.learned_checkpoint(),train=copy.deepcopy(self.train),
            loss=copy.deepcopy(self.loss),optimizer=self.optimizer.state_dict(),
            update=self.completed,cursor=self.cursor,autocast=self.autocast,
            torch_rng=torch.get_rng_state(),python_rng=random.getstate(),
            cuda_rng=torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None)

    def restore(self,record):
        if (record['train'] != self.train or record['loss'] != self.loss
                or record['autocast'] != self.autocast
                or record['cursor'] != record['update']*self.train['gradient_accumulation']
                or not 0 <= record['update'] <= self.train['max_updates']):
            raise ValueError('Resume state does not match the declared training recipe')
        self.model.load_learned_checkpoint(record['model'])
        self.optimizer.load_state_dict(record['optimizer'])
        # AdamW can retain CPU step tensors by reference when restoring a
        # memory-mapped checkpoint. Own those CPU values so updates cannot
        # mutate the loaded record or keep a replaced NFS checkpoint open.
        # CUDA moments have already been copied to their parameter device.
        for state in self.optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and value.device.type == 'cpu':
                    state[key] = value.detach().clone()
        self.completed,self.cursor = record['update'],record['cursor']
        torch.set_rng_state(record['torch_rng'])
        random.setstate(record['python_rng'])
        if self.device.type == 'cuda':
            if record['cuda_rng'] is None:
                raise ValueError('CUDA training resume requires its actual RNG state')
            torch.cuda.set_rng_state_all(record['cuda_rng'])
