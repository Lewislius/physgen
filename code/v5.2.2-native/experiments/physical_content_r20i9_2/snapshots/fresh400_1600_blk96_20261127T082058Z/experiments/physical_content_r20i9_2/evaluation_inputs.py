"""Existing fixed protocol with explicit online R-only condition provenance.

This is an unsubmitted integration entry, not a new evaluation request. The
current MQ run continues to use its own immutable inputs and manifests.
"""
from pathlib import Path
import json
import torch

from experiments.physical_content_r20i7.evaluation_inputs import (
    PAIRED, protocol as original_protocol, sampling_policy, load_case as load_existing_case,
    make_plan as make_existing_plan)
from experiments.physical_content_r20i9_2.physical_content.conditions import source_condition
from experiments.physical_content_r20i9_2.physical_content.state_model import StatePhysicalWan as SourcePhysicalWan
SOURCE_SCHEMA = 'R20IT9.2-dual64-actual-Qwen-input-full-law-v1'
from experiments.physical_content_r20i9_2.generation_prompts import expanded_cases,OFFICIAL_SOURCE,PAPER


def protocol(suite,selected=None,*,prompt_variant='expanded'):
    if prompt_variant not in ('original','expanded'):
        raise ValueError('Report original and expanded prompt protocols separately')
    reference,cases=original_protocol(suite,selected)
    expanded=expanded_cases(cases)
    if prompt_variant=='expanded':return reference,expanded
    return reference,[dict(case,generation_caption=case['caption'],
        generation_inputs=case['prepared_inputs'],generation_input_case=case['id'],
        generation_prompt_variant='original',
        physical_knowledge_caption=large['generation_caption'])
        for case,large in zip(cases,expanded)]


def load_case(case, cfg, *, device='cuda',use_phys_law=True):
    if case.get('generation_prompt_variant')=='original':
        metadata=json.loads((Path(case['prepared_inputs'])/'input.json').read_text())
        if (metadata['prompt']!=case['caption'] or metadata['frames']!=81
                or metadata['fps']!=24):
            raise ValueError('The original native T5 cache must match the actual short prompt')
        loaded=load_existing_case(case,cfg,device=device)
        loaded['evidence']=source_condition(loaded['evidence'])
        loaded['null_evidence']=source_condition(loaded['null_evidence'])
        return attach_law(loaded,case,cfg,use_phys_law)
    if 'generation_inputs' not in case:
        raise ValueError('Future40/60/16 must use the official expanded generation inputs')
    folder=Path(case['generation_inputs'])
    ready=json.loads((folder/'ready.json').read_text())
    if ready['caption']!=case['generation_caption'] or ready['scope']!='request_only':
        raise ValueError('Native T5/reasoning cache must match the exact calibrated expanded request')
    cached=torch.load(folder/'conditions.pt',map_location='cpu',weights_only=True,mmap=True)
    noise=torch.load(case['initial_noise'],map_location='cpu',weights_only=True)
    if tuple(noise.shape)!=(1,48,21,30,52):
        raise ValueError('Keep the fixed persisted noise, not the expanded600 cache noise')
    evidence=[]
    for arm in ('positive','negative'):
        value=torch.load(folder/f'{arm}.pt',map_location='cpu',weights_only=True)
        if value['caption']!=(case['generation_caption'] if arm=='positive' else ''):
            raise ValueError('Reasoning and native caption features must refer to the actual generation request')
        if value['scope']!='request_only':raise ValueError('Use text-only T2V physical evidence')
        if arm=='positive' and case.get('native_input_revision'):
            if (ready.get('relations')!=value['relations']
                    or (case.get('reviewed_relations') is not None and
                        value['relations']!=case['reviewed_relations'])
                    or ready.get('native_input_revision')!=case['native_input_revision']
                    or value['native_condition'].shape!=(len(value['word_strings']),3072)
                    or not bool(torch.isfinite(value['native_condition']).all())):
                raise ValueError('Reviewed R and its actual native values must be one matched prepared input')
        value=dict(value,reasoning_source_sample=case['id'])
        evidence.append({k:v.to(device) if torch.is_tensor(v) else v for k,v in value.items()})
    if (cached['text'].ndim!=3 or cached['text'].shape[0]!=1
            or cached['text'].shape[-1]!=4096 or cached['text'].shape[1]>512):
        raise ValueError('The expanded request must use its actual full native T5 sequence')
    loaded=dict(evidence=evidence[0],null_evidence=evidence[1],
        noise=noise.float().to(device),text=cached['text'].float().to(device),
        null_text=cached['null_text'].float().to(device),
        video_times=torch.arange(0,81,4,device=device,dtype=torch.float32)[None]/24,
        seed=int(case.get('generation_seed',case.get('seed',42))))
    loaded['evidence'] = source_condition(loaded['evidence'])
    loaded['null_evidence'] = source_condition(loaded['null_evidence'])
    return attach_law(loaded,case,cfg,use_phys_law)


def attach_law(loaded,case,cfg,use_phys_law):
    if use_phys_law and cfg['paths'].get('inference_physical_knowledge'):
        law=json.loads((Path(cfg['paths']['inference_physical_knowledge'])/f'{case["id"]}.json').read_text())
        origin=case.get('physical_knowledge_caption',case['generation_caption'])
        if law['case']!=case['id'] or law['generation_caption']!=origin or not law['phys_law'].strip():
            raise ValueError('Use the approved same-case physical knowledge with explicit prompt provenance')
        loaded['evidence']['phys_law']=law['phys_law']
        loaded['evidence']['physical_knowledge_source']={'source':law['source'],'case':case['id'],
            'derived_from_prompt_variant':'expanded','derived_from_caption':origin}
    return loaded


def make_plan(cfg, reference, cases, checkpoint, suite, mode,*,use_phys_law=True,prompt_variant='expanded'):
    if cfg['version'] != SourcePhysicalWan.schema:
        raise ValueError('The evaluation must load the actual complete-source model recipe')
    if mode not in (*SourcePhysicalWan.modes, 'native_reference'):
        raise ValueError('Use an actual complete-source inference intervention')
    plan = make_existing_plan(cfg, reference, cases, checkpoint, suite, mode)
    plan['generation_prompt_variant']=prompt_variant
    plan['model']['source'] = str(Path(__file__).resolve().parent)
    plan['conditioning'] = (
        f'official VideoPhy2 {prompt_variant} native caption plus complete matching reasoning; '
        'frozen Qwen with separate contextual64 and R-only64, full-law physical conditions; '
        'no cached Qwen/request feature values')
    plan['reasoning_encoding_context'] = (
        'contextual64 sees actual generation request plus full R; physical64 sees full R only; '
        'full phys_law independently encoded and read as physical values, request enters queries only')
    plan['physical_source_schema'] = SOURCE_SCHEMA
    plan['physical_source_encoding_enabled'] = mode != 'off'
    plan['metaquery_enhancement_enabled'] = mode != 'off'
    plan['physical_enhancement_iterations']=0 if mode=='physical_iterations_off' else cfg['model']['physical_iterations']
    plan['phys_law_enabled']=(bool(use_phys_law and cfg.get('use_phys_law',True)
        and cfg['paths'].get('inference_physical_knowledge'))
        and mode not in ('off','phys_law_off','reasoning_swapped_no_law','physical_reasoning_swapped_no_law'))
    plan['phys_law_training_enabled']=cfg.get('use_phys_law',True)
    plan['inference_phys_law_source']=(cfg['paths'].get('inference_physical_knowledge')
        if plan['phys_law_enabled'] else None)
    if not plan['phys_law_enabled']:
        plan['conditioning']=f'{prompt_variant} native caption plus complete corresponding causal reasoning; no phys_law execution'
    plan['qwen_weight_updates'] = False
    plan['native_caption_adaptation'] = None
    plan['physical_reader_value_output'] = ('restored same-depth official initialization'
        if mode == 'physical_vo_initial' else 'learned independent full-width V/O')
    plan['cached_Qwen_feature_values_used'] = False
    plan['generation_prompt_source']=(OFFICIAL_SOURCE if prompt_variant=='expanded'
        else 'historical fixed40/60 original VideoPhy2 captions')
    plan['generation_prompt_reference']=PAPER if prompt_variant=='expanded' else None
    plan['generation_prompt_field']='generation_caption'
    plan['scoring_prompt_field']='caption'
    plan['all_controls_share_generation_caption']=True
    plan['swap_scope'] = (
        'complete donor reasoning text and corresponding native reasoning-word anchors; '
        'reasoning replaced in both semantic and physical views under the TARGET request; '
        'target native caption, persisted noise and video times unchanged; '
        'no cached donor-request representations; target phys_law retained in reasoning_swapped '
        'and absent in reasoning_swapped_no_law'
        if mode in ('reasoning_swapped','reasoning_swapped_no_law') else None)
    if mode in ('physical_reasoning_swapped','physical_reasoning_swapped_no_law'):
        plan['swap_scope']='Diagnostic physical-R-only replacement; target semantic MQ held; not the primary whole-R swap'
    plan['state_feedback_enabled'] = mode not in ('off','physical_feedback_off','physical_iterations_off','native_reference')
    plan['joint_process_evidence_enabled'] = mode not in (
        'off', 'physical_feedback_off', 'physical_temporal_evidence_off',
        'physical_iterations_off', 'native_reference')
    plan['physical_video_value_response_enabled'] = mode not in ('off','physical_value_off','physical_association_off','native_reference')
    plan['physical_content_processing_enabled']=mode not in ('off','physical_content_enhancement_off','native_reference')
    plan['native_caption_physical_fusion_enabled']=mode not in ('off','semantic_physical_fusion_off','native_reference')
    plan['phys_law_provenance']='approved same-case knowledge written from official expanded text, not benchmark annotations' if plan['phys_law_enabled'] else None
    if mode=='native_reference':
        plan['checkpoint']=str(Path(cfg['paths']['wan_checkpoint']).resolve())
        plan['source_checkpoint']=plan['checkpoint']
        plan['checkpoint_step']=0
        plan['training_source']=None
        plan['revision']=f'official-Wan2.2-native-{prompt_variant}-reference'
        plan['model']['name']=f'official Wan2.2 native, same {prompt_variant} prompts and persisted noise'
        plan['model']['source']=cfg['paths']['wan_code']
        plan['conditioning']=f'official {prompt_variant} native caption only, no project LoRA or physics'
        plan['physical_source_encoding_enabled']=False
        plan['metaquery_enhancement_enabled']=False
        plan['phys_law_enabled']=False
        plan['phys_law_training_enabled']=False
        plan['learned_project_weights_loaded']=False
    return plan
