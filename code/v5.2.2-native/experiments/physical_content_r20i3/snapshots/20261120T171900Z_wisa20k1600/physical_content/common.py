"""R20IT3 configuration and data provenance."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import uuid
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
SCHEMA = 'R20-centered-value-write-v13'
REVISION = 'R20-centered-value-write-20261119'
ROUTE_GROUPS = ('wan_video_lora', 'enhancement', 'physics_read', 'physics_write', 'physics_video')
FEATURE_ENCODER = 'Qwen3-VL-8B-Instruct'
WISA_REVISION = 'r20ft_wisa20k_instruct_v2'

def validate_config(cfg):
    if cfg['schema_version'] != SCHEMA or cfg['revision'] != REVISION:
        raise ValueError('R20 configuration revision differs')
    if (cfg['plan'], cfg['task']) != ('IT3', 't2v'):
        raise ValueError('Candidate and task disagree')
    if cfg['initialization']['mode'] != 'official_fresh' or cfg['initialization']['project_checkpoint'] is not None:
        raise ValueError('Fresh official foundations; no project checkpoint initialization')
    if not cfg['base']['freeze_text_qkvo']:
        raise ValueError('Native text projections stay frozen')
    if cfg['base']['model'] != 'Wan2.2-TI2V-5B':
        raise ValueError('R20IT3 uses the official Wan2.2-TI2V-5B base')
    if cfg['model']['width'] != 3072 or cfg['model']['qwen_width'] != 4096:
        raise ValueError('Full-width Wan/Qwen interfaces are required')
    if cfg['model']['conditioned_ffn_rank'] is not None:
        raise ValueError('R20IT3 has no low-dimensional conditioning bottleneck')
    if cfg['mechanism'] != 30 or cfg['model']['extra_video_blocks'] != 5:
        raise ValueError('R20IT3 requires five full-grid physical video blocks')
    if cfg['model']['injection_layers'] != [0, 7, 14, 21, 28]:
        raise ValueError('R20IT3 distributed physical placement differs from the declared design')
    if cfg['model']['physical_initialization_blocks'] != cfg['model']['injection_layers']:
        raise ValueError('Physical blocks must copy the corresponding pretrained depth')
    if cfg['model']['content_anchor'] != 'native_input_words_normalized_query_enhancement':
        raise ValueError('R20IT3 must retain the R20FT normalized native query C anchor')
    if cfg['model']['content_rounds'] != 2:
        raise ValueError('R20IT3 retains exactly two shared content rounds')
    if cfg['model'].get('physical_execution') != 'source_C_base_plus_unit_rms_specific_residual_and_full_QKV_state_conditioned_response':
        raise ValueError('R20IT3 execution declaration differs')
    if cfg['model'].get('c_specific_path') != 'slot_centered_unit_rms_zero_init':
        raise ValueError('R20IT3 specific-content path declaration differs')
    if cfg['model'].get('word_memory') != 'none_pwca_removed':
        raise ValueError('R20IT3 removes the redundant raw-word PWCA path')
    if cfg['model'].get('physical_value_write') is not True:
        raise ValueError('R20IT3 must write C-conditioned physical values')
    if not 0 < float(cfg['model'].get('write_gain_init', 0)) <= 4:
        raise ValueError('R20IT3 write gain must be a declared positive calibration')
    t=cfg['train']
    if (t['effective_global_batch'], t['microbatch_per_device'], t['gradient_accumulation']) != (4, 1, 4):
        raise ValueError('Use one microbatch per device and effective batch 4')
    if not (0 < t['interface_updates'] < t['peak_end_update'] < t['max_updates']):
        raise ValueError('Training stage boundaries are out of order')
    if cfg['base']['video_lora_from_update'] != t['interface_updates'] + 1:
        raise ValueError('Video LoRA must start on the first joint update')
    if t.get('feature_revision') and (
            t['feature_revision'] != WISA_REVISION or
            t.get('sample_sequence_prefix') != t['max_updates'] * t['gradient_accumulation']):
        raise ValueError('Use the exact WISA Instruct sequence budget')
    if set(t['peak_lrs']) != set(ROUTE_GROUPS):
        raise ValueError('Parameter roles differ')
    image=cfg['task']=='i2v'
    if bool(cfg['input']['external_image'])!=image or bool(cfg['inference']['clamp_first'])!=image:
        raise ValueError('Task image boundary differs')
    if cfg['input']['future_targets_in_condition']:
        raise ValueError('Future targets cannot enter inference conditions')
    return cfg

def load_config(path, *, require_paths=False):
    cfg=deepcopy(yaml.safe_load(Path(path).read_text()))
    validate_config(cfg)
    paths=cfg['paths']
    paths['cache']=paths['train_cache']
    paths['interface']=paths['interface_output']
    paths['runs']=str(Path(paths['run_dir']).parent)
    cfg['variant_id']='R20'+cfg['plan']
    interface=int(cfg['train'].get('interface_updates',0))
    cfg['stages']={'interface':interface,'joint':cfg['train']['max_updates']-interface}
    cfg['train']['accumulation']=cfg['train']['gradient_accumulation']
    cfg['train']['text_dropout']=cfg['train']['condition_dropout']
    cfg['loss']['generation']={'tail_weight':cfg['loss']['tail'],'tail_fraction':cfg['loss']['tail_fraction']}
    return cfg

def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
    ).hexdigest()


def design_hash(cfg):
    value = deepcopy(cfg)
    value.pop('paths', None)
    value.pop('revision', None)
    value.pop('variant_id', None)
    value.pop('stages', None)
    for key in ('accumulation', 'text_dropout'):
        value.get('train', {}).pop(key, None)
    value.get('loss', {}).pop('generation', None)
    return canonical_hash(value)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    os.replace(temporary, path)


def atomic_torch(value, path):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    try:
        with temporary.open('wb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def data_ready(cfg):
    cache = Path(cfg['paths']['cache'])
    interface = Path(cfg['paths']['interface'])
    required = [cache / 'base/manifest.json', cache / 'base/null_text.pt', interface]
    for root in (Path(cfg['paths']['wan_checkpoint']), Path(cfg['paths']['qwen_checkpoint'])):
        index = root / ('diffusion_pytorch_model.safetensors.index.json'
                        if root == Path(cfg['paths']['wan_checkpoint'])
                        else 'model.safetensors.index.json')
        required.append(index)
    required += [Path(cfg['paths']['wan_checkpoint']) / 'Wan2.2_VAE.pth',
                 Path(cfg['paths']['wan_checkpoint']) / 'models_t5_umt5-xxl-enc-bf16.pth']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    rows = json.loads((cache / 'base/manifest.json').read_text())['records']
    expected = cfg['train'].get('expected_manifest_records', 3857)
    if len(rows) != expected:
        raise ValueError(f'The audited WISA cache must contain {expected} records')
    train = [row for row in rows if row['split'] == 'train']
    if not train:
        raise ValueError('Training split is empty')
    from .data import TrainingData
    available = TrainingData(cfg)
    result = dict(
        manifest_records=len(rows), manifest_train_records=len(train),
        train_records=len(available), unselected_train_records=len(train) - len(available),
        validation_records=len(rows) - len(train),
        interface=str(interface), interface_hash=sha256_file(interface),
        train_manifest_hash=sha256_file(cache / 'base/manifest.json'),
        wan_index_hash=sha256_file(Path(cfg['paths']['wan_checkpoint']) /
                                   'diffusion_pytorch_model.safetensors.index.json'),
        qwen_index_hash=sha256_file(Path(cfg['paths']['qwen_checkpoint']) /
                                    'model.safetensors.index.json'),
        data_revision=cfg['train'].get('data_revision'),
        sample_sequence_hash=sha256_file(cfg['train']['sample_sequence']),
        source='WISA train cache and frozen request-only input features',
    )
    if cfg['train'].get('feature_revision') == WISA_REVISION:
        verify_wisa_encoding(cfg, cache, interface, result['qwen_index_hash'], len(available))
    return result


def verify_wisa_encoding(cfg, cache, interface, index_hash, selected):
    import torch

    ready = json.loads((cache / 'READY.json').read_text())
    verified = json.loads((cache / 'reasoning/VALIDATED.json').read_text())
    if not (ready['training_ready'] and ready['version'] == verified['revision'] == WISA_REVISION
            and ready['feature_encoder'] == verified['feature_encoder'] == FEATURE_ENCODER
            and verified['feature_encoder_index_sha256'] == index_hash
            and ready['records'] == verified['records'] == cfg['train']['expected_manifest_records']
            and verified['arms'] == 2 * ready['records']):
        raise ValueError('WISA cache was not published and audited with the configured Instruct weights')
    for key, folder in (('input_cache', 'input'), ('words_cache', 'words'),
                        ('native_words_cache', 'native_words')):
        if Path(cfg['paths'][key]).resolve() != (cache / 'reasoning' / folder).resolve():
            raise ValueError(f'{key} is outside the published WISA feature cache')
    stats = torch.load(interface, map_location='cpu', weights_only=True)
    if (stats.get('feature_revision') != WISA_REVISION or
            stats.get('feature_encoder_index_sha256') != index_hash or
            stats.get('training_samples') != selected or
            stats.get('sample_sequence_hash') != sha256_file(cfg['train']['sample_sequence'])):
        raise ValueError('Normalization does not match the selected Instruct training sequence')


def audit(cfg):
    result = data_ready(cfg)
    result.update(
        revision=REVISION, plan=cfg['plan'], design_plan=cfg['design_plan'],
        task=cfg['task'],
        mechanism=cfg['mechanism'], sites=cfg['model']['injection_layers'],
        max_updates=cfg['train']['max_updates'],
        effective_batch=cfg['train']['effective_global_batch'],
        initialization='official Wan/Qwen/T5/VAE only; fresh project weights',
        native_text_lora=False, old_project_checkpoint=False,
        local_semantic_loss=False, st_loss=False, post_training=False,
        quality_proven=False,
    )
    return result


def is_allowed_gpu(name, policy='rtx6000'):
    normalized=re.sub(r'[^A-Z0-9]','',name.upper())
    return policy=='rtx6000' and 'H100' not in normalized and (
        'RTXPRO6000' in normalized or 'RTX6000BLACKWELL' in normalized)

TARGET_GPU_UUIDS = {
    'GPU-d46ac459-b58f-cd15-f6b1-e0b8b5156d4b',
    'GPU-a34a658e-5e10-97af-2575-51414e596bbb',
}

def gpu_guard(run):
    import torch
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if count else 'NO CUDA DEVICE'
    uuid = ''
    if count == 1:
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        if not uuid.startswith('GPU-'):
            uuid = 'GPU-' + uuid
    policy = 'rtx6000'
    accepted = (count == 1 and is_allowed_gpu(name, policy)
                and uuid in TARGET_GPU_UUIDS)
    record = dict(kind='gpu_policy', actual=name, uuid=uuid, visible_count=count,
                  accepted=accepted, resource_pool='blk-96g',
                  experiment_id=os.getenv('DET_EXPERIMENT_ID'))
    path = Path(run) / 'gpu.json'
    atomic_json(record, path)
    print(json.dumps(record), flush=True)
    if not accepted:
        raise RuntimeError(
            f'R20IT3 requires a verified RTX PRO 6000 on blk-96g, got {name} {uuid}')
    return record
