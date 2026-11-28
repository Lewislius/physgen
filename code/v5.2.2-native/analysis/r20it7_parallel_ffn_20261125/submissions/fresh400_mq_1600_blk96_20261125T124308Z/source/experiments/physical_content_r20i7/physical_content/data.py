"""Read existing complete-video and request-only caches without changing them."""
import json
from pathlib import Path
import torch
from physgen_native.data import valid_grid
from .content import matched_evidence


class TrainingData:
    def __init__(self, cfg):
        self.root = Path(cfg['paths']['cache'])
        records = json.loads((self.root/'base/manifest.json').read_text())['records']
        by_id = {r['id']:r for r in records if r['split'] == 'train'}
        ids = json.loads(Path(cfg['train']['sample_sequence']).read_text())['ids']
        train = cfg['train']
        if len(ids) != train['max_updates']*train['gradient_accumulation']:
            raise ValueError('Sample sequence must match the complete update budget')
        if len(set(ids)) != len(ids) or len(ids) != train['unique_samples']:
            raise ValueError('Use the declared distinct videos, without implicit repetition')
        self.rows = [by_id[name] for name in ids]
        if len({(r['video'],tuple(r['indices'])) for r in self.rows}) != len(ids):
            raise ValueError('Different sample IDs refer to the same video interval')

    def __len__(self):
        return len(self.rows)

    def get(self, index, device='cuda'):
        row = self.rows[index]
        state = torch.load(self.root/f'base/vae/{row["id"]}.pt',map_location='cpu',weights_only=True)
        text = torch.load(self.root/f'base/text/{row["id"]}.pt',map_location='cpu',weights_only=True)
        latent = state['latent'].float()
        # Wan2.2's first latent time represents frame zero, then every fourth
        # frame. Keep real sampling times; do not stretch short clips to 81/fps.
        pts = torch.tensor(row['pts'],dtype=torch.float32)
        if latent.ndim != 5 or latent.shape[:2] != (1,48):
            raise ValueError('Use the existing Wan2.2 full-video latent interface')
        if len(pts) != 1+4*(latent.shape[2]-1) or not bool((pts[1:] > pts[:-1]).all()):
            raise ValueError('Cached timestamps do not match the latent time axis')
        return dict(id=row['id'],caption=row['caption'],row=row,
            text=text.float()[None].to(device),latent=latent.to(device),
            valid=valid_grid(row,*latent.shape[-2:]).to(device),
            times=(pts[::4]-pts[0])[None].to(device))


class CachedReasoning:
    def __init__(self, cfg, device='cuda'):
        if cfg['task'] != 't2v' or cfg['input']['evidence_scope'] != 'request_only':
            raise ValueError('Only request-only T2V evidence is supported')
        self.paths,self.device = cfg['paths'],device
        self.reviewed_root = self.paths.get('reviewed_reasoning_cache')
        self.reviewed_samples = set()
        if self.reviewed_root is not None:
            self.reviewed_root = Path(self.reviewed_root)
            ready = json.loads((self.reviewed_root/'ready.json').read_text())
            self.reviewed_revision = ready['revision']
            self.reviewed_samples = set(ready['samples'])

    def input(self, sample, drop=False):
        name = sample['id']+('_null' if drop else '_text')
        reviewed = not drop and sample['id'] in self.reviewed_samples
        # A reviewed sample is one matched input/Qwen/native bundle. Never
        # combine repaired text with features from the original reasoning.
        roots = ([self.reviewed_root/'input'] if reviewed else
                 [self.paths['input_cache'],*self.paths.get('input_cache_fallbacks',[])])
        source = next((Path(root)/f'{name}.pt' for root in roots
                       if (Path(root)/f'{name}.pt').is_file()),None)
        if source is None:
            raise FileNotFoundError(f'Existing Qwen cache missing: {name}')
        evidence = torch.load(source,map_location='cpu',weights_only=True)
        word_root = self.reviewed_root/'words' if reviewed else Path(self.paths['words_cache'])
        native_root = self.reviewed_root/'native_words' if reviewed else Path(self.paths['native_words_cache'])
        words = torch.load(word_root/f'{name}.pt',map_location='cpu',weights_only=True)
        native = torch.load(native_root/f'{name}.pt',map_location='cpu',weights_only=True)
        if reviewed and any(r.get('reasoning_revision') != self.reviewed_revision
                            for r in (evidence,words,native)):
            raise ValueError('Reviewed text and both feature encodings must have one revision')
        if evidence.get('sample') != sample['id'] or evidence.get('caption') != ('' if drop else sample['caption']):
            raise ValueError('Source cache and original request disagree')
        if {'memory','relation_vectors','image','first_image','first_rgb','input_canvas'} & set(evidence):
            raise ValueError('Future/video evidence cannot enter request-only generation')
        result = matched_evidence(evidence,words,native)
        if any(str(s).strip() for s in result['relations']) == drop:
            raise ValueError('Physical condition presence disagrees with the training arm')
        return {k:v.to(self.device) if torch.is_tensor(v) else v for k,v in result.items()}
