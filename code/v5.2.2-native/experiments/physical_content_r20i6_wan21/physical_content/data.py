"""Read the existing1600 videos and condition caches without re-encoding."""
import json
from pathlib import Path
import torch
from physgen_native.data import valid_grid


def find_input(cfg, name):
    for root in [cfg['paths']['input_cache'], *cfg['paths'].get('input_cache_fallbacks', [])]:
        path = Path(root)/f'{name}.pt'
        if path.is_file():
            return path
    raise FileNotFoundError(name)


class TrainingData:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = Path(cfg['paths']['cache'])
        records = json.loads((self.root/'base/manifest.json').read_text())['records']
        by_id = {r['id']:r for r in records if r['split']=='train'}
        ids = json.loads(Path(cfg['train']['sample_sequence']).read_text())['ids']
        if len(ids) != cfg['train']['max_updates']*cfg['train']['gradient_accumulation']:
            raise ValueError('Training sequence does not match the fixed update budget')
        self.rows = [by_id[i] for i in ids]
        self.by_id = {r['id']:r for r in self.rows}

    def __len__(self):
        return len(self.rows)

    def get(self, index, device='cuda'):
        row = self.rows[index]
        state = torch.load(self.root/f'base/vae/{row["id"]}.pt',map_location='cpu',weights_only=True)
        text = torch.load(self.root/f'base/text/{row["id"]}.pt',map_location='cpu',weights_only=True)
        if (tuple(state['latent'].shape) != (1, *self.cfg['data']['latent_shape'])
                or state.get('revision') != self.cfg['data']['cache_revision']
                or state.get('source_indices') != row['indices']
                or state.get('source_video') != row['video']):
            raise ValueError('Wan2.1 VAE cache or original video window differs')
        return dict(id=row['id'],caption=row['caption'],row=row,
            text=text.float()[None].to(device), latent=state['latent'].float().to(device),
            valid=valid_grid(row, state['latent'].shape[-2], state['latent'].shape[-1]).to(device),
            times=torch.tensor([row['pts'][i]-row['pts'][0] for i in range(0,81,4)],
                               device=device).float()[None])


class SourcePairs:
    def __init__(self, path, data):
        record = json.loads(Path(path).read_text())
        if record['ids'] != [r['id'] for r in data.rows]:
            raise ValueError('Source pairs must belong to this exact training set/order')
        self.pairs = record['pairs']
        self.rows = data.by_id

    def donor(self, sample_id, cursor):
        candidates = self.pairs[sample_id]
        if not candidates:
            return None
        key = candidates[cursor % len(candidates)]
        row = self.rows[key]
        return dict(id=key, caption=row['caption'], row=row)
