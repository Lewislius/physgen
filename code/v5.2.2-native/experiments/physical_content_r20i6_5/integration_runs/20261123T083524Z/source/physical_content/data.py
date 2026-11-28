"""Read the selected distinct training videos and their matched condition caches."""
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
        if len(set(ids)) != cfg['train']['unique_samples'] or len(set(ids)) != len(ids):
            raise ValueError('Every training read must use a distinct selected sample')
        self.rows = [by_id[i] for i in ids]
        if len({(r['video'], tuple(r['indices'])) for r in self.rows}) != len(ids):
            raise ValueError('Different training IDs refer to the same video clip')
        self.by_id = {r['id']:r for r in self.rows}

    def __len__(self):
        return len(self.rows)

    def get(self, index, device='cuda'):
        row = self.rows[index]
        state = torch.load(self.root/f'base/vae/{row["id"]}.pt',map_location='cpu',weights_only=True)
        text = torch.load(self.root/f'base/text/{row["id"]}.pt',map_location='cpu',weights_only=True)
        return dict(id=row['id'],caption=row['caption'],row=row,
            text=text.float()[None].to(device), latent=state['latent'].float().to(device),
            valid=valid_grid(row, state['latent'].shape[-2], state['latent'].shape[-1]).to(device),
            times=torch.tensor([row['pts'][i]-row['pts'][0] for i in range(0,81,4)],
                               device=device).float()[None])

