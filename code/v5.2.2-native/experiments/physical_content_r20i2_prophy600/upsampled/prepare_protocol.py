"""Use IT3's expanded VideoPhy2 inputs with the original IT2-400 checkpoint."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASELINE = ROOT.parent
EXPANDED = BASELINE.parent/'physical_content_r20i3/benchmark600_upsampled'
sys.path.insert(0, str(BASELINE))
from common import CHECKPOINT, case_seed, read, save


def main():
    import torch

    original = read(BASELINE/'protocol.json')
    expanded = read(EXPANDED/'protocol.json')
    cases = expanded['cases']
    if (len(cases) != 600 or len({c['id'] for c in cases}) != 600
            or sum(str(c['is_hard']) == '1' for c in cases) != 180
            or original['sampling'] != expanded['sampling']
            or original['evaluation'] != expanded['evaluation']
            or any(any(case[key] != base[key] for key in ('id', 'index', 'caption', 'is_hard', 'source_id'))
                   for case, base in zip(cases, original['cases'], strict=True))):
        raise ValueError('IT2 and IT3 VideoPhy2 case lists, sampling or evaluation differ')
    checkpoint = CHECKPOINT if CHECKPOINT.is_file() else CHECKPOINT.with_name('latest.pt')
    state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
    cfg = state['config']
    if (state['variant_id'], state['update'], state['task'], cfg['train']['max_updates']) != (
            'R20IT2', 400, 't2v', 400):
        raise ValueError('Expected the original completed 400-step IT2 run')
    sampling = original['sampling']
    fields = {'steps': 'steps', 'shift': 'shift', 'cfg': 'guidance', 'seed': 'seed',
              'num_frames': 'frames', 'width': 'width', 'height': 'height', 'sampler': 'solver'}
    if any(cfg['inference'][key] != sampling[target] for key, target in fields.items()):
        raise ValueError('The IT2 checkpoint differs from the declared sampler')
    cache = Path(expanded['input_cache'])
    for case in cases:
        folder = cache/case['id']
        ready = read(folder/'ready.json')
        if (ready['id'] != case['id'] or ready['caption'] != case['generation_caption']
                or ready['scope'] != 'request_only'
                or ready['feature_encoder'] != expanded['model']['qwen_checkpoint']
                or ready['seed'] != case_seed(sampling['seed'], case['index'])
                or not all((folder/name).is_file() for name in ('positive.pt', 'negative.pt', 'conditions.pt', 'noise.pt'))):
            raise ValueError(f'{case["id"]}: shared expanded input cache is missing or mismatched')
    model = dict(original['model'], name='r20it2_step0400_upsampled',
                 checkpoint=str(checkpoint), design_hash=state['design_hash'],
                 revision=state['revision'], qwen_checkpoint=expanded['model']['qwen_checkpoint'])
    protocol = dict(original, model=model, cases=cases, workspace=str(ROOT),
                    input_cache=str(cache), require_ada_48g=True,
                    generation_prompt_field='generation_caption', scoring_prompt_field='caption',
                    expanded_prompt_source=expanded['expanded_prompt_source'],
                    expanded_prompt_sha256=expanded['expanded_prompt_sha256'],
                    scope='R20IT2 step0400 on all 600 official expanded VideoPhy2 prompts, '
                          'using the original captions for SA. Reuses the R20IT3 expanded input '
                          'cache and keeps the original R20IT2 generation and scoring settings.')
    save(ROOT/'protocol.json', protocol)
    print(f'{len(cases)} shared expanded inputs ready, with 180 HARD cases and checkpoint {checkpoint}')


if __name__ == '__main__':
    main()
