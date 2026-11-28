"""Pin the R20IT3 short-prompt evaluation to the existing R20IT2 inputs and noise."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PAIRED = ROOT.parent/'benchmark600_upsampled'
sys.path.insert(0, str(PAIRED))
from prepare_protocol import REFERENCE, caption_lengths, read, save


def main():
    short = read(REFERENCE/'protocol.json')
    paired = read(PAIRED/'protocol.json')
    model = dict(paired['model'], name='r20it3_step0400_original')
    cache = REFERENCE/'cache'
    cases = [dict(c, generation_caption=c['caption']) for c in short['cases']]
    if (short['sampling'] != paired['sampling'] or short['evaluation'] != paired['evaluation']
            or any(original['id'] != expanded['id'] or original['caption'] != expanded['caption']
                   or original['is_hard'] != expanded['is_hard'] or original['index'] != expanded['index']
                   for original, expanded in zip(cases, paired['cases'], strict=True))):
        raise ValueError('Paired runs must use identical cases, seeds, sampler and evaluator')
    base = Path(model['base_checkpoint'])
    lengths = caption_lengths(cases, {'paths': {'wan_code': str(base.parent), 'wan_checkpoint': str(base)}})
    for case, length in zip(cases, lengths, strict=True):
        folder = cache/case['id']
        ready = read(folder/'ready.json')
        if (ready['id'] != case['id'] or ready['caption'] != case['caption']
                or ready['scope'] != 'request_only' or ready['feature_encoder'] != model['qwen_checkpoint']
                or ready['seed'] != short['sampling']['seed'] + case['index']
                or not all((folder/name).is_file() for name in ('positive.pt', 'negative.pt', 'conditions.pt', 'noise.pt'))):
            raise ValueError(f'Original input or noise is missing or mismatched for {case["id"]}')
        case['generation_umt5_tokens'] = length
    protocol = dict(short, cases=cases, model=model, workspace=str(ROOT), shards=3,
                    input_cache=str(cache), reference_cache=str(cache), reuse_prepared_inputs=True,
                    score_per_shard=True, generation_prompt_field='caption', scoring_prompt_field='caption',
                    scope='R20IT3 step0400 on the original VideoPhy2 captions for both generation and SA. '
                          'Same 600 cases, HARD180, per-case noise and AutoEval as the local R20IT2 run.')
    save(ROOT/'protocol.json', protocol)


if __name__ == '__main__':
    main()
