"""Read-only metadata coverage and fixed-protocol audit, without GPU work."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source))
    import bootstrap
    from physical_content.data import TrainingData, SourcePairs, find_input
    from evaluation_inputs import protocol
    cfg = json.loads((args.source/'configs/r20it6.json').read_text())
    data = TrainingData(cfg); pairs = SourcePairs(cfg['paths']['pair_manifest'], data)
    assert len(data.rows) == len(data.by_id) == 1600
    shapes = Counter(); cases = 0; arms = 0
    def load(path):
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    for index, row in enumerate(data.rows):
        latent = load(data.root/'base/vae'/f'{row["id"]}.pt')['latent']
        assert latent.ndim == 5 and latent.shape[0] == 1 and latent.shape[2] == 21
        shapes[str(tuple(latent.shape))] += 1
        text = load(data.root/'base/text'/f'{row["id"]}.pt')
        assert text.ndim == 2 and text.shape[0] <= 512
        for drop in (False, True):
            name = row['id']+('_null' if drop else '_text')
            evidence = load(find_input(cfg, name))
            words = load(Path(cfg['paths']['words_cache'])/(name+'.pt'))
            native = load(Path(cfg['paths']['native_words_cache'])/(name+'.pt'))
            assert evidence['sample'] == native['sample'] == row['id']
            assert evidence['scope'] == native['scope'] == 'request_only'
            assert evidence['caption'] == ('' if drop else row['caption'])
            assert not ({'image', 'first_image', 'first_rgb', 'memory', 'relation_vectors'} & set(evidence))
            assert 'request_words' in evidence and evidence['request_words'].shape[-1] == 4096
            assert native['word_strings'] == words['word_strings']
            assert tuple(words['words'].shape) == (len(words['word_strings']), 4096)
            assert tuple(native['native_words'].shape) == (len(words['word_strings']), 3072)
            if not drop:
                expected = [w for relation in evidence['relations'] for w in re.findall(r'\S+', relation)]
                assert words['word_strings'] == expected, row['id']
                assert len(expected) > 0
            else:
                assert not any(str(s).strip() for s in evidence.get('relations', [])), row['id']
            arms += 1
        donor = pairs.donor(row['id'], index)
        assert donor and donor['id'] != row['id'] and donor['id'] in data.by_id
        cases += 1
    normalization = load(cfg['paths']['interface_output'])
    assert torch.isfinite(normalization['mean']).all()
    assert torch.isfinite(normalization['scale']).all() and (normalization['scale'] > 0).all()
    fixed, all_fixed = protocol('videophy60')
    _, forty = protocol('videophy40')
    full, sixhundred = protocol('all600')
    assert len(forty) == 40 and len(all_fixed) == 60 and len(sixhundred) == 600
    assert len({c['id'] for c in all_fixed}) == 60 and len({c['id'] for c in sixhundred}) == 600
    assert sum(str(c['is_hard']) == '1' for c in sixhundred) == 180
    old = Path(bootstrap.BASE)/'experiments/native_wan22_amp48_controls/inference_outputs/native_t2v_70666'
    native = json.loads((old/'full60/videophy60/manifest.json').read_text())
    by_id = {c['id']: c for c in native['cases']}
    for case in all_fixed:
        other = by_id[case['id']]
        assert case['caption'] == other['caption']
        assert Path(case['initial_noise']).resolve() == Path(other['initial_noise']).resolve()
        assert Path(case['initial_noise']).is_file()
        folder = old/('videophy40' if int(case['id'][2:]) <= 40 else 'videophy60')
        assert (folder/'cases'/case['id']/'planned.mp4').is_file()
    for key in ('steps', 'shift', 'guidance'):
        assert fixed['sampling'][key] == native['sampling'][key]
    report = dict(status='passed', training_samples=cases, training_condition_arms=arms,
        latent_shapes=dict(shapes), full_reasoning_words_preserved=True,
        training_request_scope_and_empty_null=True, source_donors_training_only=True,
        input_normalization_finite_positive=True, fixed40=40, full60=60, all600=600, hard180=180,
        existing_native60_same_captions_noise_and_sampling=True,
        new_qwen_calls=0, gpu_operations=0)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
