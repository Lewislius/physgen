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
        state = load(data.root/'base/vae'/f'{row["id"]}.pt')
        assert state['source_indices']==row['indices'] and state['source_video']==row['video']
        assert state['geometry']==row['geometry'] and state['revision']==cfg['data']['cache_revision']
        latent = state['latent']
        assert tuple(latent.shape) == (1,16,21,60,104)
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
            assert tuple(native['native_words'].shape) == (len(words['word_strings']), 1536)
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
    assert len(forty) == 40 and len(all_fixed) == 60
    eval_arms=0
    for case in all_fixed:
        prefix='videophy40' if int(case['id'][2:])<=40 else 'videophy60'
        for arm in ('positive','negative'):
            v=load(Path(cfg['paths']['inference_evidence'])/f'{prefix}_{case["id"]}'/f'{arm}.pt')
            assert v['caption']==(case['caption'] if arm=='positive' else '')
            assert v['sample']==f'{prefix}_{case["id"]}' and v['scope']=='request_only'
            assert v['native_condition'].shape==(len(v['word_strings']),1536)
            assert v['words'].shape==(len(v['word_strings']),4096)
            assert v['revision']==cfg['data']['cache_revision']
            assert torch.isfinite(v['native_condition']).all()
            eval_arms+=1
    report = dict(status='passed', training_samples=cases, training_condition_arms=arms,
        latent_shapes=dict(shapes), full_reasoning_words_preserved=True,
        training_request_scope_and_empty_null=True, source_donors_training_only=True,
        input_normalization_finite_positive=True, fixed40=40, full60=60, evaluation_arms=eval_arms,
        wan_width=1536, fps=16, VAE='Wan2.1 z16 stride4x8x8',
        new_qwen_calls=0, gpu_operations=0)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
