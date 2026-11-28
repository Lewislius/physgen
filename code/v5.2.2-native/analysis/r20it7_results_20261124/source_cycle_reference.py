"""Interpret existing source-cycle logs using CPU-only target references.

The per-video mean is an oracle: it has target access. It is not a deployable
baseline or evidence that the trained model actually uses a constant read.
No generation model, scoring model, checkpoint weights, or new caches are used.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F


def review(config_path, count=20):
    config = json.loads(config_path.read_text())
    paths = config['paths']
    run = Path(paths['run_dir'])
    rows = [json.loads(line) for line in (run/'train.jsonl').read_text().splitlines() if line.strip()][-count:]
    interface = torch.load(paths['interface_output'], map_location='cpu', weights_only=True)
    mean, scale = interface['mean'].float(), interface['scale'].float()
    root = Path(paths['reviewed_reasoning_cache'])
    repaired = set(json.loads((root/'ready.json').read_text())['samples'])
    results = []
    for row in rows:
        per_sample = []
        for example in row['examples']:
            if example['condition'] != 'joint':
                continue
            sid = example['id']
            word_root = root/'words' if sid in repaired else Path(paths['words_cache'])
            source = word_root/(sid+'_text.pt')
            words = torch.load(source, map_location='cpu', weights_only=True)['words'].float()
            words = (words-mean)/scale
            target = F.layer_norm(words, (words.shape[-1],))
            if target.ndim == 2:
                target = target[None]
            variance = (target-target.mean(1, keepdim=True)).square().mean()
            energy = target.square().mean()
            denominator = variance + .1*energy + 1e-8
            per_sample.append(dict(id=sid, words=target.shape[1],
                oracle_word_constant=float(variance/denominator),
                all_zero=float(energy/denominator)))
        batch = len(row['examples'])
        results.append(dict(update=row['update'], batch=batch, joint_count=len(per_sample),
            logged=float(row['source_cycle']),
            oracle_word_constant=sum(x['oracle_word_constant'] for x in per_sample)/batch,
            all_zero=sum(x['all_zero'] for x in per_sample)/batch,
            samples=per_sample))
    joint = sum(r['joint_count'] for r in results)
    averages = {key:sum(r[key]*r['batch'] for r in results)/joint
                for key in ['logged', 'oracle_word_constant', 'all_zero']}
    return dict(config=str(config_path), run=str(run), updates=[r['update'] for r in results],
        joint_examples=joint, averages_per_joint_example=averages,
        updates_logged_above_oracle_word_constant=sum(r['logged']>r['oracle_word_constant'] for r in results),
        per_update=results)


def main():
    torch.set_num_threads(2)
    project = Path(__file__).resolve().parents[2]
    exp = project/'experiments/physical_content_r20i7'
    configs = {
        'main600_2400': exp/'integration_runs/20261124T095837Z/approved_training_config.json',
        'original1600_400': exp/'submissions/fresh400_1600_blk96_20261124T114241Z/control/approved_training_config.json',
    }
    result = dict(created_at=datetime.now(timezone.utc).isoformat(),
        definition='Same frozen-normalized, per-word LayerNorm target and Var + 0.1*Energy + 1e-8 denominator as production source_cycle; use actual final20 update sample IDs and condition arms.',
        interpretation='The word-constant reference uses each target video reasoning mean, so it is a favorable oracle reference, not proof of the learned representation or causal reasoning use. Values are normalized per joint example; text-only zeros excluded consistently.',
        runs={name: review(path) for name, path in configs.items()})
    output = Path(__file__).with_suffix('.json')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    for name, record in result['runs'].items():
        print(name, json.dumps({k:record[k] for k in ['joint_examples','averages_per_joint_example','updates_logged_above_oracle_word_constant']}, ensure_ascii=False))
    print(output)


if __name__ == '__main__':
    main()
