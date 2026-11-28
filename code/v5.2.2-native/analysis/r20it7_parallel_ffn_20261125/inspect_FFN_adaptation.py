"""Read actual same-depth400-step matrix changes; no GPU or new evaluation.

Weight displacement can constrain a basis-drift explanation, but cannot prove
that a particular displacement caused image degradation or source dependence.
"""
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent


def measurements(current, initial):
    # FP32 cosine_similarity on a44M-element vector can accumulate enough
    # normalization error to exceed1. Do not clamp that error into a seemingly
    # valid result. Accumulate actual products in small FP64 chunks instead.
    left,right = current.flatten(),initial.flatten()
    products = [[],[],[],[]]
    maximum = 0.
    for start in range(0,left.numel(),1<<20):
        a,b = left[start:start+(1<<20)].double(),right[start:start+(1<<20)].double()
        difference = a-b
        for values,value in zip(products,((a*a).sum(),(b*b).sum(),
                                         (a*b).sum(),(difference*difference).sum())):
            values.append(float(value))
        maximum = max(maximum,float(difference.abs().max()))
    aa,bb,ab,dd = map(math.fsum,products)
    if not bb > 0:
        raise ValueError('A pretrained matrix unexpectedly has zero norm')
    return dict(relative_weight_change=math.sqrt(dd/bb),
        relative_weight_norm=math.sqrt(aa/bb),
        cosine_to_official=ab/math.sqrt(aa*bb),max_abs_weight_change=maximum)


def norm(value):
    flat = value.flatten()
    return math.sqrt(math.fsum(float(flat[start:start+(1<<20)].double().square().sum())
                     for start in range(0,flat.numel(),1<<20)))


def main():
    torch.set_num_threads(2)
    registry = json.loads((HERE/'submissions/latest_formal.json').read_text())
    cfg = json.loads(Path(registry['config']).read_text())
    checkpoint = Path(registry['run_dir'])/'step0400.pt'
    record = torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    if record['update'] != 400 or record['config'] != cfg:
        raise ValueError('Inspect only this declared complete MQ model')
    learned = record['model']
    root = Path(cfg['paths']['wan_checkpoint'])
    mapping = json.loads((root/'diffusion_pytorch_model.safetensors.index.json').read_text())['weight_map']
    def official(name):
        with safe_open(str(root/mapping[name]),framework='pt',device='cpu') as shard:
            return shard.get_tensor(name)
    results = []
    for index,depth in enumerate(cfg['model']['injection_layers']):
        row = dict(layer=depth,FFN={},source_QK={})
        for part,location in (('up',0),('down',2)):
            original = official(f'blocks.{depth}.ffn.{location}.weight')
            physical = learned[f'physical_sites.{index}.ffn.{part}.weight']
            row['FFN'][part] = measurements(physical,original)
            # Same checkpoint's native adapter, relative to the same W0.
            prefix = f'wan.blocks.{depth}.ffn.{location}'
            delta = learned[prefix+'.lora_b'] @ learned[prefix+'.lora_a']
            row['FFN'][part]['native_LoRA_relative_update'] = norm(delta)/norm(original)
            del original,physical,delta
        bias = official(f'blocks.{depth}.ffn.0.bias').float()
        current_bias = learned[f'physical_sites.{index}.ffn.up.bias']
        row['FFN']['up_bias_max_abs_change'] = float((current_bias-bias).abs().max())
        for part in ('q','k'):
            row['source_QK'][part] = measurements(
                learned[f'physical_sites.{index}.reader.{part}.weight'],
                official(f'blocks.{depth}.cross_attn.{part}.weight'))
        results.append(row)
    output = dict(experiment_id=registry['experiment_id'],checkpoint=str(checkpoint),
        official_foundation=str(root),updates=400,matrices=results,
        matrix_statistics_accumulation='chunked FP64, no cosine clamping',
        interpretation='Relative matrix displacement only. Normal/control generation is still required to identify effects; a small displacement can change a nonlinear response and a large displacement is not automatically harmful.',
        GPU_used=False,new_videos_or_scores=False)
    (HERE/'FFN_adaptation400.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(experiment_id=registry['experiment_id'],layer_changes=[dict(
        layer=row['layer'],physical_up=row['FFN']['up']['relative_weight_change'],
        physical_down=row['FFN']['down']['relative_weight_change'],
        native_up=row['FFN']['up']['native_LoRA_relative_update'],
        native_down=row['FFN']['down']['native_LoRA_relative_update']) for row in results],
        no_causal_quality_claim=True),ensure_ascii=False))


if __name__ == '__main__': main()
