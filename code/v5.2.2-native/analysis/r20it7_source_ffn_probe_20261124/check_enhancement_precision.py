"""Check the actual source enhancement under AMP, not video-quality benefit."""
import copy
import json
from pathlib import Path
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i7.physical_content.content import SourceMemory,normalize

torch.set_num_threads(2)
torch.manual_seed(7124)
model=SourceMemory(32,24,4,dict(mean=torch.zeros(32),scale=torch.tensor(1.)),sites=5).eval()
with torch.no_grad():
    model.kv.key_update.weight.normal_(0,.05)
    for projection in model.kv.value_updates:projection.weight.normal_(0,.05)
evidence=dict(relations=['The load produces a deformation in the contacted material.'],
    words=torch.randn(12,32),native_condition=torch.randn(12,24))


def previous_enhancement(m,e):
    words=((e['words'].float()-m.mean)/m.scale)[None]
    native=e['native_condition'].float()[None]
    enhanced=words
    for block in m.blocks:
        enhanced=block(enhanced,words)
    return m.kv(normalize(enhanced),native)


changed=copy.deepcopy(model)
with torch.no_grad():
    changed.blocks[0].o.weight.add_(2e-6)
    reference=model(evidence)
    reference_changed=changed(evidence)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        previous=previous_enhancement(model,evidence)
        previous_changed=previous_enhancement(changed,evidence)
        current=model(evidence)
        current_changed=changed(evidence)
    for a,b in zip((current[0],*current[1]),(reference[0],*reference[1])):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    for a,b in zip((current_changed[0],*current_changed[1]),(reference_changed[0],*reference_changed[1])):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    current_difference=max(float((a-b).abs().max()) for a,b in zip(current_changed[1],current[1]))
    assert current_difference>0
with torch.autocast('cpu',dtype=torch.bfloat16):
    keys,values=model(evidence)
    (keys.square().mean()+torch.stack([value.square().mean() for value in values]).mean()).backward()
assert model.blocks[0].o.weight.grad.norm()>0
assert all(p.weight.grad.norm()>0 for p in model.kv.value_updates)
report=dict(schema='R20IT7-depth-values-cycle-v7',
    scope='CPU actual small SourceMemory, nonzero synthetic projections; not trained-video evidence',
    parameter_update=2e-6,
    previous_amp_fp32_value_error=max(float((a-b).abs().max()) for a,b in zip(previous[1],reference[1])),
    previous_amp_value_change=max(float((a-b).abs().max()) for a,b in zip(previous_changed[1],previous[1])),
    current_amp_value_change=current_difference,
    fp32_reference_value_change=max(float((a-b).abs().max()) for a,b in zip(reference_changed[1],reference[1])),
    current_amp_matches_fp32_exactly=True,enhancement_and_value_gradients_present=True,
    untested=['full-size CUDA cost and numerical behavior','reasoning semantic usefulness','PC/SA/Joint and generated quality'])
Path(__file__).with_name('enhancement_precision_review.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
