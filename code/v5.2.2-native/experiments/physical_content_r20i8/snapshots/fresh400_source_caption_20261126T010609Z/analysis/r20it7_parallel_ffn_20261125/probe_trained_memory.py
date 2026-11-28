"""Measure word/common value energy in the evaluated IT7 checkpoint only."""
import json
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i7.physical_content.content import SourceMemory, normalize


def stats(value):
    value = value.float()
    average = value.mean(-2, keepdim=True)
    energy = value.square().mean()
    return dict(rms=float(energy.sqrt()),
                word_mean_energy_fraction=float(average.square().mean()/(energy+1e-20)))


def main():
    torch.set_num_threads(4)
    path = ROOT/'experiments/physical_content_r20i7/runs/fresh400_1600_blk96_20261124T114241Z/step0400.pt'
    record = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    memory = SourceMemory(4096, 3072, 32, record['constants'], sites=5).eval().requires_grad_(False)
    weights = {k.removeprefix('enhancement.'): v for k, v in record['model'].items()
               if k.startswith('enhancement.')}
    memory.load_state_dict({**weights, **record['constants']})
    folder = Path(record['config']['paths']['inference_evidence'])
    report = {}
    with torch.no_grad():
        for name in ['VP004', 'VP016', 'VP025', 'VP027', 'VP038']:
            evidence = torch.load(folder/f'videophy40_{name}/positive.pt', map_location='cpu', weights_only=True)
            words = (evidence['words'].float()-memory.mean)/memory.scale
            enhanced = words[None]
            for block in memory.blocks:
                enhanced = block(enhanced, words[None])
            enhanced = normalize(enhanced)
            keys, values = memory(evidence)
            report[name] = dict(raw_qwen=stats(normalize(words)), enhanced=stats(enhanced),
                                native=stats(evidence['native_condition']),
                                values=[stats(value) for value in values])
    result = dict(scope='Measured IT7 step0400: five existing evaluation sources, memory only; not video forward or causal attribution of quality', samples=report)
    (HERE/'trained_memory_probe.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
