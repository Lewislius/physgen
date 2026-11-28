"""Reuse the approved IT9 inputs. Never generate new text or overwrite caches."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i9_2.evaluation_inputs import protocol, load_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    law = bool(cfg.get('use_phys_law', True))
    checked=[]
    for variant in cfg['evaluation']['prompt_variants']:
      _, cases = protocol('videophy60',prompt_variant=variant)
      for case in cases:
        folder = Path(case['generation_inputs'])
        for name in (('input.json','conditions.pt') if variant=='original' else
                     ('ready.json','conditions.pt','positive.pt','negative.pt')):
            if not (folder/name).is_file():
                raise FileNotFoundError('Approved IT9 input missing; do not regenerate automatically: '+str(folder/name))
        if law and not (Path(cfg['paths']['inference_physical_knowledge'])/(case['id']+'.json')).is_file():
            raise FileNotFoundError('The approved complete law input is missing: '+case['id'])
        if not args.describe:
            load_case(case, cfg, device='cpu', use_phys_law=law)
      checked.append(dict(prompt_variant=variant,cases=len(cases)))
    print(json.dumps(dict(status='existing_IT9_inputs_available' if args.describe else 'existing_IT9_inputs_reused',
        protocols=checked, phys_law=law, new_text_generation=False,
        new_feature_encoding=False, existing_cache_overwritten=False)))


if __name__ == '__main__':
    main()
