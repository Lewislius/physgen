"""Read completed matched40 outputs; retain manual video review, never auto-pass it."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / 'physical_content_r20i5'
spec = importlib.util.spec_from_file_location('repair_reference_report', OLD/'reports/compare_visual_repair.py')
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
OUTPUT = ROOT/'reports/comparison40.json'
SOURCES = dict(reference.SOURCES, IT5_repair_v23=reference.CANDIDATE,
    IT5_2=ROOT/'inference_outputs/r20it5_2_threeway400/step0400_seed42/videophy40')


def guidance(folder, ids):
    signatures = set()
    for case in ids:
        value = json.loads((folder/'cases'/case/'planned.json').read_text())
        sampler, declared = value['sampler'], value.get('guidance', {})
        if not isinstance(declared, dict):
            declared = {}
        signatures.add(json.dumps(dict(kind=declared.get('kind', 'historical native/coupled CFG'),
            text_cfg=sampler.get('cfg', sampler.get('guidance')),
            physical_scale=sampler.get('physical_scale', declared.get('physical_scale'))), sort_keys=True))
    if len(signatures) != 1:
        raise ValueError(f'Mixed inference policies in {folder}')
    return json.loads(signatures.pop())


def main():
    previous = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    notes = {r['id']: r.get('visual_review', {}) for r in previous.get('cases', [])}
    report = dict(scope='same fixed40 T2V prompts, seed42, resolution, frames, steps and text CFG; physical guidance deliberately differs',
        comparisons={}, pending=[], cases=[],
        hardware_note='Historical official baseline AMP; R-series RTX.',
        numeric_targets=dict(PC=3.85, SA=3.25, Joint=13),
        visual_quality_passed=None, matched_full600_superiority_proven=False)
    rows, signature = {}, None
    for name, folder in SOURCES.items():
        if not (folder/'scores.json').is_file():
            report['pending'].append(name)
            continue
        scores, protocol, summary = reference.load(folder)
        if signature is None:
            signature = protocol
        elif signature != protocol:
            raise ValueError(f'Caption/noise/sampling protocol mismatch: {name}')
        rows[name] = scores
        report['comparisons'][name] = dict(**summary, source=str(folder/'scores.json'),
                                           inference=guidance(folder, reference.IDS))
    for case in reference.IDS:
        row = dict(id=case, caption=signature[case]['caption'], models={})
        for name, scores in rows.items():
            score = scores[case]
            row['models'][name] = dict(SA=score['sa'], PC=score['pc'],
                joint=score['sa']>=4 and score['pc']>=4,
                video=str(SOURCES[name]/'cases'/case/'planned.mp4'))
        row['visual_review'] = notes.get(case, dict(reviewed=False, notes='', passed=None))
        report['cases'].append(row)
    if 'IT5_2' in rows:
        scores = report['comparisons']['IT5_2']
        report['fixed40_numeric_targets_met'] = all(scores[k]>=v for k,v in report['numeric_targets'].items())
        report['paired_differences'] = {}
        for name, baseline in rows.items():
            if name == 'IT5_2':
                continue
            diff = {}
            for metric in ('sa', 'pc'):
                deltas = [rows['IT5_2'][case][metric]-baseline[case][metric] for case in reference.IDS]
                diff[metric] = dict(mean=sum(deltas)/40, wins=sum(d>0 for d in deltas),
                                   ties=sum(d==0 for d in deltas), losses=sum(d<0 for d in deltas))
            a = {c for c,r in rows['IT5_2'].items() if r['sa']>=4 and r['pc']>=4}
            b = {c for c,r in baseline.items() if r['sa']>=4 and r['pc']>=4}
            diff['joint'] = dict(gained=sorted(a-b), lost=sorted(b-a), count_change=len(a)-len(b))
            report['paired_differences'][name] = diff
    paired = SOURCES['IT5_2'].parent/'paired_summary.json'
    if paired.is_file():
        report['paired16'] = json.loads(paired.read_text())
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(pending=report['pending'], comparisons={k:{f:v[f] for f in ('SA','PC','Joint','n')} for k,v in report['comparisons'].items()}), ensure_ascii=False))


if __name__ == '__main__':
    main()
