"""Pair existing fixed40 evidence with the repair; no generation or auto visual pass."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT.parent
IDS = [f'VP{i:03d}' for i in range(1, 41)]
SOURCES = {
    'official_native': EXPERIMENTS/'native_wan22_amp48_controls/inference_outputs/native_t2v_70666/videophy40',
    'FT': EXPERIMENTS/'physical_content_r20f/inference_outputs/r20ft_grounded_physical_response400/step0400_seed42/videophy40',
    'IT2': EXPERIMENTS/'physical_content_r20i2/inference_outputs/r20it2_dual_branch400/step0400_seed42/videophy40',
    'IT3': EXPERIMENTS/'physical_content_r20i3/inference_outputs/r20it3_centered_value400/step0400_seed42/videophy40',
    'IT5_failed_v21': ROOT/'inference_outputs/r20it5_process400/step0400_seed42/videophy40',
}
CANDIDATE = ROOT/'inference_outputs/r20it5_visual_repair400/step0400_seed42/videophy40'


def load(folder):
    document = json.loads((folder/'scores.json').read_text())
    rows = {r['id']: r for r in document['cases']}
    if len(document['cases']) != 40 or set(rows) != set(IDS):
        raise ValueError(f'Not a complete fixed40: {folder}')
    metadata = {}
    for case in IDS:
        path = folder/'cases'/case/'planned.json'
        value = json.loads(path.read_text())
        sampler = value['sampler']
        if value['task'] != 't2v' or value.get('first_frame_used', False) or value.get('canvas'):
            raise ValueError(f'Image condition or task mismatch: {path}')
        signature = dict(caption=value['caption'], seed=value['seed'],
            steps=sampler['steps'], shift=sampler['shift'],
            cfg=sampler.get('cfg', sampler.get('guidance')),
            frames=sampler.get('num_frames', sampler.get('frames')),
            width=sampler['width'], height=sampler['height'])
        metadata[case] = signature
    summary = dict(SA=sum(r['sa'] for r in rows.values())/40,
                   PC=sum(r['pc'] for r in rows.values())/40,
                   Joint=sum(r['sa'] >= 4 and r['pc'] >= 4 for r in rows.values()), n=40)
    return rows, metadata, summary


def main():
    path = ROOT/'reports/repair_comparison40.json'
    previous = json.loads(path.read_text()) if path.exists() else {}
    previous_reviews = {r['id']: r.get('visual_review', {}) for r in previous.get('cases', [])}
    data, result = {}, {'references': {}, 'comparison_scope': 'same fixed40 T2V requests and recorded sampler parameters',
        'hardware_note': 'Official baseline AMP; R-series RTX. Not identical hardware.',
        'visual_quality_automatically_passed': False,
        'full600_or_ProPhy_superiority_proven': False}
    reference_protocol = None
    folders = dict(SOURCES)
    if (CANDIDATE/'scores.json').is_file():
        folders['IT5_repair_v23'] = CANDIDATE
    for label, folder in folders.items():
        rows, metadata, summary = load(folder)
        if reference_protocol is None:
            reference_protocol = metadata
        if metadata != reference_protocol:
            raise ValueError(f'Protocol differs for {label}; do not silently aggregate')
        data[label] = rows
        result['references'][label] = dict(**summary, scores=str(folder/'scores.json'))
    candidate = data.get('IT5_repair_v23')
    result['status'] = 'paired_scores_ready_visual_review_required' if candidate else 'awaiting_repair_fixed40'
    result['requested_targets'] = dict(PC=3.85, SA=3.25, Joint=13,
        visual_requirements=['natural rich scenes and color', 'moving shape and texture clarity',
                             'no catastrophic distortion or blobs', 'complete ordered physical process with expected outcome'])
    result['cases'] = []
    for case in IDS:
        row = dict(id=case, caption=reference_protocol[case]['caption'], references={})
        for label, folder in folders.items():
            score = data[label][case]
            row['references'][label] = dict(SA=score['sa'], PC=score['pc'],
                video=str(folder/'cases'/case/'planned.mp4'))
        row['visual_review'] = dict(reviewed=False, notes='', passed=None)
        row['visual_review'].update(previous_reviews.get(case, {}))
        if candidate:
            row['repair_minus_reference'] = {label: dict(
                SA=candidate[case]['sa']-other[case]['sa'], PC=candidate[case]['pc']-other[case]['pc'])
                for label, other in data.items() if label != 'IT5_repair_v23'}
        result['cases'].append(row)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('cases',)},ensure_ascii=False))


if __name__ == '__main__':
    main()
