"""Extract chronological RGB sheets from already generated live previews.

This host-side tool neither generates videos nor assigns quality scores.
Initialization and learned previews retain separate rows and provenance.
"""
import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw


INDICES = (0, 16, 32, 48, 64, 80)


def frames(path):
    capture = cv2.VideoCapture(str(path))
    result = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            result.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if len(result) != 81:
        raise ValueError(f'Expected a complete81-frame preview: {path}: {len(result)}')
    return result


def extract(preview, output, initial=None):
    preview, output = Path(preview), Path(output)
    manifest = json.loads((preview/'manifest.json').read_text())
    status = json.loads((preview/'status.json').read_text())
    if (manifest['original_prompts'] is not True or manifest['official_scoring'] is not False
            or status['update'] != manifest['in_memory_training_update']):
        raise ValueError('Use the actual declared live preview, not another generation')
    sources = [(f'update{status["update"]}', preview)]
    if initial is not None:
        initial = Path(initial)
        baseline = json.loads((initial/'manifest.json').read_text())
        if (baseline['in_memory_training_update'] != 0
                or any(baseline[key] != manifest[key]
                       for key in ('cases', 'revision', 'sampling', 'fps', 'original_prompts'))):
            raise ValueError('The initialization and learned preview conditions differ')
        sources.insert(0, ('initial', initial))
    output.mkdir(parents=True, exist_ok=True)
    products = []
    for case in manifest['cases']:
        case_id = case['id']
        sheet = Image.new('RGB', (1248, 516*len(sources)), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        provenance = []
        for source_index, (label, directory) in enumerate(sources):
            video = directory/'cases'/case_id/'planned.mp4'
            metadata = json.loads(video.with_suffix('.json').read_text())
            if (metadata['case'] != case_id or metadata['caption'] != case['caption']
                    or metadata['prompt_variant'] != 'original'
                    or metadata['sampling'] != manifest['sampling']):
                raise ValueError('Video metadata does not match the original-prompt preview')
            sequence = frames(video)
            for n, index in enumerate(INDICES):
                x, y = (n % 3)*416, source_index*516+(n // 3)*258
                draw.text((x+5, y+3), f'{label} {case_id} frame{index}/80', fill='white')
                sheet.paste(Image.fromarray(sequence[index]).resize((416, 240)), (x, y+18))
            provenance.append(dict(label=label, video=str(video), metadata=metadata))
        path = output/f'{case_id}.png'
        sheet.save(path)
        products.append(dict(case=case_id, sheet=str(path), sources=provenance))
    record = dict(preview=str(preview), initialization=str(initial) if initial else None,
        frame_indices=list(INDICES), decoded_frames_per_video=81, products=products,
        actual_visual_review_pending=True, official_scores_changed=False,
        quality_gain_proven=False, model_or_training_changed=False)
    (output/'inputs.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--initial', type=Path)
    args = parser.parse_args()
    result = extract(args.preview, args.output, args.initial)
    for product in result['products']:
        print(product['sheet'])
