"""Extract chronological frames from existing videos for human visual review.

This script never loads a generation/scoring model or edits source videos.
"""
import argparse
import json
import math
from pathlib import Path
import textwrap

import cv2
from PIL import Image, ImageDraw


def frames(path, indices):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot decode {path}')
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max(indices) >= count:
        raise ValueError(f'Incomplete video {path}: {count} frames')
    selected = {}
    for index in range(max(indices) + 1):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f'Decode failed at {index}: {path}')
        if index in indices:
            selected[index] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return [selected[index] for index in indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ids', nargs='+', required=True)
    parser.add_argument('--frames', type=int, nargs='+', default=[0, 16, 32, 48, 64, 80])
    parser.add_argument('--width', type=int, default=416)
    parser.add_argument('--columns', type=int, default=6)
    parser.add_argument('--generated-label', default='IT7 600')
    parser.add_argument('--skip-native', action='store_true')
    parser.add_argument('--reference', nargs=2, action='append', default=[], metavar=('LABEL', 'EVALUATION_DIR'))
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[3]
    baseline = json.loads((project/'experiments/physical_content_r20i6/reports/native_reference_reuse.json').read_text())['reuse']['full60']['case_video_paths']
    manifest = json.loads((args.evaluation/'manifest.json').read_text())
    cases = {case['id']: case for case in manifest['cases']}
    args.output.mkdir(parents=True, exist_ok=True)
    for case_id in args.ids:
        case = cases[case_id]
        generated = args.evaluation/case['output']
        if not generated.with_suffix('.json').is_file():
            raise ValueError(f'Generation metadata not yet complete: {generated}')
        sources = [] if args.skip_native else [('Official native', Path(baseline[case_id]))]
        for label, directory in args.reference:
            reference = Path(directory)/'cases'/case_id/'planned.mp4'
            if not reference.with_suffix('.json').is_file():
                raise ValueError(f'Reference generation not complete: {reference}')
            sources.append((label, reference))
        sources.append((args.generated_label, generated))
        height = round(args.width * 480 / 832)
        columns = min(args.columns, len(args.frames))
        width = args.width * columns
        frame_rows = math.ceil(len(args.frames) / columns)
        header = 64
        row_height = frame_rows*height + 28
        canvas = Image.new('RGB', (width, header + len(sources)*row_height), '#eeeeee')
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), case_id+' | '+str(args.frames), fill='black')
        draw.multiline_text((8, 22), '\n'.join(textwrap.wrap(case['caption'], width=max(60, width//7))), fill='black')
        for row, (label, path) in enumerate(sources):
            y = header + row*row_height
            draw.text((8, y+4), label, fill='black')
            for index, frame in enumerate(frames(path, args.frames)):
                col, subrow = index % columns, index // columns
                left, top = col*args.width, y+28+subrow*height
                canvas.paste(frame.resize((args.width, height), Image.Resampling.LANCZOS), (left, top))
                draw.rectangle((left, top, left+44, top+15), fill='white')
                draw.text((left+2, top+1), str(args.frames[index]), fill='black')
        target = args.output/(case_id+'.png')
        canvas.save(target)
        target.with_suffix('.json').write_text(json.dumps(dict(case=case_id, caption=case['caption'], frames=args.frames, sources={label:str(path) for label,path in sources}, scope='Sampled chronological frames; not an all-frame certification.'), ensure_ascii=False, indent=2)+'\n')
        print(target)


if __name__ == '__main__':
    main()
