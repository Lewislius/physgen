"""Matched visual panels and exposure summaries; no automatic quality verdict."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
CASES = ['VP001', 'VP005', 'VP008', 'VP009', 'VP012', 'VP016']
MODES = ['normal', 'no_c', 'value_off', 'process_off', 'text_frozen']


def main():
    destination = ROOT / 'review'
    destination.mkdir(exist_ok=True)
    metrics = {}
    for case in CASES:
        rows = []
        metrics[case] = {}
        for mode in MODES:
            base = ROOT / 'outputs' / ('normal' if mode == 'normal' else 'controls/' + mode)
            file = base / 'videophy40/cases' / case / 'planned.mp4'
            if not file.exists() or not file.with_suffix('.json').exists():
                continue
            cap = cv2.VideoCapture(str(file))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frames, statistics = [], []
            for index in range(0, count, 4):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, bgr = cap.read()
                if not ok:
                    raise RuntimeError(f'Cannot decode {file}:{index}')
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                small = cv2.resize(rgb, (208, 120), interpolation=cv2.INTER_AREA)
                luminance = small @ np.array([.2126, .7152, .0722]) / 255
                bins = small.astype(np.int32) // 16
                index_bin = bins[..., 0] * 256 + bins[..., 1] * 16 + bins[..., 2]
                statistics.append(dict(mean_luma=float(luminance.mean()),
                    dark_fraction=float((luminance < .08).mean()),
                    bright_fraction=float((luminance > .92).mean()),
                    largest_color_bin_fraction=float(np.bincount(index_bin.ravel(), minlength=4096).max()/index_bin.size)))
                if index in (8, 40, 72):
                    frames.append(Image.fromarray(rgb).resize((320, 185)))
            cap.release()
            metrics[case][mode] = {k: float(np.mean([s[k] for s in statistics])) for k in statistics[0]}
            metrics[case][mode]['sampled_frames'] = len(statistics)
            rows.append((mode, frames))
        if not rows:
            continue
        canvas = Image.new('RGB', (1120, 210*len(rows)+30), '#181c22')
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), case + ' | early / middle / late; matched checkpoint, prompt and noise', fill='white')
        for i, (mode, frames) in enumerate(rows):
            draw.text((8, 45+210*i), mode, fill='white')
            for j, frame in enumerate(frames):
                canvas.paste(frame, (155+j*320, 30+210*i))
        canvas.save(destination / (case+'.jpg'), quality=90)
    data = dict(scope='Targeted failure cases, sampled-frame diagnostics only; not perceptual quality or physics scores',
                frames='every fourth frame; early/middle/late panel at frames 8,40,72',
                hardware_note='Normal on RTX6000; controls on assigned AMP device', cases=metrics)
    (destination / 'metrics.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(json.dumps({case: list(rows) for case, rows in metrics.items()}))


if __name__ == '__main__':
    main()
