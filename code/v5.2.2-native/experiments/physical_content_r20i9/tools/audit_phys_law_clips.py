"""Prepare a fixed random sample of actual training crops for law review.

No cache replacement, model/API call, training, scoring or dataset filtering.
Images alone do not mark a sample reviewed; human/model observations are saved
separately with their uncertainty and the actual crop interval.
"""
import json
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch


HERE = Path(__file__).resolve().parents[1]


def main():
    cfg = json.loads((HERE/'configs/candidate400_1600.json').read_text())
    annotations = json.loads((HERE/'preparation/original_wisa_annotations1600.json').read_text())['records']
    manifest = json.loads((Path(cfg['paths']['cache'])/'base/manifest.json').read_text())['records']
    by_id = {row['id']:row for row in manifest}
    selected = random.Random(20261126).sample(annotations,48)
    output = HERE/'reports/phys_law_clip_audit'
    (output/'sheets').mkdir(parents=True,exist_ok=True)
    reviewed_root = Path(cfg['paths']['reviewed_reasoning_cache'])
    reviewed_ids = set(json.loads((reviewed_root/'ready.json').read_text())['samples'])
    records = []
    pages = []
    for index,annotation in enumerate(selected,1):
        row = by_id[annotation['sample']]
        cache = (reviewed_root/'input' if row['id'] in reviewed_ids
                 else Path(cfg['paths']['input_cache']))/f'{row["id"]}_text.pt'
        evidence = torch.load(cache,map_location='cpu',weights_only=True)
        assert evidence['caption'] == row['caption']
        record = dict(ordinal=index,sample=row['id'],video=row['video'],collection_label=annotation['collection_label'],
            clip_indices=row['indices'],clip_pts_seconds=[row['pts'][0],row['pts'][-1]],
            clip_span_seconds=row['pts'][-1]-row['pts'][0],
            source_duration_seconds=annotation['source_duration_seconds'],
            source_frame_count=row['source_frames'],source_fps=row['source_fps'],
            caption=row['caption'],reasoning=evidence['relations'],
            phys_law=annotation['physical_annotation']['phys_law'],
            source_caption=annotation['original_caption'])
        record['video_file_present'] = Path(row['video']).is_file()
        if not record['video_file_present']:
            raise FileNotFoundError(row['video'])
        positions = np.linspace(0,len(row['indices'])-1,9).round().astype(int).tolist()
        sheet = Image.new('RGB',(960,586),'#111111')
        draw = ImageDraw.Draw(sheet)
        draw.text((8,5),f'{index:02d} {row["id"]}  {row["pts"][0]:.3f}-{row["pts"][-1]:.3f}s / {annotation["source_duration_seconds"]:.2f}s  {annotation["collection_label"]}',fill='white')
        capture = cv2.VideoCapture(row['video'])
        g = row['geometry']
        for cell,position in enumerate(positions):
            capture.set(cv2.CAP_PROP_POS_FRAMES,row['indices'][position])
            ok,frame = capture.read()
            if not ok: raise RuntimeError(f'Could not decode {row["id"]} frame {row["indices"][position]}')
            frame = cv2.resize(frame,(g['resize_w'],g['resize_h']),interpolation=cv2.INTER_AREA)
            top,left = g['crop_top'],g['crop_left']
            frame = frame[top:top+g['h'],left:left+g['w']]
            if frame.shape[:2] != (g['h'],g['w']):
                raise ValueError('Crop geometry differs from the actual cache')
            frame = cv2.cvtColor(cv2.resize(frame,(320,180),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            x,y = cell%3*320,30+cell//3*184
            sheet.paste(Image.fromarray(frame),(x,y))
            draw.text((x+3,y+3),f'{row["pts"][position]:.3f}s',fill='#ffff00',stroke_width=1,stroke_fill='black')
        capture.release()
        sheet.save(output/'sheets'/f'{index:02d}.jpg',quality=88)
        pages.append(sheet)
        if len(pages)==4:
            page = Image.new('RGB',(960,586*4))
            for j,image in enumerate(pages):page.paste(image,(0,586*j))
            page.save(output/f'page{index//4:02d}.jpg',quality=90)
            pages=[]
        records.append(record)
    report = dict(selection='simple random sample without replacement from actual1600',seed=20261126,
        count=len(records),actual_crop_geometry_used=True,frames_per_clip=9,review_complete=False,
        caveat='Nine sampled frames can miss brief changes; ambiguous cases require denser viewing.',records=records)
    (output/'sample48.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    spans = np.array([a['clip_span_seconds'] for a in annotations])
    durations = np.array([a['source_duration_seconds'] for a in annotations])
    print(json.dumps(dict(sample_count=len(records),actual_crop_images_prepared=True,
        sample_file=str(output/'sample48.json'),full1600_clip_median=float(np.median(spans)),
        full1600_source_median=float(np.median(durations)),
        full1600_crop_fraction_median=float(np.median(spans/durations)),
        no_annotation_mismatch_rate_inferred_from_duration=True,
        caches_modified=False,new_Qwen_calls=False)))


if __name__ == '__main__': main()
