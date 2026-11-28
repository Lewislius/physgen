"""Inspect full-source context and denser actual crops for ambiguous law cases."""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


HERE=Path(__file__).resolve().parents[1]


def main():
    output=HERE/'reports/phys_law_clip_audit'
    rows=json.loads((output/'sample48.json').read_text())['records']
    chosen=(6,10,16,19,20,26,31,34,36,37,39,42,46)
    (output/'source_context').mkdir(exist_ok=True)
    (output/'dense_crops').mkdir(exist_ok=True)
    for number in chosen:
        row=rows[number-1]
        cap=cv2.VideoCapture(row['video'])
        for kind,indices,columns,width in (
            ('source_context',np.linspace(0,row['source_frame_count']-1,16).round().astype(int),4,320),
            ('dense_crops',row['clip_indices'],9,160)):
            height=round(width*9/16)
            sheet=Image.new('RGB',(columns*width,28+((len(indices)+columns-1)//columns)*(height+3)),'#111111')
            draw=ImageDraw.Draw(sheet)
            draw.text((6,5),f'{number:02d} {row["sample"]} {kind} crop={row["clip_pts_seconds"]}',fill='white')
            for index,frame_number in enumerate(indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(frame_number))
                ok,frame=cap.read()
                if not ok:raise RuntimeError(f'Cannot decode {row["sample"]} frame{frame_number}')
                image=Image.fromarray(cv2.cvtColor(cv2.resize(frame,(width,height)),cv2.COLOR_BGR2RGB))
                x,y=index%columns*width,28+index//columns*(height+3)
                sheet.paste(image,(x,y))
                inside=row['clip_indices'][0]<=frame_number<=row['clip_indices'][-1]
                draw.text((x+3,y+3),f'{frame_number/row["source_fps"]:.2f}s'+(' CROP' if inside else ''),
                    fill='#ffff00' if inside else 'white',stroke_width=1,stroke_fill='black')
            sheet.save(output/kind/f'{number:02d}.jpg',quality=88)
        cap.release()
    print(json.dumps(dict(source_context_and_dense_crops=chosen,caches_modified=False)))


if __name__=='__main__':main()
