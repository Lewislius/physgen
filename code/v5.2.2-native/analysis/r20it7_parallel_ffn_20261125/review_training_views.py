"""Read three existing selected training intervals for manual process review.

CPU images only. No cache rewrite, model inference, new annotation, generation,
automatic quality label or data-selection change. RGB views follow the stored
indices and spatial geometry; they are not VAE-decoded latent reconstructions.
"""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image,ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.physical_content_r20i7.physical_content.data import TrainingData,CachedReasoning


def main():
    registry = json.loads((HERE/'submissions/latest_formal.json').read_text())
    cfg = json.loads(Path(registry['config']).read_text())
    data,evidence = TrainingData(cfg),CachedReasoning(cfg,device='cpu')
    wanted = ('source0000233','source0001532','wisa0026076')
    records = {row['id']:row for row in data.rows}
    output = HERE/'visual_review/training_intervals'
    output.mkdir(parents=True,exist_ok=True)
    for name in wanted:
        row = records[name]
        path = output/f'{name}.png'
        if path.exists():
            raise FileExistsError('Preserve the earlier manual-review view')
        indices,geometry = row['indices'],row['geometry']
        if len(indices) != 81 or indices != list(range(indices[0],indices[0]+81)):
            raise ValueError('Inspect exactly the existing contiguous81-frame interval')
        cap = cv2.VideoCapture(row['video'])
        if not cap.isOpened():
            raise FileNotFoundError(row['video'])
        cap.set(cv2.CAP_PROP_POS_FRAMES,indices[0])
        sheet = Image.new('RGB',(9*208,56+9*137),'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((4,4),f'{name}: actual selected81 frames; raw indices {indices[0]}..{indices[-1]}',fill='black')
        draw.text((4,20),f'source fps={row["source_fps"]}, duration={row["duration"]:.3f}s; stored geometry; no VAE decode',fill='black')
        for j in range(81):
            okay,bgr = cap.read()
            if not okay:
                raise ValueError('The selected raw training interval cannot be decoded')
            rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (geometry['source_h'],geometry['source_w']):
                raise ValueError('Raw frame dimensions differ from the cached source geometry')
            rh,rw = geometry.get('resize_h',geometry['rh']),geometry.get('resize_w',geometry['rw'])
            image = cv2.resize(rgb,(rw,rh),interpolation=cv2.INTER_AREA)
            cy,cx = geometry.get('crop_top',0),geometry.get('crop_left',0)
            image = image[cy:cy+geometry['rh'],cx:cx+geometry['rw']]
            canvas = np.zeros((geometry['h'],geometry['w'],3),dtype=np.uint8)
            y,x = geometry['top'],geometry['left']
            canvas[y:y+geometry['rh'],x:x+geometry['rw']] = image
            thumb = Image.fromarray(canvas).resize((208,120),Image.Resampling.LANCZOS)
            x,y = (j%9)*208,56+(j//9)*137
            sheet.paste(thumb,(x,y+17))
            draw.text((x+2,y),f'{j} / src{indices[j]} / {row["pts"][j]-row["pts"][0]:.2f}s',fill='black')
        cap.release()
        sheet.save(path)
        source = evidence.input(dict(id=name,caption=row['caption']))
        record = dict(id=name,caption=row['caption'],reasoning=source['relations'],
            video=row['video'],indices=indices,pts=row['pts'],geometry=geometry,
            source_fps=row['source_fps'],selected_duration=row['duration'],
            reviewed_reasoning_revision=source.get('reasoning_revision'),
            copied_caption_scope=row['caption_scope'],new_cache_or_model_inference=False,
            geometry_view_resampling='cv2 INTER_AREA plus LANCZOS thumbnail; not pixel-equality to original preparation',
            visual_notes_added=False)
        path.with_suffix('.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        print(str(path),flush=True)


if __name__ == '__main__':
    main()
