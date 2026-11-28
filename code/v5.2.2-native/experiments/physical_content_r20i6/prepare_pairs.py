"""Choose training-source mismatches using existing text encodings only.

These are mismatched source descriptions, not certified violations of physics.
Exact duplicate reasoning and near-duplicate captions are excluded. No new
Qwen calls or text generation are performed, and video/condition caches stay
read-only. Inference/control cases are never eligible training donors.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap  # noqa: F401
from physical_content.data import TrainingData,find_input


def normalized(text):
    return ' '.join(re.findall(r'\w+',str(text).lower()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    data=TrainingData(cfg)
    ids=[r['id'] for r in data.rows]
    vectors,signatures,captions=[],[],[]
    for row in data.rows:
        text=torch.load(data.root/f'base/text/{row["id"]}.pt',map_location='cpu',weights_only=True)
        vectors.append(text.float().reshape(-1,text.shape[-1]).mean(0))
        evidence=torch.load(find_input(cfg,row['id']+'_text'),map_location='cpu',weights_only=True,mmap=True)
        if evidence['scope'] != 'request_only':
            raise ValueError('Only existing T2V reasoning can be used')
        signatures.append(normalized(evidence.get('analysis') or evidence.get('relations')))
        captions.append(set(normalized(row['caption']).split()))
    torch.set_num_threads(4)
    vectors=F.normalize(torch.stack(vectors),dim=-1)
    similarity=vectors@vectors.T
    pairs={}
    for i,key in enumerate(ids):
        eligible=[]
        for j in similarity[i].argsort(descending=True).tolist():
            if i==j or signatures[i]==signatures[j]:
                continue
            union=captions[i]|captions[j]
            overlap=len(captions[i]&captions[j])/max(1,len(union))
            if overlap>.8:
                continue
            eligible.append(ids[j])
            if len(eligible)==4:
                break
        pairs[key]=eligible
    result=dict(ids=ids,pairs=pairs,selection='top4 existing caption-embedding neighbours; '
        'exclude exact reasoning duplicates and caption Jaccard > .8',
        interpretation='source mismatch, not certified physical contradiction',
        qwen_calls=0,new_video_encodings=0)
    output=Path(cfg['paths']['pair_manifest'])
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(dict(samples=len(ids),with_donors=sum(bool(p) for p in pairs.values()),
                         output=str(output),qwen_calls=0)))


if __name__=='__main__':
    main()
