"""Paired summaries from already scored videos; no new model/evaluator calls."""
import argparse
import json
from pathlib import Path
from evaluate import aggregate


def summarize(output):
    main=json.loads((output/'videophy40/scores.json').read_text())
    normal={r['id']:r for r in main['cases']}
    records={};shared_ids=None
    for folder in sorted((output/'controls').iterdir()):
        if not (folder/'scores.json').exists():continue
        scores=json.loads((folder/'scores.json').read_text())
        if (scores['checkpoint'],scores['revision'])!=(main['checkpoint'],main['revision']):
            raise ValueError('A control uses different weights/revision')
        ids=[r['id'] for r in scores['cases']]
        if len(ids)!=16 or len(set(ids))!=16 or not set(ids).issubset(normal):
            raise ValueError('Control cases do not match the main generation')
        if shared_ids is not None and set(ids)!=shared_ids:
            raise ValueError('Controls use different paired subsets')
        shared_ids=set(ids)
        rows=[]
        for r in scores['cases']:
            n=normal[r['id']]
            rows.append(dict(id=r['id'],sa_change=r['sa']-n['sa'],pc_change=r['pc']-n['pc'],
                joint_change=int(r['sa']>=4 and r['pc']>=4)-int(n['sa']>=4 and n['pc']>=4)))
        records[folder.name]=dict(**aggregate(scores['cases']),changes_from_normal=rows)
    if not records:raise ValueError('No completed paired controls')
    records['normal_reused_from_main40']=aggregate([normal[i] for i in sorted(shared_ids)])
    result=dict(checkpoint=main['checkpoint'],revision=main['revision'],case_ids=sorted(shared_ids),
        controls=records,scope='inference interventions on the same trained model, not separately retrained ablations',
        visual_review_required=True,goal_achieved=False)
    (output/'paired_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args()
    r=summarize(a.output)
    print(json.dumps({k:{n:v for n,v in x.items() if n!='changes_from_normal'} for k,x in r['controls'].items()}))
