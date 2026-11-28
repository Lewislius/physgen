"""Run the unchanged local AutoEval, preserving each reference parser/protocol."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import gpu_guard

BASE=Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def aggregate(rows):
    n=len(rows)
    if not n:raise ValueError('Empty evaluation')
    return dict(count=n,sa_mean=sum(r['sa'] for r in rows)/n,pc_mean=sum(r['pc'] for r in rows)/n,
        sa_pass_rate=sum(r['sa']>=4 for r in rows)/n,pc_pass_rate=sum(r['pc']>=4 for r in rows)/n,
        joint_count=sum(r['sa']>=4 and r['pc']>=4 for r in rows),
        joint_pass_rate=sum(r['sa']>=4 and r['pc']>=4 for r in rows)/n)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--summarize-only',action='store_true')
    args=parser.parse_args()
    plan=json.loads((args.output/'manifest.json').read_text())
    if not args.summarize_only:
        gpu_guard()
        evaluator=load_module('it64_official_autoeval',BASE/'tools/evaluate_videophy2.py')
        if plan['suite']=='all600':
            official=load_module('it64_physvid_parser',BASE/'experiments/physical_content_r20i2_prophy600/common.py')
            evaluator.parse_score=official.physvid_score
        previous=sys.argv
        try:
            sys.argv=[str(BASE/'tools/evaluate_videophy2.py'),str(args.output)]
            evaluator.main()
        finally:sys.argv=previous
    result=json.loads((args.output/'scores.json').read_text())
    rows=result['cases'];by_id={c['id']:c for c in plan['cases']}
    if len(rows)!=len(by_id) or {r['id'] for r in rows}!=set(by_id):
        raise ValueError('Scores do not cover exactly the declared cases')
    result['summary']=dict(result['summary'],**aggregate(rows))
    if plan['suite']=='all600':
        if len(rows)!=600:raise ValueError('ALL600 score requires the complete600')
        hard=[r for r in rows if str(by_id[r['id']]['is_hard'])=='1']
        if len(hard)!=180:raise ValueError('HARD180 must contain exactly180')
        result['hard']=aggregate(hard)
    result.update(checkpoint=plan['checkpoint'],revision=plan['revision'],suite=plan['suite'],mode=plan['mode'])
    (args.output/'scores.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},ensure_ascii=False))


if __name__=='__main__':main()
