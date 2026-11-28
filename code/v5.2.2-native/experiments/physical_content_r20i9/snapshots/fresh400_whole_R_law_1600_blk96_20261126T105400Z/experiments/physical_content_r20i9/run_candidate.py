"""R20IT9 training and evaluation sequence inside this experiment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def execution_plan(config, cfg, resume=None):
    preparation=[sys.executable,'-B','-u',str(HERE/'prepare_inference_knowledge.py'),'--config',str(config)]
    training = [sys.executable,'-B','-u',str(HERE/'train.py'),'--config',str(config)]
    if resume is not None:
        training += ['--resume',str(resume)]
    evaluation = [sys.executable,'-B','-u',str(HERE/'evaluate_run.py'),
        '--checkpoint',str(Path(cfg['paths']['run_dir'])/'step0400.pt'),
        '--output',str(Path(cfg['paths']['run_dir'])/'evaluation')]
    return preparation,training,evaluation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--describe',action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    preparation,training,evaluation = execution_plan(args.config.resolve(),cfg,args.resume)
    if args.describe:
        print(json.dumps(dict(submission_hold=cfg.get('submission_hold',True),
            preparation=preparation,training=training,evaluation=evaluation,formal_training_started=False)))
        return
    subprocess.run(preparation,cwd=ROOT,check=True)
    subprocess.run(training,cwd=ROOT,check=True)
    subprocess.run(evaluation,cwd=ROOT,check=True)


if __name__ == '__main__':
    main()
