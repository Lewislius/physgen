"""Prepare the three authorized repairs, then check the final full-size code.

Runs in one allocated job. No trained weights are saved, and no formal training
or scored generation follows this entry.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
PROJECT=Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0]=[str(ROOT.parents[1]),str(PROJECT)]
from experiments.physical_content_r20i7.runtime import gpu_guard


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    gpu_guard()
    cfg=json.loads(args.config.read_text())
    reviewed=cfg['paths']['reviewed_reasoning_cache']
    command=[sys.executable,'-B','-u']
    subprocess.run(command+[str(ROOT/'prepare_reviewed_reasoning.py'),
        '--config',str(args.config.resolve()),'--repairs',str(ROOT/'reasoning_repairs.json'),
        '--output',reviewed,
        '--encode'],cwd=PROJECT,check=True)
    subprocess.run(command+[str(ROOT/'check_full_model.py'),'--config',str(args.config.resolve()),
        '--output',str(args.output.resolve())],cwd=PROJECT,check=True)


if __name__=='__main__':
    main()
