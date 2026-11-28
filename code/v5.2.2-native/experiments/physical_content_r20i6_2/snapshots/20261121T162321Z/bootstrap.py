"""Use the existing project/Wan environment; no package changes."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE = Path('/home/liuzhirui/Project/physGen/code/v5.2.2-native')
sys.path[:0] = [str(ROOT), str(BASE/'experiments/physical_scaling_q256/snapshots/20261029T140406Z'),
               str(BASE/'experiments/physical_variants/snapshots/20261029T064043Z'), str(BASE)]
