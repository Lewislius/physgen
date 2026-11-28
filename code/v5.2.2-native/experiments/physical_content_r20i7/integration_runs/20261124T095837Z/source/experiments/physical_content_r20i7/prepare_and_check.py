"""Queued71948 continuation entry; changed while confirmed paused, before execution.

Model, training and evaluation code are unchanged. Retain the same allocation
through an agent-reviewed full-size check and fresh formal training.
"""
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[2]),'/home/liuzhirui/Project/physGen/code/v5.2.2-native']
from experiments.physical_content_r20i7.run_checked_candidate import main
if __name__=='__main__':
    main()
