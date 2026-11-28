"""Use the existing official VideoPhy2 evaluator and unchanged score parser."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.physical_content_r20i11.evaluate import main


if __name__ == '__main__':
    main()
