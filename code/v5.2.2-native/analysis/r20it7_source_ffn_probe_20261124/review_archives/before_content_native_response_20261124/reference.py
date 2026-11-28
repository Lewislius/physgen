"""Compatibility imports: probes exercise the isolated IT7 implementation."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.physical_content_r20i7.physical_content.source_response import (
    SourceKV, SourceFFNResponse, process_noise_levels, token_noise_levels,
)
