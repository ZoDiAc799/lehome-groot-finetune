#!/usr/bin/env python3
"""Generate GR00T dataset statistics for the converted LeHome dataset.

This script registers the SO101 bimanual config before running GR00T's stats generation,
ensuring the modality config is available for the NEW_EMBODIMENT tag.

Usage:
    cd /home/ubuntu/Isaac-GR00T
    .venv/bin/python /home/ubuntu/projects/lehome-groot-finetune/scripts/generate_stats.py
"""

import sys
from pathlib import Path

# Add project configs to path
PROJECT_DIR = Path("/home/ubuntu/projects/lehome-groot-finetune")
sys.path.insert(0, str(PROJECT_DIR / "configs"))

# Register our SO101 bimanual config BEFORE importing stats
import so101_bimanual_config  # noqa: F401 - registers the config

from gr00t.data.stats import main
from gr00t.data.types import EmbodimentTag

DATASET_PATH = PROJECT_DIR / "data" / "converted" / "four_types_v21"

if __name__ == "__main__":
    print(f"Generating stats for: {DATASET_PATH}")
    print(f"Embodiment tag: NEW_EMBODIMENT")
    main(dataset_path=str(DATASET_PATH), embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
    print("Stats generation complete!")
