#!/usr/bin/env python3
"""Run GR00T open-loop evaluation on the LeHome dataset.

Registers the SO101 bimanual config before running the eval.

Usage:
    cd /home/ubuntu/Isaac-GR00T
    .venv/bin/python /home/ubuntu/projects/lehome-groot-finetune/scripts/run_open_loop_eval.py \
        --model-path /path/to/checkpoint \
        --traj-ids 0 250 500 750
"""

import sys
from pathlib import Path

# Register our config before anything else
PROJECT_DIR = Path("/home/ubuntu/projects/lehome-groot-finetune")
sys.path.insert(0, str(PROJECT_DIR / "configs"))
import so101_bimanual_config  # noqa: F401

from gr00t.eval.open_loop_eval import ArgsConfig, main
import tyro

if __name__ == "__main__":
    args = tyro.cli(ArgsConfig)
    # Set defaults for our project if not provided
    if args.dataset_path == "demo_data/cube_to_bowl_5/":
        args.dataset_path = str(PROJECT_DIR / "data" / "converted" / "four_types_v21")
    if args.save_plot_path is None:
        args.save_plot_path = str(PROJECT_DIR / "outputs" / "open_loop_eval")
    main(args)
