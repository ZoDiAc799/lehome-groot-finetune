"""
GR00T-to-LeHome Policy Adapter

Wraps GR00T N1.6's Gr00tPolicy to conform to LeHome's BasePolicy interface,
enabling closed-loop evaluation in the LeHome simulation environment.

Usage:
    Copy this file to lehome-challenge/scripts/eval_policy/groot_policy.py
    Then run:
        python -m scripts.eval \
            --policy_type custom \
            --policy_path /path/to/groot/checkpoint \
            --garment_type top_long \
            --num_episodes 5 \
            --enable_cameras \
            --device cpu
"""

import sys
from pathlib import Path
from typing import Dict

import numpy as np

# Add GR00T to path
GROOT_DIR = Path("/home/ubuntu/Isaac-GR00T")
sys.path.insert(0, str(GROOT_DIR))

from scripts.eval_policy.base_policy import BasePolicy
from scripts.eval_policy.registry import PolicyRegistry


@PolicyRegistry.register("groot")
class Gr00tLeHomePolicy(BasePolicy):
    """Adapter that wraps GR00T N1.6 policy for LeHome evaluation."""

    def __init__(self, model_path=None, device="cuda:0", **kwargs):
        super().__init__(**kwargs)

        if model_path is None:
            raise ValueError("model_path is required for GR00T policy")

        # Import GR00T components
        from gr00t.policy import Gr00tPolicy
        from gr00t.data.embodiment_tags import EmbodimentTag

        # Load the modality config (must be registered before creating policy)
        config_path = Path(__file__).parent.parent.parent / "lehome-groot-finetune" / "configs" / "so101_bimanual_config.py"
        if config_path.exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("so101_config", config_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

        # Initialize GR00T policy
        self.policy = Gr00tPolicy(
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            model_path=model_path,
            device=device,
            strict=True,
        )

        self.action_buffer = []
        self.action_horizon = 16  # GR00T default

        # Get modality config for reference
        self.modality_config = self.policy.modality_configs

    def reset(self):
        """Reset action buffer at start of each episode."""
        self.action_buffer = []

    def select_action(self, observation: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Convert LeHome observations to GR00T format and get action.

        LeHome provides:
            observation["observation.state"]: (12,) float32
            observation["observation.images.top_rgb"]: (H, W, 3) uint8
            observation["observation.images.left_rgb"]: (H, W, 3) uint8
            observation["observation.images.right_rgb"]: (H, W, 3) uint8

        GR00T expects:
            observation["video"]: dict of {name: (B, T, H, W, C) uint8}
            observation["state"]: dict of {name: (B, T, D) float32}
            observation["language"]: dict of {name: [[str]]}
        """
        # If we have buffered actions from a previous chunk, use them
        if self.action_buffer:
            return self.action_buffer.pop(0)

        # Convert LeHome observation format to GR00T format
        state = observation["observation.state"]  # (12,)

        # Reshape images: (H, W, C) -> (1, 1, H, W, C) for (B, T, H, W, C)
        top_rgb = observation["observation.images.top_rgb"][np.newaxis, np.newaxis]
        left_rgb = observation["observation.images.left_rgb"][np.newaxis, np.newaxis]
        right_rgb = observation["observation.images.right_rgb"][np.newaxis, np.newaxis]

        # Split state into left_arm and right_arm
        left_arm_state = state[:6].astype(np.float32)
        right_arm_state = state[6:12].astype(np.float32)

        groot_obs = {
            "video": {
                "top": top_rgb.astype(np.uint8),
                "left_wrist": left_rgb.astype(np.uint8),
                "right_wrist": right_rgb.astype(np.uint8),
            },
            "state": {
                "left_arm": left_arm_state[np.newaxis, np.newaxis],   # (1, 1, 6)
                "right_arm": right_arm_state[np.newaxis, np.newaxis], # (1, 1, 6)
            },
            "language": {
                "annotation.human.task_description": [["fold the garment on the table"]],
            },
        }

        # Get action from GR00T (returns action chunk of horizon steps)
        action_dict, info = self.policy.get_action(groot_obs)

        # Concatenate left_arm and right_arm actions
        # action_dict contains {name: (B, T, D)} arrays
        left_actions = action_dict.get("left_arm", np.zeros((1, self.action_horizon, 6)))
        right_actions = action_dict.get("right_arm", np.zeros((1, self.action_horizon, 6)))

        # Remove batch dimension
        left_actions = left_actions[0]   # (T, 6)
        right_actions = right_actions[0]  # (T, 6)

        # Concatenate to get 12-DOF actions
        full_actions = np.concatenate([left_actions, right_actions], axis=-1)  # (T, 12)

        # Use first action immediately, buffer the rest
        action = full_actions[0].astype(np.float32)  # (12,)

        # Buffer remaining actions (use a subset to avoid stale actions)
        execution_horizon = min(8, len(full_actions) - 1)
        for i in range(1, execution_horizon + 1):
            self.action_buffer.append(full_actions[i].astype(np.float32))

        return action
