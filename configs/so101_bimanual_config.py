"""
SO101 Bimanual (Dual-Arm) Modality Configuration for GR00T N1.6 Fine-tuning.

This config maps the LeHome dual-arm SO101 robot's data structure to GR00T's
expected modality format. The SO101 has 2 arms x 6 DOF = 12 DOF total,
with 3 cameras (top, left_wrist, right_wrist).
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)

so101_bimanual_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["top", "left_wrist", "right_wrist"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "left_arm",
            "right_arm",
        ],
    ),
    "action": ModalityConfig(
        delta_indices=list(range(0, 16)),  # 16-step action horizon
        modality_keys=[
            "left_arm",
            "right_arm",
        ],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["annotation.human.task_description"],
    ),
}

register_modality_config(so101_bimanual_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
