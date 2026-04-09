# Embodiment ID System

## Overview
GR00T supports multiple robot types (embodiments) through a single model. Each embodiment gets its own set of learned MLP projections for state encoding, action encoding, and action decoding.

## How `embodiment_id` Flows Through the System

The embodiment ID is **not stored in the dataset**. It's a training configuration parameter injected at runtime.

### Step 1: Specified at launch
```bash
--embodiment-tag NEW_EMBODIMENT
```

### Step 2: Dataset class stores it
```python
# sharded_single_step_dataset.py
self.embodiment_tag = embodiment_tag  # EmbodimentTag.NEW_EMBODIMENT
```

### Step 3: Stamped onto every training sample
```python
# extract_step_data()
vla_step_data = VLAStepData(
    images=video_data,
    states=state_data,
    actions=action_data,
    text=text,
    embodiment=embodiment_tag,  # ← injected here, NOT from parquet
)
```

### Step 4: Mapped to integer by processor
Hardcoded lookup in `processing_gr00t_n1d6.py`:
```python
EMBODIMENT_TAG_TO_PROJECTOR_INDEX = {
    "robocasa_panda_omron": 13,
    "gr1": 20,
    "unitree_g1": 8,
    "libero_panda": 2,
    "new_embodiment": 10,   # ← our SO101 dual-arm
    ...
}
```

`NEW_EMBODIMENT` → integer **10**

### Step 5: Used in three embodiment-specific MLPs
```python
embodiment_id = action_input.embodiment_id  # tensor([10, 10, ...])

# Selects embodiment-specific MLP weights for each:
state_features = self.state_encoder(state, embodiment_id)           # 12D → 1536D
action_features = self.action_encoder(noisy_traj, t, embodiment_id) # 12D → 1536D
pred = self.action_decoder(model_output, embodiment_id)             # 1536D → 12D
```

## Why This Design?
The `CategorySpecificMLP` maintains **separate learned projections per embodiment**. This handles robots with different joint structures (6-DOF arm vs 29-DOF humanoid) through the same DiT model. The DiT's internal representation is fixed at 1536D; the MLPs translate between each robot's specific state/action dimensionality and that shared space.

## For Our Setup
- Every frame gets `embodiment_id = 10` (all same robot)
- The state encoder learns to map 12D SO101 joints → 1536D
- The action decoder learns to map 1536D → 12D SO101 actions
- These MLPs are part of the "projector" that we fine-tune (`tune_projector=True`)

## Source Files
- Embodiment tags enum: `/home/ubuntu/Isaac-GR00T/gr00t/data/embodiment_tags.py`
- Projector index mapping: `/home/ubuntu/Isaac-GR00T/gr00t/model/gr00t_n1d6/processing_gr00t_n1d6.py`
- CategorySpecificMLP: `/home/ubuntu/Isaac-GR00T/gr00t/model/modules/embodiment_conditioned_mlp.py`
