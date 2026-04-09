# GR00T N1.6 Architecture

## Overview
GR00T N1.6 is a 3B-parameter Vision-Language-Action (VLA) model by NVIDIA for generalized robot control.

## Pipeline
```
Input: (video, state, language)
   ↓
Eagle VLM Backbone (Cosmos-Reason-2B variant)
   ↓ visual + language embeddings
Multimodal Projector
   ↓
State Encoder (CategorySpecificMLP)
   ↓
Diffusion Transformer (32-layer DiT, Flow Matching)
   ↓
Action Decoder (CategorySpecificMLP)
   ↓
Output: action_predictions (B, T, D)
```

## Key Specs
| Component | Details |
|-----------|---------|
| Backbone | Eagle Block2A-2B-v2 (NVIDIA Cosmos) |
| Action Head | 32-layer DiT with Flow Matching |
| Parameters | ~3B total |
| Max State Dim | 29 |
| Max Action Dim | 29 |
| Default Action Horizon | 16 steps |
| Inference Timesteps | 4 (flow matching) |
| Inference Speed | ~26 Hz on H100 |

## Fine-tuning Strategy
By default, freeze the vision encoder and LLM backbone. Fine-tune:
- **Projector** (`tune_projector=True`): Maps VLM embeddings to action head
- **Diffusion Model** (`tune_diffusion_model=True`): The 32-layer DiT action decoder

Optional (for domain shift):
- `tune_llm=True`: Unfreeze top LLM layers
- `tune_visual=True`: Unfreeze vision encoder

## Action Representation
- **RELATIVE**: Delta from current state (preferred for N1.6)
- **ABSOLUTE**: Target joint positions
- **NON_EEF**: Joint-space control (vs EEF end-effector)

## Data Format
Expects LeRobot v2 extended with `meta/modality.json`:
- Videos as MP4 per episode per camera
- Parquet files with state/action per episode
- `modality.json` defines state/action field slicing
- `tasks.jsonl` for language annotations
- `episodes.jsonl` for episode metadata
