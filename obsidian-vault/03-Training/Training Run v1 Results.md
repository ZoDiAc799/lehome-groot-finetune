# Training Run v1 Results

## Run Details
- **Date:** 2026-04-09
- **W&B Run:** [groot_lehome_v1](https://wandb.ai/deepak-panchapakesan-/finetune-gr00t-n1d6/runs/8l86uhg0)
- **GPU:** NVIDIA RTX A6000 (49GB VRAM)
- **Total Runtime:** 4 hours 50 minutes (17,386 seconds)
- **Speed:** 0.575 steps/sec (~1.74s/step)

## Configuration
| Parameter | Value |
|-----------|-------|
| Base Model | nvidia/GR00T-N1.6-3B |
| Embodiment | NEW_EMBODIMENT (SO101 dual-arm) |
| Max Steps | 10,000 |
| Global Batch Size | 32 |
| Learning Rate | 1e-4 |
| Warmup Ratio | 0.05 |
| Weight Decay | 1e-5 |
| Action Horizon | 16 (from pretrained config, extended to 50 internally) |
| Frozen | Vision encoder + LLM backbone |
| Trainable | Projector + Diffusion model + VL LayerNorm |
| Color Jitter | brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08 |
| Dataset | 1000 episodes, all 4 garment types |

## Training Metrics
| Metric | Value |
|--------|-------|
| Average training loss | 0.062 |
| Final loss (last logged) | ~0.025 |
| Final gradient norm | ~0.14 |
| Final learning rate | ~0 (cosine decay completed) |

## Checkpoints Saved
| Checkpoint | Path |
|------------|------|
| Step 2000 | `outputs/groot_lehome_v1/checkpoint-2000/` |
| Step 4000 | `outputs/groot_lehome_v1/checkpoint-4000/` |
| Step 6000 | `outputs/groot_lehome_v1/checkpoint-6000/` |
| Step 8000 | `outputs/groot_lehome_v1/checkpoint-8000/` |
| Step 10000 | `outputs/groot_lehome_v1/checkpoint-10000/` |

## Observations
- Loss decreased steadily from ~0.1 to ~0.025 over 10K steps
- Gradient norms stayed stable around 0.11-0.15 throughout (no explosions)
- Learning rate followed cosine schedule with warmup, decaying to near-zero by end
- No OOM issues on A6000 with batch size 32
- Model used `AlternateVLDiT` with interleaved self-attention (every other block)

## Model Architecture Notes (from training logs)
- DiT parameters: 1,091,722,240 (~1.09B)
- Uses `AlternateVLDiT` variant (alternates cross-attention and self-attention blocks)
- `attend_text_every_n_blocks=2` — text tokens attend every 2nd block
- `interleave_self_attention=True` — odd blocks do self-attention instead of cross-attention
- Image transform: LetterBoxPad → SmallestMaxSize(256) → FractionalRandomCrop(0.95) → ColorJitter
