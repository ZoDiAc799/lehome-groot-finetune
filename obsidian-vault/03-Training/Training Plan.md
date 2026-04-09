# Training Plan

## Strategy
Fine-tune GR00T N1.6 (3B params) on LeHome dataset using default recommended settings.

## What We're Training
- **Frozen:** Eagle VLM backbone (vision encoder + LLM)
- **Training:** Multimodal projector + 32-layer Diffusion Transformer action head

## Hyperparameters (Initial Run)
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Max Steps | 10,000 | Starting point; iterate based on loss curve |
| Batch Size | 32 | Balance between speed and stability |
| Learning Rate | 1e-4 | GR00T default |
| Warmup Ratio | 0.05 | Default |
| Weight Decay | 1e-5 | Default |
| Action Horizon | 16 | GR00T default (~0.53s at 30Hz) |
| Save Steps | 2,000 | 5 checkpoints across training |

## Data Augmentation
- Color jitter: brightness=0.3, contrast=0.4, saturation=0.5, hue=0.08
- Consider adding random rotation later if performance is poor

## Monitoring
- W&B logging enabled
- Track: loss, learning rate, gradient norms
- Open-loop eval at each checkpoint

## Expected Training Time
- ~3-5 hours on 1x H100 for 10K steps
- Longer on consumer GPUs (A6000, RTX 4090)

## Iteration Plan
1. **v1:** All 1000 episodes, default hyperparams -> baseline
2. **v2:** Adjust based on v1 results (LR, steps, augmentation)
3. **v3:** Consider per-garment-type training if unified policy struggles
4. **v4:** Try unfreezing top LLM layers if domain gap is too large
