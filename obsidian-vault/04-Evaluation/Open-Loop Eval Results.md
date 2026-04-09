# Open-Loop Evaluation Results

## Run Details
- **Date:** 2026-04-09
- **Checkpoint:** `checkpoint-10000` (final)
- **Action Horizon:** 16 steps
- **Max Steps per Trajectory:** 300
- **Trajectories Evaluated:** 4 (one per garment type)

## What Open-Loop Eval Does
Replays ground truth observations from the dataset and asks the model to predict actions at each step. Compares predicted actions to ground truth actions using MSE and MAE. **No simulation involved** — this is a purely numerical sanity check.

Does NOT generate robot videos or test physical garment interaction.

## Results

| Trajectory | Garment Type | Episodes Range | MSE | MAE |
|------------|-------------|----------------|-----|-----|
| 0 | Top Long | 0-249 | 0.0156 | 0.0744 |
| 250 | Top Short | 250-499 | 0.0175 | 0.0754 |
| 500 | Pant Long | 500-749 | 0.0125 | 0.0749 |
| 750 | Pant Short | 750-999 | 0.0145 | 0.0741 |
| **Average** | **All types** | — | **0.0150** | **0.0747** |

## Interpretation
- **Low MSE (0.015):** Predicted actions closely match ground truth across all joints
- **Consistent across garment types:** No single category is significantly worse — the unified policy generalized well
- **Pant Long had lowest MSE (0.0125):** Possibly simpler/more consistent folding motions
- **Top Short had highest MSE (0.0175):** Slightly harder, but still close

## Output Artifacts
- **Comparison plot:** `/home/ubuntu/projects/lehome-groot-finetune/outputs/open_loop_eval.png`
  - Shows predicted (red) vs ground truth (blue) joint actions over time
  - 12 subplots, one per DOF (6 left arm + 6 right arm)

## How to Reproduce
```bash
cd /home/ubuntu/Isaac-GR00T
.venv/bin/python /home/ubuntu/projects/lehome-groot-finetune/scripts/run_open_loop_eval.py \
    --model-path /home/ubuntu/projects/lehome-groot-finetune/outputs/groot_lehome_v1/checkpoint-10000 \
    --traj-ids 0 250 500 750 \
    --action-horizon 16 \
    --steps 300
```

## Caveats
- Open-loop eval can be misleading: the model sees **ground truth observations** at every step, not its own previous actions. In closed-loop (simulation), errors compound.
- Low MSE does not guarantee successful garment folding — the model needs to be tested in the LeHome Isaac Sim environment for that.

## Next Steps
- Run closed-loop evaluation in LeHome Isaac Sim (requires Isaac Sim 5.1.0)
- Compare checkpoints (2K, 4K, 6K, 8K, 10K) to find the best one
- If closed-loop performance is poor despite good open-loop numbers, consider:
  - Increasing training steps
  - Training with state dropout (`--state-dropout-prob 0.1`) for robustness
  - Reducing action chunk execution horizon (use fewer of the 16 predicted actions)
