# Evaluation Plan

## Phase 1: Open-Loop Evaluation
Quick sanity check comparing predicted vs ground truth actions on held-out trajectories.

```bash
python /home/ubuntu/Isaac-GR00T/gr00t/eval/open_loop_eval.py \
    --dataset-path data/converted/four_types_v21 \
    --embodiment-tag NEW_EMBODIMENT \
    --model-path outputs/groot_lehome_v1/checkpoint-XXXXX \
    --traj-ids 0 1 2 \
    --action-horizon 16 \
    --steps 400
```

**What to look for:**
- Predicted actions should track ground truth actions smoothly
- No sudden jumps or divergence
- Gripper open/close timing should roughly match

## Phase 2: Closed-Loop Simulation
Run in LeHome Isaac Sim environment using the eval adapter.

```bash
cd /home/ubuntu/projects/lehome-challenge
python -m scripts.eval \
    --policy_type custom \
    --policy_path /path/to/checkpoint \
    --garment_type top_long \
    --num_episodes 5 \
    --enable_cameras \
    --device cpu
```

**Metrics:**
- Success rate per garment type
- Success rate on seen vs unseen garments
- Average episode length (shorter = more efficient)

## Success Criteria (LeHome)
- **Tops:** Sleeve alignment ≤ 10cm, front alignment ≤ 16cm
- **Pants:** Leg alignment ≤ threshold, leg separation checks
- Evaluated every 50 simulation steps

## Garment Types to Test
1. top_long (250 training episodes)
2. top_short (250 training episodes)
3. pant_long (250 training episodes)
4. pant_short (250 training episodes)
5. custom (mixed unseen garments)
