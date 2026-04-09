# Decision Log

## 2026-04-09: Use RELATIVE action representation
**Decision:** Use `ActionRepresentation.RELATIVE` (delta from current state) for both arms.
**Why:** GR00T N1.6 defaults to state-relative actions in pretraining. Relative actions generalize better across different initial configurations, which is critical since LeHome randomizes garment initial poses.
**Alternative considered:** ABSOLUTE (target joint positions) - rejected because it's harder to generalize.

## 2026-04-09: Separate project repo
**Decision:** Create `lehome-groot-finetune/` as a standalone repo rather than modifying either upstream repo.
**Why:** Keeps upstream repos clean, allows independent versioning, easier to share/reproduce.

## 2026-04-09: Freeze backbone, fine-tune action head
**Decision:** Freeze vision encoder + LLM, fine-tune projector + diffusion model only.
**Why:** Dataset is relatively small (1000 episodes). Fine-tuning the full backbone risks catastrophic forgetting. The pretrained visual/language features should transfer well - we mainly need to teach the action head the new embodiment and task.

## 2026-04-09: Use all 3 cameras
**Decision:** Include top_rgb, left_rgb, right_rgb in the model input.
**Why:** Top camera provides bird's-eye garment view essential for folding. Wrist cameras provide close-up manipulation views. GR00T supports multi-camera input natively.

## 2026-04-09: 16-step action horizon
**Decision:** Use default 16-step action chunking.
**Why:** At 30Hz this gives ~0.53s lookahead. Garment folding involves smooth, continuous motions where moderate lookahead helps. This matches GR00T's default and avoids needing to regenerate architecture-level configs.

## 2026-04-09: Train on all garment types together
**Decision:** Train a single unified policy on all 1000 episodes across all 4 garment types.
**Why:** The challenge doesn't provide garment labels at eval time. A unified policy must handle all types. The language instruction "fold the garment" is the same for all. If performance is poor, we can revisit per-type training with a classifier.
