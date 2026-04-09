# LeHome GR00T Fine-tuning Project

## Goal
Fine-tune NVIDIA's GR00T-N1.6-3B vision-language-action model on the LeHome simulation challenge dataset to learn garment folding with dual-arm SO101 robots.

## Challenge Summary
- **Competition:** LeHome Challenge 2026 (ICRA 2026)
- **Task:** Fold garments using dual-arm SO101 robots in Isaac Sim
- **Garment Types:** Long-sleeve tops, short-sleeve tops, long pants, shorts
- **Training Data:** 1000 episodes (250 per garment type, 10 garments x 25 episodes)
- **Evaluation:** Success rate on seen + unseen garments with randomized initial poses
- **Submission:** Docker image with policy server
- **Prize:** Top 8 advance to real-world challenge in Vienna

## Model Choice: GR00T N1.6
- 3B parameter VLA (Vision-Language-Action) model
- Pre-trained on 10,000+ hours of robot demonstrations
- Supports cross-embodiment fine-tuning via custom modality configs
- Action prediction via diffusion transformer (32-layer DiT)
- SO100 single-arm example available as starting point

## Key Repos
| Repo | Path | Purpose |
|------|------|---------|
| lehome-challenge | `/home/ubuntu/projects/lehome-challenge` | Challenge environment, eval scripts, dataset tools |
| Isaac-GR00T | `/home/ubuntu/Isaac-GR00T` | GR00T N1.6 model, fine-tuning, inference |
| lehome-groot-finetune | `/home/ubuntu/projects/lehome-groot-finetune` | Our fine-tuning pipeline (this project) |

## Timeline & Status
- [ ] Phase 1: Project setup & Obsidian vault
- [ ] Phase 2: Download & inspect dataset
- [ ] Phase 3: Data conversion pipeline
- [ ] Phase 4: Embodiment configuration
- [ ] Phase 5: Generate statistics & validate
- [ ] Phase 6: Fine-tuning
- [ ] Phase 7: Evaluation (open-loop + closed-loop)
- [ ] Phase 8: Docker submission
