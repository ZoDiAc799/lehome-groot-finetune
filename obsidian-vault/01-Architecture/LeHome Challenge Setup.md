# LeHome Challenge Setup

## Robot: Dual-Arm SO101
- **Type:** Bimanual SO101 arms (6 DOF each = 12 DOF total)
- **Joints per arm:** shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
- **Control:** Joint-space only (EE-pose NOT recommended due to IK instability)
- **Action Space:** 12D float32 (6 left + 6 right)
- **State Space:** 12D float32 joint angles

## Cameras
| Camera | Resolution | Type | Mount |
|--------|-----------|------|-------|
| Top | 480x640x3 | RGB + Depth | Above table |
| Left Wrist | 480x640x3 | RGB | Left gripper |
| Right Wrist | 480x640x3 | RGB | Right gripper |

## Garment Types
| Category | Training Garments | Test Garments | Episodes/Garment |
|----------|-------------------|---------------|------------------|
| Top_Long | 10 (Seen) | 2 (Unseen) | 25 |
| Top_Short | 10 (Seen) | 2 (Unseen) | 25 |
| Pant_Long | 10 (Seen) | 2 (Unseen) | 25 |
| Pant_Short | 10 (Seen) | 2 (Unseen) | 25 |

**Important:** Garment type labels are NOT provided during evaluation. Policy must work without knowing the category.

## Success Criteria
Particle-based keypoint distance measurements on garment mesh:
- **Tops:** Sleeve alignment (p0-p4, p1-p5 ≤ 10cm), front alignment (p2-p3 ≤ 16cm)
- **Pants:** Leg alignment (p0-p4, p1-p5 ≤ threshold), leg separation checks

## Evaluation
- Max 600 steps per episode (20 sec @ 30Hz)
- Success checked every 50 steps
- Runs on CPU (GPU causes physics issues)
- Garment initial poses are randomized

## Submission
Docker image with HTTP policy server:
- `POST /reset` - Episode start
- `POST /infer` - Action inference
- Upload via Google Forms
