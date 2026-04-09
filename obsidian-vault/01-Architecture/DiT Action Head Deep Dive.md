# DiT Action Head Deep Dive

## How the DiT Consumes VLM Output

The DiT uses **cross-attention** (not self-attention) to consume the VLM's output. There are two separate input streams.

### Stream 1: `hidden_states` (the DiT's own sequence)
Built from robot state + noised actions:

1. Current robot state (12D joints) → `state_encoder` MLP → shape `(B, 1, 1536)`
2. Noised action trajectory (16 future actions) → `action_encoder` → shape `(B, 16, 1536)`
3. Concatenated: `sa_embs = concat(state, actions)` → shape `(B, 17, 1536)`

### Stream 2: `encoder_hidden_states` (VLM output)
The Eagle VLM processes 3 camera images + text instruction:
- Output: `vl_embeds` → shape `(B, S, 2048)` where S = variable-length image patches + text tokens
- Passed through a LayerNorm (`vlln`) before entering DiT

### Inside Each DiT Layer (×32)

```
1. AdaLayerNorm(hidden_states, timestep_embedding)
       ↑ diffusion timestep injected via scale/shift modulation
2. CROSS-ATTENTION(Q=hidden_states, K=vl_embeds, V=vl_embeds)
       ↑ action tokens attend to visual+language tokens
3. Residual connection
4. LayerNorm → FeedForward → Residual connection
```

Key code (`dit.py:183-185`):
```python
attn_output = self.attn1(
    norm_hidden_states,
    encoder_hidden_states=encoder_hidden_states,  # VLM output
)
```

When `encoder_hidden_states` is provided, the Attention module does **cross-attention**: queries from action/state, keys and values from VLM embeddings.

### Diffusion Timestep Conditioning
The timestep `t` (noise level) is injected via **Adaptive Layer Norm (AdaLN)** — it modulates scale and shift of the layer norm, not through attention.

### Training vs Inference

**Training (flow matching):**
- Ground truth actions noised: `noisy_traj = (1-t)*noise + t*actions`
- DiT predicts velocity field: `v = actions - noise`
- Loss = MSE(predicted_velocity, true_velocity) masked by action_mask

**Inference:**
- Start from pure noise
- Run 4 denoising steps via flow matching ODE
- Each step calls DiT with progressively less noisy actions

### Full Visual Pipeline

```
Camera images + "fold the garment"
        ↓
   Eagle VLM (frozen, ~2B params)
        ↓
   vl_embeds (B, S, 2048)
        ↓                          ↓ timestep t
   [Cross-Attention K,V]     [AdaLN conditioning]
        ↓                          ↓
┌─────────────────────────────────────────┐
│  DiT Block ×32 (trainable, ~1B params): │
│    AdaLN(state+action_tokens, t)        │
│    CrossAttn(Q=sa_tokens, KV=vl_embeds) │
│    FFN                                  │
└─────────────────────────────────────────┘
        ↓
   action_decoder MLP (embodiment-specific)
        ↓
   predicted velocity → denoise → 16 future actions
```

## Source Files
- DiT architecture: `/home/ubuntu/Isaac-GR00T/gr00t/model/modules/dit.py`
- Action head: `/home/ubuntu/Isaac-GR00T/gr00t/model/gr00t_n1d6/gr00t_n1d6.py`
- Model config: `/home/ubuntu/Isaac-GR00T/gr00t/configs/model/gr00t_n1d6.py`
