# Psi0 Posttrain Pipeline — Implementation Summary

## Core Architecture

### Data Flow
```
Raw Dataset → RepackTransform → ActionStateTransform → Psi0ModelTransform → Batch
```

### Pattern
- **RepackTransform**: Extract raw tensors from dataset format → intermediate `{states, actions, observations, instruction, actions_mask}`
- **ActionStateTransform**: Normalize actions using `bounds_q99` stats
- **Psi0ModelTransform**: Image preprocessing + VLM processor → final batch with `input_ids, pixel_values, image_grid_thw, actions, states, actions_mask`

### Config Hierarchy
```
LaunchConfig(model_cfg + data_cfg)
  → DataConfig(root_dir, transform)
    → DataTransform(repack + field + model)
```

---

## G1 v21 + EgoDex A2D Mix Pipeline

### Alignment Strategy
Both datasets produce identical tensor shapes:

| | G1 v21 | A2D Retargeted |
|---|---|---|
| **State** | 27→20 (drop x,y,z,qx,qy,qz,qw at indices 20-26) | 20 (keep as-is) |
| **Action** | 22 (keep all incl. v,w velocity) | 20→22 (append [0,0] for missing velocity) |
| **Image** | head camera (480×640) | egocentric (1920×1080) |

### Final Shapes
- `states`: `(1, 20)` — body(2) + left_arm(7) + right_arm(7) + left_gripper(1) + right_gripper(1) + head(2)
- `actions`: `(16, 22)` — 20 joint dims + vel(v, w)

### Alignment Verification (`test_g1_a2d_alignment.py`)
All tests passed ✓ — both datasets produce matching `(1,20)` states and `(16,22)` actions.

### Design Principles
1. No modifying working code — only add new classes
2. Inheritance — subclass existing transforms for specialization
3. Extensibility — easy to add new robot types
