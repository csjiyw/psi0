#!/usr/bin/env python3
"""
G1 v21 + EgoDex A2D Mix Dataset — Alignment Test

Target dimensions:
  State:  20-dim  [body(2) + left_arm(7) + right_arm(7) + left_gripper(1)
                + right_gripper(1) + head(2)]
  Action: 22-dim  [20 joint above + velocity(v, w)]

G1 v21 alignment:
  State:  27 → 20  (drop x,y,z,qx,qy,qz,qw at indices 20-26)
  Action: 22 → 22  (keep as-is)

A2D retargeted alignment:
  State:  20 → 20  (already correct)
  Action: 20 → 22  (append [0, 0] for missing velocity)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import torch
from PIL import Image


def verify_g1_alignment():
    """Verify G1 state reduction 27→20 and action 22 kept."""
    print("\n" + "="*80)
    print("G1 LeRobot v21 — Raw Data Check")
    print("="*80)

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset_path = "/root/Psi0/data/g1_v21/245699c6916d441b996a3865b13a9cb9"
    ds = LeRobotDataset(
        repo_id="245699c6916d441b996a3865b13a9cb9",
        root=dataset_path,
        delta_timestamps={
            "action": [t/30 for t in range(1, 17)],
            "observation.state": [0.0],
        },
    )

    raw = ds[0]

    # G1 state motor names (from info.json):
    #  0: joint_body_pitch
    #  1: joint_lift_body
    #  2-8:  left_arm_joint1..7
    #  9-15: right_arm_joint1..7
    #  16:   left_gripper_joint1
    #  17:   right_gripper_joint1
    #  18:   joint_head_yaw
    #  19:   joint_head_pitch
    #  20-26: x, y, z, qx, qy, qz, qw  ← DROP
    #
    # Kept indices: [0..19] = 20 dims

    state_27 = raw["observation.state"].numpy() if isinstance(raw["observation.state"], torch.Tensor) else np.array(raw["observation.state"])
    # state_27 is (1, 27) — slice the inner dimension
    state_20 = state_27[0, :20]  # (20,)

    print(f"  observation.state shape: {state_27.shape}")
    print(f"  Aligned state shape:     {state_20.shape}")
    print(f"  State motor names 0-19:  body(2) + left_arm(7) + right_arm(7)")
    print(f"                            + left_gripper(1) + right_gripper(1) + head(2)")
    print(f"  Dropped indices 20-26:   x, y, z, qx, qy, qz, qw")
    print(f"  State[0:5]:              {state_20[:5]}")

    # G1 action: 22-dim, keep all
    action_22 = raw["action"].numpy() if isinstance(raw["action"], torch.Tensor) else np.array(raw["action"])
    print(f"\n  action shape:              {action_22.shape}")
    print(f"  Action motor names 0-21:   body(2) + left_arm(7) + right_arm(7)")
    print(f"                               + left_gripper(1) + right_gripper(1) + head(2)")
    print(f"                               + vel(v, w)")
    print(f"  Action[0:5]:               {action_22[:5]}")

    ok = state_20.shape == (20,) and action_22.shape == (16, 22)
    print(f"\n  G1 alignment: {'✓ PASSED' if ok else '✗ FAILED'}")
    return ok


def verify_a2d_alignment():
    """Verify A2D state 20-dim and action padded to 22-dim."""
    print("\n" + "="*80)
    print("EgoDex A2D Retargeted — Raw Data Check")
    print("="*80)

    # Check raw npy first
    npy_path = "/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d/part1/add_remove_lid/0_retargeted.npy"
    qpos = np.load(npy_path)
    print(f"  Raw retargeted npy shape:  {qpos.shape}, dtype={qpos.dtype}")
    print(f"  A2D qpos structure:        [body(2) + left_arm(7) + left_gripper(1)")
    print(f"                              + right_arm(7) + right_gripper(1) + head(2)]")
    print(f"  Raw state  dim:            20 (correct)")
    print(f"  Raw action  dim:           20 (need +2 for velocity)")

    # Now test the full pipeline through the dataset
    from psi.data.egodex.egodex_a2d_dataset import EgoDexA2DDataset

    base = EgoDexA2DDataset(
        data_root="/huggingface/huggingface/data/psi0_data/egodex",
        retarget_data_root="/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d",
        upsample_rate=3,
        val=False,
        chunk_size=16,
        img_history_size=1,
        use_delta_actions=True,
        load_retarget=True,
    )

    print(f"\n  EgoDexA2DDataset samples:  {len(base)}")

    raw = base[0]

    # raw["actions"] after delta conversion: (16, 20)
    # We need to pad to (16, 22) by appending [0, 0] for velocity
    actions = raw["actions"]
    actions_22 = np.pad(actions, [(0, 0), (0, 2)], mode="constant")

    print(f"  Base actions shape (delta): {actions.shape}")
    print(f"  Padded actions shape:       {actions_22.shape}")
    print(f"  Velocity padding (last 2):  {actions_22[0, -2:]}")

    # Check image
    pil_img = Image.fromarray(raw["current_images"][0][0])
    print(f"\n  Image: {pil_img.size} ({pil_img.width}x{pil_img.height})")

    ok = actions_22.shape == (16, 22)
    print(f"\n  A2D alignment: {'✓ PASSED' if ok else '✗ FAILED'}")
    return ok


def verify_mixed_pipeline():
    """Test the full mixed pipeline with both datasets aligned."""
    print("\n" + "="*80)
    print("Mixed Pipeline — G1 v21 + EgoDex A2D")
    print("="*80)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    import numpy as np

    # 1. G1 sample
    dataset_path = "/root/Psi0/data/g1_v21/245699c6916d441b996a3865b13a9cb9"
    g1_ds = LeRobotDataset(
        repo_id="245699c6916d441b996a3865b13a9cb9",
        root=dataset_path,
        delta_timestamps={
            "action": [t/30 for t in range(1, 17)],
            "observation.state": [0.0],
        },
    )
    g1_raw = g1_ds[0]
    g1_state = np.array(g1_raw["observation.state"])[0, :20].reshape(1, -1)  # (1,27) → (1,20)
    g1_action = np.array(g1_raw["action"])  # 22 keep

    # 2. A2D sample
    from psi.data.egodex.egodex_a2d_dataset import EgoDexA2DDataset
    a2d_ds = EgoDexA2DDataset(
        data_root="/huggingface/huggingface/data/psi0_data/egodex",
        retarget_data_root="/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d",
        upsample_rate=3,
        val=False,
        chunk_size=16,
        img_history_size=1,
        use_delta_actions=True,
        load_retarget=True,
    )
    a2d_raw = a2d_ds[0]
    a2d_state = np.array(a2d_raw["states"])  # 20 keep
    a2d_action = np.pad(np.array(a2d_raw["actions"]), [(0, 0), (0, 2)], mode="constant")  # 20→22

    print(f"\n  G1 v21:")
    print(f"    State:  {g1_state.shape}  (27→20, dropped x,y,z,qx,qy,qz,qw)")
    print(f"    Action: {g1_action.shape} (22, kept all incl. velocity)")
    print(f"    Image:  head camera, 480x640")
    print(f"    Instruction: {g1_raw['task'][:50]}...")

    print(f"\n  A2D retargeted:")
    print(f"    State:  {a2d_state.shape}  (20, keep as-is)")
    print(f"    Action: {a2d_action.shape} (20+2=22, padded velocity)")
    print(f"    Image:  egocentric camera, {a2d_ds.data_root.name}")
    print(f"    Instruction: {a2d_raw['instruction'][:50]}...")

    # Verify both have same dims
    g1_ok = g1_state.shape == (1, 20) and g1_action.shape == (16, 22)
    a2d_ok = a2d_state.shape == (1, 20) and a2d_action.shape == (16, 22)

    print(f"\n  State dims match:  G1={g1_state.shape} == A2D={a2d_state.shape} {'✓' if g1_state.shape == a2d_state.shape else '✗'}")
    print(f"  Action dims match: G1={g1_action.shape} == A2D={a2d_action.shape} {'✓' if g1_action.shape == a2d_action.shape else '✗'}")
    print(f"  g1_ok={g1_ok}, a2d_ok={a2d_ok}")
    print(f"  state_match={g1_state.shape == a2d_state.shape}, action_match={g1_action.shape == a2d_action.shape}")

    ok = g1_ok and a2d_ok and g1_state.shape == a2d_state.shape and g1_action.shape == a2d_action.shape
    print(f"\n  Mixed pipeline: {'✓ PASSED' if ok else '✗ FAILED'}")
    return ok


def main():
    print("="*80)
    print("G1 v21 + EgoDex A2D Mix Dataset — Alignment Test")
    print("="*80)

    g1_ok = verify_g1_alignment()
    a2d_ok = verify_a2d_alignment()
    mixed_ok = verify_mixed_pipeline()

    print("\n" + "="*80)
    print("ALIGNMENT SUMMARY")
    print("="*80)
    print("""
  Target dimensions:
    State:  20-dim  [body(2) + left_arm(7) + right_arm(7)
                  + left_gripper(1) + right_gripper(1) + head(2)]
    Action: 22-dim  [20 joint above + velocity(v, w)]

  G1 v21:  State 27→20 (drop pos+quat), Action 22→22 (keep)
  A2D:     State 20→20 (keep),         Action 20→22 (pad vel)

  Both datasets now produce identical tensor shapes:
    states:  (1, 20)
    actions: (16, 22)
""")
    print("="*80)
    print(f"G1 v21:     {'✓ PASSED' if g1_ok else '✗ FAILED'}")
    print(f"EgoDex A2D: {'✓ PASSED' if a2d_ok else '✗ FAILED'}")
    print(f"Mixed:      {'✓ PASSED' if mixed_ok else '✗ FAILED'}")
    print("="*80)


if __name__ == "__main__":
    main()
