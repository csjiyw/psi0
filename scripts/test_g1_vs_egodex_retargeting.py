#!/usr/bin/env python3
"""
Compare G1 LeRobot data pipeline vs EgoDex Retargeting data pipeline.

G1 LeRobot: output_g1_v21, LeRobot v21 format, 22-dim actions
EgoDex Retargeting: HDF5+MP4+NPZ, retargeted 28-dim actions, padded to 36
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import torch


def test_g1_lerobot_data():
    """Test the G1 LeRobot data pipeline (existing, should pass)"""
    print("\n" + "="*80)
    print("TEST 1: G1 LeRobot Data Pipeline")
    print("="*80)

    try:
        from psi.config.data_lerobot import G1LerobotDataConfig
        from psi.config.transform import DataTransform, G1LerobotRepackTransform, G1ActionStateTransform, G1Psi0ModelTransform
        from psi.data.lerobot.lerobot_ext import LeRobotDatasetWrapper
        from psi.data.dataset import Dataset

        data_cfg = G1LerobotDataConfig(
            root_dir="/root/pink/ddd/output_g1_v21",
            train_repo_ids=["245699c6916d441b996a3865b13a9cb9", "cc9e6f7a8c484a1f98d373295b844124"],
            transform=DataTransform(
                repack=G1LerobotRepackTransform(
                    action_chunk_size=16,
                    pad_action_dim=22,
                    pad_state_dim=27,
                ),
                field=G1ActionStateTransform(
                    stat_path="",
                    action_norm_type="bounds_q99",
                    normalize_state=False,
                    pad_action_dim=22,
                    pad_state_dim=27,
                ),
                model=G1Psi0ModelTransform(
                    img_aug=False,
                ),
            ),
        )

        lerobot_wrapper = LeRobotDatasetWrapper(data_cfg, split="train")
        dataset = Dataset(data_cfg, lerobot_wrapper, transform_kwargs={})

        print(f"✓ Dataset: {len(dataset)} samples")
        print(f"  Format: LeRobot v21")
        print(f"  Action dim: 22 (pad to 22)")
        print(f"  State dim: 27")
        print(f"  Cameras: head, hand_left, hand_right")

        # Collect per-sample stats
        sample_stats = []

        for i in range(min(10, len(dataset))):
            s = dataset[i]
            img_arr = np.array(s["observations"][0])
            sample_stats.append({
                "states_shape": tuple(s["states"].shape),
                "states_dtype": str(s["states"].dtype),
                "actions_shape": tuple(s["actions"].shape),
                "actions_dtype": str(s["actions"].dtype),
                "actions_min": float(s["actions"].min()),
                "actions_max": float(s["actions"].max()),
                "images_count": len(s["observations"]),
                "img_shape": tuple(img_arr.shape),
                "img_dtype": str(img_arr.dtype),
                "mask_valid_ratio": float(s["actions_mask"].sum()) / s["actions_mask"].size,
            })

        # Aggregate
        first = sample_stats[0]
        print(f"\n  States: shape={first['states_shape']}, dtype={first['states_dtype']}")
        print(f"  Actions: shape={first['actions_shape']}, dtype={first['actions_dtype']}")
        print(f"  Actions range: [{min(s['actions_min'] for s in sample_stats):.4f}, {max(s['actions_max'] for s in sample_stats):.4f}]")
        print(f"  Images: {first['images_count']} cam(s), shape={first['img_shape']}")

        # Check for NaN/Inf on first sample
        sample = dataset[0]
        has_nan = bool(np.any(np.isnan(sample["actions"])) or np.any(np.isnan(sample["states"])))
        has_inf = bool(np.any(np.isinf(sample["actions"])) or np.any(np.isinf(sample["states"])))
        print(f"  NaN: {has_nan}, Inf: {has_inf}")
        ratios = [s['mask_valid_ratio'] for s in sample_stats]
        print(f"  Mask validity: {min(ratios)*100:.0f}% - {max(ratios)*100:.0f}%")

        return True, {
            "name": "G1 LeRobot",
            "n_samples": len(dataset),
            "action_dim": first["actions_shape"][1],
            "state_dim": first["states_shape"][1],
            "cameras": first["images_count"],
            "img_shape": first["img_shape"],
            "action_range": (min(s["actions_min"] for s in sample_stats), max(s["actions_max"] for s in sample_stats)),
            "format": "LeRobot v21",
        }

    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_egodex_retargeting_data():
    """Test the EgoDex Retargeting data pipeline (new, mirrors G1 LeRobot test)"""
    print("\n" + "="*80)
    print("TEST 2: EgoDex Retargeting Data Pipeline")
    print("="*80)

    try:
        from psi.config.data_egodex import EgoDexDataConfig
        from psi.config.transform import EgodexRepackTransform, ActionStateTransform, Psi0ModelTransform
        from psi.data.egodex.egodex_dataset import EgoDexDataset
        from psi.data.dataset import Dataset as MapStyleDataset

        # Check if egodex data exists
        egodex_root = "/huggingface/huggingface/data/psi0_data/egodex"
        if not Path(egodex_root).exists():
            print(f"✗ EgoDex data not found at {egodex_root}")
            return False, None

        # Check if retarget data exists
        retarget_dir = "/huggingface/huggingface/data/psi0_data/egodex_retargeting"
        if not Path(retarget_dir).exists():
            print(f"✗ EgoDex retargeting data not found at {retarget_dir}")
            return False, None

        # Check stats file
        stats_path = "/root/Psi0/assets/stats/he_raw_rel_stats_combined_no_static.json"
        if not Path(stats_path).exists():
            print(f"✗ Stats file not found at {stats_path}")
            return False, None

        print(f"✓ All paths exist")
        print(f"  Egodex root: {egodex_root}")
        print(f"  Retarget dir: {retarget_dir}")
        print(f"  Stats file: {stats_path}")

        # Check stats file content
        import json
        with open(stats_path, 'r') as f:
            stats = json.load(f)
        action_stats = stats.get("action", {})
        state_stats = stats.get("states", {})
        if "q99" in action_stats:
            print(f"  Stats dims: {len(action_stats['q99'])}")

        # Create EgoDexDataset directly (matching data_egodex.py's __call__ pattern)
        egodex_dataset = EgoDexDataset(
            data_root=Path(egodex_root),
            upsample_rate=3,
            val=False,
            chunk_size=16,
            img_history_size=1,
            use_delta_actions=True,
            load_retarget=True,
        )

        print(f"\n✓ EgoDexDataset created: {len(egodex_dataset)} raw samples")

        # Create transform instances directly (not wrapped in DataTransform)
        repack = EgodexRepackTransform(
            action_chunk_size=16,
            pad_action_dim=36,
            pad_state_dim=36,
            use_delta_actions=True,
            stage="postpre",
        )
        field = ActionStateTransform(
            stat_path=stats_path,
            action_norm_type="bounds_q99",
            normalize_state=False,
            pad_action_dim=36,
            pad_state_dim=36,
        )
        # Use G1Psi0ModelTransform which has passthrough for no vlm_processor
        from psi.config.transform import G1Psi0ModelTransform
        model = G1Psi0ModelTransform(
            img_aug=False,
        )

        print(f"✓ Transform pipeline created")
        print(f"  Action dim: 36 (28 retargeted + 8 padding)")
        print(f"  State dim: 36 (28 retargeted + 8 padding)")
        print(f"  Load retarget: True")
        print(f"  Use delta actions: True")
        print(f"  Action norm: bounds_q99 from combined stats")
        print(f"  Stats loaded: {field.action_min is not None}")

        # Test sample through the pipeline manually (same as Dataset.__getitem__)
        def apply_transform(dataset, idx, repack, field, model, vlm_processor=None):
            raw = dataset[idx]
            data = repack(raw)    # Step 1: repack
            data = field(data)    # Step 2: normalize
            data = model(data)    # Step 3: model transform
            return data

        # Collect per-sample stats through full pipeline
        sample_stats = []

        for i in range(min(10, len(egodex_dataset))):
            transformed = apply_transform(egodex_dataset, i, repack, field, model)
            img_arr = np.array(transformed["observations"][0])
            sample_stats.append({
                "states_shape": tuple(transformed["states"].shape),
                "states_dtype": str(transformed["states"].dtype),
                "actions_shape": tuple(transformed["actions"].shape),
                "actions_dtype": str(transformed["actions"].dtype),
                "actions_min": float(transformed["actions"].min()),
                "actions_max": float(transformed["actions"].max()),
                "images_count": len(transformed["observations"]),
                "img_shape": tuple(img_arr.shape),
                "img_dtype": str(img_arr.dtype),
                "mask_valid_ratio": float(transformed["actions_mask"].sum()) / transformed["actions_mask"].size if "actions_mask" in transformed else 1.0,
            })

        # Aggregate
        first = sample_stats[0]
        print(f"\n  States: shape={first['states_shape']}, dtype={first['states_dtype']}")
        print(f"  Actions: shape={first['actions_shape']}, dtype={first['actions_dtype']}")
        print(f"  Actions range: [{min(s['actions_min'] for s in sample_stats):.4f}, {max(s['actions_max'] for s in sample_stats):.4f}]")
        print(f"  Images: {first['images_count']} cam(s), shape={first['img_shape']}")

        # Check for NaN/Inf on first sample
        sample = apply_transform(egodex_dataset, 0, repack, field, model)
        has_nan = bool(np.any(np.isnan(sample["actions"])) or np.any(np.isnan(sample["states"])))
        has_inf = bool(np.any(np.isinf(sample["actions"])) or np.any(np.isinf(sample["states"])))
        print(f"  NaN: {has_nan}, Inf: {has_inf}")
        ratios = [s['mask_valid_ratio'] for s in sample_stats]
        print(f"  Mask validity: {min(ratios)*100:.0f}% - {max(ratios)*100:.0f}%")

        # Check delta action property
        print(f"  Actions mean: {sample['actions'].mean():.4f}, std: {sample['actions'].std():.4f}")
        print(f"  States mean: {sample['states'].mean():.4f}, std: {sample['states'].std():.4f}")

        # Show raw actions if available
        if "raw_actions" in sample:
            raw = sample["raw_actions"]
            print(f"  Raw actions shape: {raw.shape}, mean: {raw.mean():.4f}, std: {raw.std():.4f}")

        # Show instruction
        print(f"  Instruction: {sample.get('instruction', '')[:60]}...")

        # Show dataset name
        print(f"  Dataset name: {sample.get('dataset', 'unknown')}")

        return True, {
            "name": "EgoDex Retargeting",
            "n_samples": len(egodex_dataset),
            "action_dim": first["actions_shape"][1],
            "state_dim": first["states_shape"][1],
            "cameras": first["images_count"],
            "img_shape": first["img_shape"],
            "action_range": (min(s["actions_min"] for s in sample_stats), max(s["actions_max"] for s in sample_stats)),
            "format": "HDF5+NPZ (retargeted)",
        }

    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def main():
    print("="*80)
    print("G1 LeRobot vs EgoDex Retargeting Data Pipeline Comparison")
    print("="*80)

    # Test G1 LeRobot
    g1_pass, g1_info = test_g1_lerobot_data()

    # Test EgoDex Retargeting
    egodex_pass, egodex_info = test_egodex_retargeting_data()

    # Comparison table
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)

    if g1_info and egodex_info:
        keys = ["name", "format", "n_samples", "action_dim", "state_dim", "cameras", "img_shape", "action_range"]
        table_data = {"G1 LeRobot": g1_info, "EgoDex Retargeting": egodex_info}

        print(f"\n  {'Field':<25} {'G1 LeRobot':>25} {'EgoDex Retargeting':>25}")
        print(f"  {'-'*25} {'-'*25} {'-'*25}")
        for key in keys:
            g1_val = g1_info[key]
            eg_val = egodex_info[key]
            if key == "action_range":
                g1_val = f"[{g1_val[0]:.3f}, {g1_val[1]:.3f}]"
                eg_val = f"[{eg_val[0]:.3f}, {eg_val[1]:.3f}]"
            elif isinstance(g1_val, tuple):
                g1_val = str(g1_val)
                eg_val = str(eg_val)
            print(f"  {key:<25} {str(g1_val):>25} {str(eg_val):>25}")

        print(f"\n  Key differences:")
        print(f"    1. Action dim: G1=22, EgoDex=36 (28+8 padding)")
        print(f"    2. State dim: G1=27, EgoDex=36 (28+8 padding)")
        print(f"    3. Format: G1=LeRobot v21, EgoDex=HDF5+NPZ")
        print(f"    4. EgoDex uses delta actions (frame-to-frame diff)")
        print(f"    5. G1 uses per-dataset stats, EgoDex uses combined HE+G1 stats")
    else:
        print(f"\n  G1 LeRobot: {'PASS' if g1_pass else 'FAIL'}")
        print(f"  EgoDex Retargeting: {'PASS' if egodex_pass else 'FAIL'}")

    print("\n" + "="*80)
    print(f"G1 LeRobot: {'✓ PASSED' if g1_pass else '✗ FAILED'}")
    print(f"EgoDex Retargeting: {'✓ PASSED' if egodex_pass else '✗ FAILED'}")
    print("="*80)

    return g1_pass and egodex_pass


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
