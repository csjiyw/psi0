#!/usr/bin/env python3
"""
Full Psi0 pipeline test for G1 v21 + EgoDex A2D mix

Tests the complete data pipeline:
1. G1 v21 LeRobot dataset → G1A2DG1RepackTransform (27→20 state, 22 action)
2. EgoDex A2D dataset → G1A2DEgoDexRepackTransform (20 state, 20→22 action)
3. MixedDataset with token_mixture sampler
4. ActionStateTransform normalization
5. Psi0ModelTransform image processing
6. Dataloader batching
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import torch
from PIL import Image
from psi.config.data_g1_a2d_mix import G1A2DMixDataConfig
from psi.config.transform import (
    G1A2DMixedRepackTransform,
    G1A2DG1RepackTransform,
    G1A2DEgoDexRepackTransform,
    G1A2DActionStateTransform,
    Psi0ModelTransform,
    DataTransform,
)


def test_g1_repack_transform():
    """Test G1 v21 data through G1A2DG1RepackTransform"""
    print("\n" + "="*80)
    print("TEST 1: G1 v21 → G1A2DG1RepackTransform")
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
    repack = G1A2DG1RepackTransform()
    result = repack(raw)

    print(f"  Input state:  {raw['observation.state'].shape}")
    print(f"  Output state: {result['states'].shape}")
    print(f"  Input action: {raw['action'].shape}")
    print(f"  Output action: {result['actions'].shape}")
    print(f"  Observations: {len(result['observations'])} image(s)")
    print(f"  Dataset: {result['dataset']}")
    print(f"  Instruction: {result['instruction'][:60]}...")

    ok = (
        result['states'].shape == (1, 20)
        and result['actions'].shape == (16, 22)
        and len(result['observations']) == 1
    )
    print(f"\n  Result: {'✓ PASSED' if ok else '✗ FAILED'}")
    return ok


def test_a2d_repack_transform():
    """Test EgoDex A2D data through G1A2DEgoDexRepackTransform"""
    print("\n" + "="*80)
    print("TEST 2: EgoDex A2D → G1A2DEgoDexRepackTransform")
    print("="*80)

    from psi.data.egodex.egodex_a2d_dataset import EgoDexA2DDataset

    ds = EgoDexA2DDataset(
        data_root="/huggingface/huggingface/data/psi0_data/egodex",
        retarget_data_root="/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d",
        upsample_rate=3,
        val=False,
        chunk_size=16,
        img_history_size=1,
        use_delta_actions=True,
        load_retarget=True,
    )

    raw = ds[0]
    repack = G1A2DEgoDexRepackTransform()
    result = repack(raw)

    print(f"  Input state:  {raw['states'].shape}")
    print(f"  Output state: {result['states'].shape}")
    print(f"  Input action: {raw['actions'].shape}")
    print(f"  Output action: {result['actions'].shape}")
    print(f"  Observations: {len(result['observations'])} image(s)")
    print(f"  Dataset: {result['dataset']}")
    print(f"  Instruction: {result['instruction'][:60]}...")

    # Verify velocity padding
    vel = result['actions'][0, -2:]
    print(f"  Velocity padding (last 2): {vel} (should be [0, 0])")

    ok = (
        result['states'].shape == (1, 20)
        and result['actions'].shape == (16, 22)
        and vel[0] == 0.0 and vel[1] == 0.0
    )
    print(f"\n  Result: {'✓ PASSED' if ok else '✗ FAILED'}")
    return ok


def test_mixed_repack_dispatch():
    """Test G1A2DMixedRepackTransform dispatching"""
    print("\n" + "="*80)
    print("TEST 3: G1A2DMixedRepackTransform Dispatch")
    print("="*80)

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    from psi.data.egodex.egodex_a2d_dataset import EgoDexA2DDataset

    # G1 sample
    g1_path = "/root/Psi0/data/g1_v21/245699c6916d441b996a3865b13a9cb9"
    g1_ds = LeRobotDataset(
        repo_id="245699c6916d441b996a3865b13a9cb9",
        root=g1_path,
        delta_timestamps={
            "action": [t/30 for t in range(1, 17)],
            "observation.state": [0.0],
        },
    )
    # A2D sample (raw)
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

    # Mixed repack
    mixed_repack = G1A2DMixedRepackTransform()
    g1_result = mixed_repack(g1_ds[0])
    a2d_result = mixed_repack(a2d_ds[0])

    print(f"  G1 dispatch: state={g1_result['states'].shape}, action={g1_result['actions'].shape}, dataset={g1_result['dataset']}")
    print(f"  A2D dispatch: state={a2d_result['states'].shape}, action={a2d_result['actions'].shape}, dataset={a2d_result['dataset']}")

    ok = (
        g1_result['states'].shape == (1, 20)
        and g1_result['actions'].shape == (16, 22)
        and a2d_result['states'].shape == (1, 20)
        and a2d_result['actions'].shape == (16, 22)
    )
    print(f"\n  Result: {'✓ PASSED' if ok else '✗ FAILED'}")
    return ok


def test_data_config():
    """Test G1A2DMixDataConfig creating the mixed dataset"""
    print("\n" + "="*80)
    print("TEST 4: G1A2DMixDataConfig Pipeline")
    print("="*80)

    # Create data config
    data_cfg = G1A2DMixDataConfig(
        root_dir="/root/Psi0/data/g1_v21",
        train_repo_ids=["245699c6916d441b996a3865b13a9cb9"],
        egodex_a2d={
            "root_dir": "/huggingface/huggingface/data/psi0_data/egodex",
            "retarget_root_dir": "/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d",
            "ratio": 0.5,
            "upsample_rate": 3,
        },
        sampler="batch_mixture",
        transform=DataTransform(
            repack=G1A2DMixedRepackTransform(
                action_chunk_size=16,
                pad_action_dim=22,
                pad_state_dim=20,
            ),
            field=G1A2DActionStateTransform(
                stat_path="",
                action_norm_type="bounds_q99",
                normalize_state=False,
                pad_action_dim=22,
                pad_state_dim=20,
            ),
            model=Psi0ModelTransform(
                img_aug=False,
            ),
        ),
    )

    dataset = data_cfg(split="train")

    print(f"  Dataset type: {type(dataset).__name__}")
    print(f"  Dataset length: {len(dataset)}")
    print(f"  Stats loaded: {data_cfg.transform.field.action_min is not None}")
    print(f"  Action min dim: {len(data_cfg.transform.field.action_min)}")
    print(f"  Action max dim: {len(data_cfg.transform.field.action_max)}")

    # MixtureDataset requires (dataset_id, sample_id) tuple index
    # dataset[0] = (0, 0) for first dataset first sample
    batch = dataset[(0, 0)]
    print(f"  Batch keys: {list(batch.keys())}")
    print(f"  States shape: {batch['states'].shape}")
    print(f"  Actions shape: {batch['actions'].shape}")
    print(f"  Observations: {len(batch['observations'])} image(s)")
    print(f"  Instruction: {batch['instruction'][:60]}...")
    print(f"  Dataset: {batch.get('dataset', 'N/A')}")

    ok = (
        batch['states'].shape == (1, 20)
        and batch['actions'].shape == (16, 22)
        and len(batch['observations']) == 1
    )
    print(f"\n  Result: {'✓ PASSED' if ok else '✗ FAILED'}")
    return ok


def test_dataloader():
    """Test dataloader with the mixed dataset"""
    print("\n" + "="*80)
    print("TEST 5: Dataloader Batching")
    print("="*80)

    from torch.utils.data import DataLoader

    data_cfg = G1A2DMixDataConfig(
        root_dir="/root/Psi0/data/g1_v21",
        train_repo_ids=["245699c6916d441b996a3865b13a9cb9"],
        egodex_a2d={
            "root_dir": "/huggingface/huggingface/data/psi0_data/egodex",
            "retarget_root_dir": "/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d",
            "ratio": 0.5,
            "upsample_rate": 3,
        },
        sampler="batch_mixture",
        transform=DataTransform(
            repack=G1A2DMixedRepackTransform(
                action_chunk_size=16,
                pad_action_dim=22,
                pad_state_dim=20,
            ),
            field=ActionStateTransform(
                stat_path="",
                action_norm_type="bounds_q99",
                normalize_state=False,
                pad_action_dim=22,
                pad_state_dim=20,
            ),
            model=Psi0ModelTransform(
                img_aug=False,
            ),
        ),
    )

    dataset = data_cfg(split="train")
    loader = DataLoader(
        dataset,
        batch_size=4,
        num_workers=2,
        collate_fn=lambda x: x,
    )

    batch = next(iter(loader))
    print(f"  Batch size: {len(batch)} samples")
    print(f"  Batch[0] keys: {list(batch[0].keys())}")
    print(f"  Batch[0] states: {batch[0]['states'].shape}")
    print(f"  Batch[0] actions: {batch[0]['actions'].shape}")
    print(f"  Batch[0] observations: {len(batch[0]['observations'])} image(s)")

    # Verify all samples in batch have same shape
    all_ok = True
    for i, sample in enumerate(batch[:2]):
        s_shape = sample['states'].shape
        a_shape = sample['actions'].shape
        print(f"  Sample {i}: state={s_shape}, action={a_shape}")
        if s_shape != (1, 20) or a_shape != (16, 22):
            all_ok = False

    print(f"\n  Result: {'✓ PASSED' if all_ok else '✗ FAILED'}")
    return all_ok


def test_config_import():
    """Test importing the training config"""
    print("\n" + "="*80)
    print("TEST 6: Training Config Import")
    print("="*80)

    try:
        from psi.config.train.posttrain_g1_a2d_mix_psi0_config import (
            DynamicDataTransform,
            DynamicDataConfig,
            DynamicLaunchConfig,
        )

        print(f"  DynamicDataTransform: {DynamicDataTransform}")
        print(f"  DynamicDataConfig: {DynamicDataConfig}")
        print(f"  DynamicLaunchConfig: {DynamicLaunchConfig}")
        print(f"  ✓ Import successful")

        ok = True
    except Exception as e:
        print(f"  ✗ Import failed: {e}")
        ok = False

    return ok


def main():
    print("="*80)
    print("Psi0 Pipeline Test — G1 v21 + EgoDex A2D Mix")
    print("="*80)

    results = {}

    # Test 1: G1 repack
    results['G1 Repack'] = test_g1_repack_transform()

    # Test 2: A2D repack
    results['A2D Repack'] = test_a2d_repack_transform()

    # Test 3: Mixed repack dispatch
    results['Mixed Dispatch'] = test_mixed_repack_dispatch()

    # Test 4: Data config
    results['Data Config'] = test_data_config()

    # Test 5: Dataloader
    results['Dataloader'] = test_dataloader()

    # Test 6: Config import
    results['Config Import'] = test_config_import()

    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    all_passed = True
    for name, passed in results.items():
        print(f"  {name:20s}: {'✓ PASSED' if passed else '✗ FAILED'}")
        if not passed:
            all_passed = False

    print("\n" + "="*80)
    if all_passed:
        print("ALL TESTS PASSED ✓")
    else:
        print("SOME TESTS FAILED ✗")
    print("="*80)

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
