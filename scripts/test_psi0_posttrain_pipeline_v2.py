#!/usr/bin/env python3
"""
Comprehensive test script for Psi0 posttrain pipeline with LeRobot data
Tests: state, action, video, chunk mechanism, normalization
"""

import sys
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import os
import json
import torch
import numpy as np
from tqdm import tqdm

def test_data_config():
    """Test 1: Verify data config loads correctly"""
    print("\n" + "="*80)
    print("TEST 1: Data Configuration")
    print("="*80)
    
    try:
        # Check if stats file exists
        stats_path = "/root/pink/ddd/output_g1_v21/245699c6916d441b996a3865b13a9cb9/meta/stats.json"
        if os.path.exists(stats_path):
            print(f"✓ Stats file exists: {stats_path}")
            with open(stats_path, 'r') as f:
                stats = json.load(f)
            print(f"  Stats keys: {list(stats.keys())}")
            
            if 'action' in stats:
                print(f"  Action stats:")
                print(f"    min shape: {len(stats['action']['min'])}")
                print(f"    max shape: {len(stats['action']['max'])}")
                if 'q01' in stats['action']:
                    print(f"    q01 shape: {len(stats['action']['q01'])}")
                    print(f"    q99 shape: {len(stats['action']['q99'])}")
                    print(f"    q01[0:3]: {stats['action']['q01'][:3]}")
                    print(f"    q99[0:3]: {stats['action']['q99'][:3]}")
            
            if 'observation.state' in stats:
                print(f"  State stats:")
                print(f"    min shape: {len(stats['observation.state']['min'])}")
                print(f"    max shape: {len(stats['observation.state']['max'])}")
        else:
            print(f"✗ Stats file NOT found: {stats_path}")
            return False
            
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_raw_data_loading():
    """Test 2: Verify raw data loading from LeRobot"""
    print("\n" + "="*80)
    print("TEST 2: Raw Data Loading")
    print("="*80)
    
    from psi.data.lerobot.lerobot_ext import LeRobotDatasetWrapper
    from psi.config.data_lerobot import LerobotDataConfig
    from psi.config.transform import LerobotRepackTransform, ActionStateTransform, Psi0ModelTransform
    
    try:
        # Create a minimal config for testing
        class TestRepack(LerobotRepackTransform):
            pass
        
        class TestField(ActionStateTransform):
            stat_path: str = ""
            action_norm_type: str = "bounds_q99"
            normalize_state: bool = False
        
        class TestModel(Psi0ModelTransform):
            pass
        
        from psi.config.transform import DataTransform
        
        class TestDataConfig(LerobotDataConfig):
            root_dir: str = "/root/pink/ddd/output_g1_v21"
            train_repo_ids: list = ["245699c6916d441b996a3865b13a9cb9", "cc9e6f7a8c484a1f98d373295b844124"]
            transform: DataTransform
        
        data_cfg = TestDataConfig(
            transform=DataTransform(
                repack=TestRepack(),
                field=TestField(),
                model=TestModel()
            )
        )
        dataset = LeRobotDatasetWrapper(data_cfg, split="train")
        
        print(f"✓ Dataset loaded: {len(dataset)} samples")
        
        # Test a few samples
        for i in range(min(3, len(dataset))):
            sample = dataset[i]
            
            print(f"\n  Sample {i}:")
            
            # Check action
            if 'action' in sample:
                action = sample['action']
                print(f"    action: shape={action.shape}, dtype={action.dtype}")
                assert action.shape[0] == 16, f"Expected 16 action chunks, got {action.shape[0]}"
                assert action.shape[1] == 22, f"Expected 22 action dims, got {action.shape[1]}"
            
            # Check state
            if 'observation.state' in sample:
                state = sample['observation.state']
                print(f"    observation.state: shape={state.shape}, dtype={state.dtype}")
                # State can be (27,) or (1, 27)
                assert state.shape[-1] == 27, f"Expected 27 state dims, got {state.shape[-1]}"
            
            # Check images
            if 'observation.images.head' in sample:
                img = sample['observation.images.head']
                print(f"    observation.images.head: shape={img.shape}, dtype={img.dtype}")
            
            # Check action_is_pad
            if 'action_is_pad' in sample:
                print(f"    action_is_pad: shape={sample['action_is_pad'].shape}, sum={sample['action_is_pad'].sum()}")
        
        print("\n✓ Raw data loading test PASSED")
        return True
        
    except Exception as e:
        print(f"\n✗ Raw data loading test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_repack_transform():
    """Test 3: Verify repack transform"""
    print("\n" + "="*80)
    print("TEST 3: Repack Transform")
    print("="*80)
    
    from psi.config.transform import LerobotRepackTransform
    
    try:
        repack = LerobotRepackTransform()
        
        # Create mock data mimicking LeRobot format
        mock_data = {
            "observation.state": torch.randn(27),
            "action": torch.randn(16, 22),
            "observation.images.head": torch.rand(3, 480, 640),  # Float [0,1]
            "task": "Test task instruction",
            "action_is_pad": torch.zeros(16, dtype=torch.bool),
            "dataset_index": "test_dataset"
        }
        
        print("Input data shapes:")
        for k, v in mock_data.items():
            if isinstance(v, torch.Tensor):
                print(f"  {k}: {v.shape}")
            else:
                print(f"  {k}: {type(v)}")
        
        result = repack(mock_data)
        
        print("\nOutput data:")
        for k, v in result.items():
            if isinstance(v, (torch.Tensor, np.ndarray)):
                print(f"  {k}: {v.shape}, dtype={v.dtype}")
            elif isinstance(v, list):
                print(f"  {k}: list of {len(v)} items")
            else:
                print(f"  {k}: {type(v)} = {str(v)[:50]}")
        
        # Verify outputs
        assert "observations" in result, "Missing observations"
        assert len(result["observations"]) == 1, "Expected 1 observation"
        assert "states" in result, "Missing states"
        assert result["states"].shape == (1, 27), f"Expected states shape (1, 27), got {result['states'].shape}"
        assert "actions" in result, "Missing actions"
        assert result["actions"].shape == (16, 22), f"Expected actions shape (16, 22), got {result['actions'].shape}"
        assert "actions_mask" in result, "Missing actions_mask"
        assert result["actions_mask"].shape == (16, 22), f"Expected mask shape (16, 22), got {result['actions_mask'].shape}"
        
        print("\n✓ Repack transform test PASSED")
        return True
        
    except Exception as e:
        print(f"\n✗ Repack transform test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_normalization():
    """Test 4: Verify action normalization"""
    print("\n" + "="*80)
    print("TEST 4: Normalization")
    print("="*80)
    
    from psi.config.transform import ActionStateTransform
    
    try:
        # Load stats
        stats_path = "/root/pink/ddd/output_g1_v21/245699c6916d441b996a3865b13a9cb9/meta/stats.json"
        with open(stats_path, 'r') as f:
            stats = json.load(f)
        
        # Create transform
        class TestField(ActionStateTransform):
            stat_path: str = ""
            action_norm_type: str = "bounds_q99"
            normalize_state: bool = False
            pad_action_dim: int = 22
        
        field_transform = TestField()
        field_transform.populate_stats(stats)
        
        print(f"✓ Action normalization config:")
        print(f"  action_min shape: {len(field_transform.action_min)}")
        print(f"  action_max shape: {len(field_transform.action_max)}")
        print(f"  action_min[0:3]: {field_transform.action_min[:3]}")
        print(f"  action_max[0:3]: {field_transform.action_max[:3]}")
        
        # Test normalization with raw actions in the expected range
        # Use values within the q01-q99 range
        test_action = np.random.uniform(
            low=field_transform.action_min,
            high=field_transform.action_max,
            size=(16, 22)
        ).astype(np.float32)
        
        test_data = {"actions": test_action}
        
        normalized = field_transform(test_data)
        
        print(f"\n✓ Normalization test:")
        print(f"  Input action range: [{test_action.min():.4f}, {test_action.max():.4f}]")
        print(f"  Output action range: [{normalized['actions'].min():.4f}, {normalized['actions'].max():.4f}]")
        print(f"  Output action shape: {normalized['actions'].shape}")
        print(f"  Output action mean: {normalized['actions'].mean():.4f}, std: {normalized['actions'].std():.4f}")
        
        # Verify normalization is mostly in [-1, 1] (allowing some clipping)
        assert normalized['actions'].min() >= -1.1, f"Normalized action min {normalized['actions'].min()} < -1.1"
        assert normalized['actions'].max() <= 1.1, f"Normalized action max {normalized['actions'].max()} > 1.1"
        
        # Test denormalization
        denormalized = field_transform.denormalize(torch.tensor(normalized['actions']))
        print(f"\n  Denormalized action range: [{denormalized.min():.4f}, {denormalized.max():.4f}]")
        
        print("\n✓ Normalization test PASSED")
        return True
        
    except Exception as e:
        print(f"\n✗ Normalization test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_pipeline():
    """Test 5: Full pipeline integration"""
    print("\n" + "="*80)
    print("TEST 5: Full Pipeline Integration")
    print("="*80)
    
    try:
        from psi.config.data_lerobot import LerobotDataConfig
        from psi.config.transform import LerobotRepackTransform, ActionStateTransform, Psi0ModelTransform, DataTransform
        from psi.data.lerobot.lerobot_ext import LeRobotDatasetWrapper
        from psi.data.dataset import Dataset
        
        # Create transforms
        class G1Repack(LerobotRepackTransform):
            dataset_name: str = "lerobot_g1"
            action_chunk_size: int = 16
        
        class G1Field(ActionStateTransform):
            stat_path: str = ""
            action_norm_type: str = "bounds_q99"
            normalize_state: bool = False
            pad_action_dim: int = 22
            pad_state_dim: int = 27
        
        class G1Model(Psi0ModelTransform):
            img_aug: bool = False
        
        # Create config
        class G1DataConfig(LerobotDataConfig):
            root_dir: str = "/root/pink/ddd/output_g1_v21"
            train_repo_ids: list = ["245699c6916d441b996a3865b13a9cb9", "cc9e6f7a8c484a1f98d373295b844124"]
            transform: DataTransform
        
        data_cfg = G1DataConfig(
            transform=DataTransform(
                repack=G1Repack(),
                field=G1Field(),
                model=G1Model()
            )
        )
        
        print(f"✓ Config created")
        print(f"  Action min loaded: {data_cfg.transform.field.action_min is not None}")
        if data_cfg.transform.field.action_min is not None:
            print(f"  Action min shape: {len(data_cfg.transform.field.action_min)}")
        
        # Create dataset
        lerobot_wrapper = LeRobotDatasetWrapper(data_cfg, split="train")
        dataset = Dataset(data_cfg, lerobot_wrapper, transform_kwargs={})
        
        print(f"✓ Full dataset created: {len(dataset)} samples")
        
        # Test a few samples
        print("\nTesting samples:")
        success_count = 0
        for i in range(min(5, len(dataset))):
            try:
                sample = dataset[i]
                print(f"\n  Sample {i}:")
                
                # Check keys
                expected_keys = ["observations", "states", "actions", "instruction", "dataset", "actions_mask"]
                all_present = True
                for key in expected_keys:
                    if key in sample:
                        if isinstance(sample[key], (torch.Tensor, np.ndarray)):
                            print(f"    ✓ {key}: {sample[key].shape}")
                        elif isinstance(sample[key], list):
                            print(f"    ✓ {key}: list of {len(sample[key])} items")
                        else:
                            print(f"    ✓ {key}: {type(sample[key]).__name__}")
                    else:
                        print(f"    ✗ {key}: MISSING")
                        all_present = False
                
                if not all_present:
                    continue
                
                # Verify shapes
                if "states" in sample:
                    states = sample["states"]
                    if hasattr(states, "shape"):
                        assert states.shape[-1] == 27, f"Expected state dim 27, got {states.shape[-1]}"
                
                if "actions" in sample:
                    actions = sample["actions"]
                    if hasattr(actions, "shape"):
                        assert actions.shape[0] == 16, f"Expected 16 action chunks, got {actions.shape[0]}"
                        assert actions.shape[1] == 22, f"Expected 22 action dims, got {actions.shape[1]}"
                        # Check normalization
                        if hasattr(actions, "min"):
                            assert actions.min() >= -1.1, f"Action min {actions.min()} < -1.1"
                            assert actions.max() <= 1.1, f"Action max {actions.max()} > 1.1"
                            print(f"    ✓ Actions normalized: [{actions.min():.3f}, {actions.max():.3f}]")
                
                if "actions_mask" in sample:
                    mask = sample["actions_mask"]
                    print(f"    ✓ actions_mask: {mask.shape}, valid={mask.sum()}")
                
                success_count += 1
                
            except Exception as e:
                print(f"    ✗ Error processing sample {i}: {e}")
                continue
        
        print(f"\n✓ Successfully processed {success_count}/5 samples")
        if success_count >= 3:
            print("✓ Full pipeline test PASSED")
            return True
        else:
            print("✗ Full pipeline test FAILED (not enough successful samples)")
            return False
        
    except Exception as e:
        print(f"\n✗ Full pipeline test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("="*80)
    print("PSI0 POSTTRAIN PIPELINE TEST SUITE")
    print("="*80)
    
    results = {}
    
    # Run tests
    results["data_config"] = test_data_config()
    results["raw_data_loading"] = test_raw_data_loading()
    results["repack_transform"] = test_repack_transform()
    results["normalization"] = test_normalization()
    results["full_pipeline"] = test_full_pipeline()
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, result in results.items():
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name}: {status}")
    
    all_passed = all(results.values())
    print("\n" + "="*80)
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
    else:
        print("⚠ SOME TESTS FAILED - Please review errors above")
    print("="*80)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
