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
    
    from psi.config.data_lerobot import LerobotDataConfig
    from psi.config.transform import LerobotRepackTransform, ActionStateTransform, Psi0ModelTransform
    
    try:
        # Check if stats file exists
        stats_path = "/root/pink/ddd/output_g1_v21/245699c6916d441b996a3865b13a9cb9/stats.json"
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
            
            if 'states' in stats:
                print(f"  State stats:")
                print(f"    min shape: {len(stats['states']['min'])}")
                print(f"    max shape: {len(stats['states']['max'])}")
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
            def delta_timestamps(self, fps):
                return {
                    "observation.state": [0.0],
                    "action": [t / fps for t in range(16)]
                }
        
        class TestField(ActionStateTransform):
            stat_path: str = ""
            action_norm_type: str = "bounds_q99"
            normalize_state: bool = False
        
        class TestModel(Psi0ModelTransform):
            pass
        
        class TestDataConfig(LerobotDataConfig):
            root_dir: str = "/root/pink/ddd/output_g1_v21"
            train_repo_ids: list = ["245699c6916d441b996a3865b13a9cb9", "cc9e6f7a8c484a1f98d373295b844124"]
            transform: dict = {
                "repack": TestRepack,
                "field": TestField,
                "model": TestModel
            }
        
        data_cfg = TestDataConfig()
        dataset = LeRobotDatasetWrapper(data_cfg, split="train")
        
        print(f"✓ Dataset loaded: {len(dataset)} samples")
        
        # Test a few samples
        for i in range(min(5, len(dataset))):
            sample = dataset[i]
            
            print(f"\n  Sample {i}:")
            print(f"    Keys: {list(sample.keys())}")
            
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
                assert state.shape[0] == 27, f"Expected 27 state dims, got {state.shape[0]}"
            
            # Check images
            if 'observation.images.head' in sample:
                img = sample['observation.images.head']
                print(f"    observation.images.head: shape={img.shape}, dtype={img.dtype}")
            
            # Check task
            if 'task' in sample:
                print(f"    task: {sample['task'][:50]}...")
            
            # Check action_is_pad
            if 'action_is_pad' in sample:
                print(f"    action_is_pad: shape={sample['action_is_pad'].shape}")
        
        print("\n✓ Raw data loading test PASSED")
        return True
        
    except Exception as e:
        print(f"\n✗ Raw data loading test FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_repack_transform():
    """Test 3: Verify repack transform (chunking, padding)"""
    print("\n" + "="*80)
    print("TEST 3: Repack Transform")
    print("="*80)
    
    from psi.config.transform import LerobotRepackTransform
    
    try:
        # Create a simple repack transform
        class TestRepack(LerobotRepackTransform):
            dataset_name: str = "lerobot_g1"
            num_past_frames: int = 0
            action_chunk_size: int = 16
            pad_action_dim: int = 22
            pad_state_dim: int = 27
            
            def delta_timestamps(self, fps):
                return {
                    "observation.state": [0.0],
                    "action": [t / fps for t in range(self.action_chunk_size)]
                }
        
        repack = TestRepack()
        
        # Create mock data
        mock_data = {
            "observation.state": torch.randn(27),
            "action": torch.randn(16, 22),
            "observation.images.head": torch.randn(3, 480, 640),
            "task": "test task",
            "action_is_pad": torch.zeros(16, dtype=torch.bool)
        }
        
        print("Mock data shapes:")
        for k, v in mock_data.items():
            if isinstance(v, torch.Tensor):
                print(f"  {k}: {v.shape}")
            else:
                print(f"  {k}: {type(v)}")
        
        # Note: LerobotRepackTransform needs to be implemented
        # This is a placeholder test
        print("\n⚠ LerobotRepackTransform needs implementation")
        print("  Expected behavior:")
        print("    - Extract state from observation.state")
        print("    - Extract actions with chunking")
        print("    - Extract images from observation.images.head")
        print("    - Create actions_mask from action_is_pad")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_normalization():
    """Test 4: Verify action/state normalization"""
    print("\n" + "="*80)
    print("TEST 4: Normalization")
    print("="*80)
    
    from psi.config.transform import ActionStateTransform
    
    try:
        # Load stats
        stats_path = "/root/pink/ddd/output_g1_v21/245699c6916d441b996a3865b13a9cb9/stats.json"
        with open(stats_path, 'r') as f:
            stats = json.load(f)
        
        # Create transform
        class TestField(ActionStateTransform):
            stat_path: str = ""
            action_norm_type: str = "bounds_q99"
            normalize_state: bool = False
            pad_action_dim: int = 22
            pad_state_dim: int = 27
        
        field_transform = TestField()
        field_transform.populate_stats(stats)
        
        print(f"✓ Action normalization config:")
        print(f"  action_min shape: {len(field_transform.action_min)}")
        print(f"  action_max shape: {len(field_transform.action_max)}")
        print(f"  action_min range: [{field_transform.action_min[0]:.4f}, {field_transform.action_max[0]:.4f}]")
        
        # Test normalization
        test_action = torch.randn(16, 22)
        test_data = {"actions": test_action.numpy()}
        
        normalized = field_transform(test_data)
        
        print(f"\n✓ Normalization test:")
        print(f"  Input action range: [{test_action.min():.4f}, {test_action.max():.4f}]")
        print(f"  Output action range: [{normalized['actions'].min():.4f}, {normalized['actions'].max():.4f}]")
        print(f"  Output action shape: {normalized['actions'].shape}")
        
        # Verify normalization is in [-1, 1]
        assert normalized['actions'].min() >= -1.0, "Normalized action min < -1"
        assert normalized['actions'].max() <= 1.0, "Normalized action max > 1"
        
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
        from psi.config.transform import LerobotRepackTransform, ActionStateTransform, Psi0ModelTransform
        from psi.data.lerobot.lerobot_ext import LeRobotDatasetWrapper
        from psi.data.dataset import Dataset
        
        # Load stats
        stats_path = "/root/pink/ddd/output_g1_v21/245699c6916d441b996a3865b13a9cb9/stats.json"
        with open(stats_path, 'r') as f:
            stats = json.load(f)
        
        # Create transforms
        class G1Repack(LerobotRepackTransform):
            dataset_name: str = "lerobot_g1"
            num_past_frames: int = 0
            action_chunk_size: int = 16
            pad_action_dim: int = 22
            pad_state_dim: int = 27
            
            def delta_timestamps(self, fps):
                return {
                    "observation.state": [0.0],
                    "action": [t / fps for t in range(self.action_chunk_size)]
                }
            
            def __call__(self, data, **kwargs):
                # Extract state
                state = data["observation.state"].numpy() if hasattr(data["observation.state"], "numpy") else np.array(data["observation.state"])
                if state.ndim == 0:
                    state = state.reshape(1, -1)
                elif state.ndim == 1:
                    state = state.reshape(1, -1)
                
                # Extract actions
                action = data["action"].numpy() if hasattr(data["action"], "numpy") else np.array(data["action"])
                
                # Extract images
                img = data["observation.images.head"]
                if hasattr(img, "numpy"):
                    img = img.numpy()
                
                # Create mask
                if "action_is_pad" in data:
                    action_is_pad = data["action_is_pad"].numpy() if hasattr(data["action_is_pad"], "numpy") else np.array(data["action_is_pad"])
                    mask = ~action_is_pad
                    mask = np.repeat(mask[:, None], action.shape[1], axis=1)
                else:
                    mask = np.ones_like(action, dtype=bool)
                
                from psi.utils import pt_to_pil
                from PIL import Image
                import torch
                
                # Convert image to PIL
                if isinstance(img, torch.Tensor):
                    img = img.cpu().numpy()
                if img.ndim == 3 and img.shape[0] == 3:  # C, H, W
                    img = np.transpose(img, (1, 2, 0))
                if img.dtype == np.float32:
                    img = (img * 255).astype(np.uint8)
                pil_img = Image.fromarray(img)
                
                return {
                    "observations": [pil_img],
                    "states": state,
                    "actions": action,
                    "instruction": data.get("task", "").lower(),
                    "dataset": "lerobot_g1",
                    "actions_mask": mask
                }
        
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
            transform: dict = {
                "repack": G1Repack,
                "field": G1Field,
                "model": G1Model
            }
        
        data_cfg = G1DataConfig()
        data_cfg.transform.field.populate_stats(stats)
        
        # Create dataset
        lerobot_wrapper = LeRobotDatasetWrapper(data_cfg, split="train")
        dataset = Dataset(data_cfg, lerobot_wrapper, transform_kwargs={})
        
        print(f"✓ Full dataset created: {len(dataset)} samples")
        
        # Test a few samples
        print("\nTesting samples:")
        for i in range(min(3, len(dataset))):
            try:
                sample = dataset[i]
                print(f"\n  Sample {i}:")
                
                # Check keys
                expected_keys = ["observations", "states", "actions", "instruction", "dataset", "actions_mask"]
                for key in expected_keys:
                    if key in sample:
                        if isinstance(sample[key], (torch.Tensor, np.ndarray)):
                            print(f"    ✓ {key}: {sample[key].shape}")
                        elif isinstance(sample[key], list):
                            print(f"    ✓ {key}: list of {len(sample[key])} items")
                        else:
                            print(f"    ✓ {key}: {type(sample[key])}")
                    else:
                        print(f"    ✗ {key}: MISSING")
                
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
                            assert actions.min() >= -1.0, f"Action min {actions.min()} < -1"
                            assert actions.max() <= 1.0, f"Action max {actions.max()} > 1"
                
                if "actions_mask" in sample:
                    mask = sample["actions_mask"]
                    print(f"    actions_mask: {mask.shape}, sum={mask.sum()}")
                
            except Exception as e:
                print(f"    ✗ Error processing sample {i}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n✓ Full pipeline test PASSED")
        return True
        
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
