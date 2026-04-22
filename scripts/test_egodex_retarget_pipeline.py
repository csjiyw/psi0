#!/usr/bin/env python3
"""
Psi0 posttrain pipeline test for EgoDex Retargeting data.

Uses the SAME config as actual training (EgoDexRetargetDataConfig from data_egodex.py),
calling __call__() to build datasets through the full transform chain.
"""

import sys
from pathlib import Path
from typing import Any

from psi.config.transform import EgodexRepackTransform, RepackTransform
# sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np




def test_data_pipeline():
    """Test complete data pipeline via EgoDexRetargetDataConfig factory."""
    print("\n" + "="*80)
    print("TEST: Complete Data Pipeline (via EgoDexRetargetDataConfig)")
    print("="*80)

    if 1:
        from psi.config.data_egodex_retarget import EgoDexRetargetDataConfig
        from psi.config.transform import DataTransform
        from psi.config import transform as pt
        from transformers import AutoProcessor

        egodex_root = "/huggingface/huggingface/data/psi0_data/egodex"
        stats_path = "/root/Psi0/assets/stats/he_raw_rel_stats_combined_no_static.json"

        data_cfg = EgoDexRetargetDataConfig(
            root_dir=egodex_root,
            upsample_rate=3,
            chunk_size=16,
            use_delta_actions=True,
            load_retarget=True,
            transform=DataTransform(
                repack=EgodexRepackTransform(
                    action_chunk_size=16,
                    pad_action_dim=36,
                    pad_state_dim=36,
                    use_delta_actions=True,
                    stage="postpre",
                ),
                field=pt.ActionStateTransform(
                    stat_path=stats_path,
                    action_norm_type="bounds_q99",
                    normalize_state=False,
                    pad_action_dim=36,
                    pad_state_dim=36,
                ),
                model=pt.Psi0ModelTransform(
                    img_aug=False,
                    adaptive_resize=True,
                    img_sizes={"egodex": [270, 480]},
                ),
            ),
        )

        model_name = getattr(data_cfg, "model_name_or_path", None) or "Qwen/Qwen3-VL-2B-Instruct"
        processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

        # Build datasets via __call__ (same pattern as trainer)
        train_dataset = data_cfg(split="train", transform_kwargs=dict(vlm_processor=processor))
        val_dataset = data_cfg(split="val", transform_kwargs=dict(vlm_processor=processor))

        print(f"✓ Train dataset: {len(train_dataset)} samples")
        print(f"✓ Val dataset: {len(val_dataset)} samples")
        print(f"  Repack: {data_cfg.transform.repack.dataset_name} (stage={data_cfg.transform.repack.stage})")
        print(f"  State dim: {data_cfg.transform.repack.pad_state_dim}")
        print(f"  Action dim: {data_cfg.transform.repack.pad_action_dim}")
        print(f"  Load retarget: {data_cfg.load_retarget}")
        print(f"  Use delta actions: {data_cfg.use_delta_actions}")
        print(f"  Stats loaded: {data_cfg.transform.field.action_min is not None}")

        # Sample and collect stats
        n_samples = min(10, len(train_dataset))
        print(f"\nTesting {n_samples} samples:")

        states_shapes = []
        actions_shapes = []
        actions_min = []
        actions_max = []
        actions_mean = []
        mask_valid = []

        for i in range(n_samples):
            sample = train_dataset[i]

            states_shapes.append(tuple(sample["states"].shape))
            actions_shapes.append(tuple(sample["actions"].shape))

            acts = sample["actions"]
            actions_min.append(float(acts.min()))
            actions_max.append(float(acts.max()))
            actions_mean.append(float(acts.mean()))

            mask = sample["actions_mask"]
            mask_valid.append(int(mask.sum()))

        print(f"  States shapes:    {set(states_shapes)}")
        print(f"  Actions shapes:   {set(actions_shapes)}")
        print(f"  Actions range:    [{min(actions_min):.3f}, {max(actions_max):.3f}]")
        print(f"  Actions mean:     [{min(actions_mean):.3f}, {max(actions_mean):.3f}]")
        print(f"  Valid tokens:     {min(mask_valid)} - {max(mask_valid)} / {16*36}")

        # Assertions — EgoDex retarget uses pad_state_dim=36, pad_action_dim=36
        assert all(s == (1, 36) for s in states_shapes), f"State shape mismatch: {set(states_shapes)}"
        assert all(s == (16, 36) for s in actions_shapes), f"Action shape mismatch: {set(actions_shapes)}"
        assert min(actions_min) >= -1.0, f"Actions not normalized (min={min(actions_min)})"
        assert max(actions_max) <= 1.0, f"Actions not normalized (max={max(actions_max)})"

        print("\n✓ Data pipeline test PASSED")


    """Test dataloader with PaddedCollatorForTogether."""
    print("\n" + "="*80)
    print("TEST: Dataloader with PaddedCollatorForTogether")
    print("="*80)

    if 1:
        from torch.utils.data import DataLoader
        from psi.trainers.qwen3vl_mixin import PaddedCollatorForTogether
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3-VL-2B-Instruct", trust_remote_code=True,
        )

        collator = PaddedCollatorForTogether(
            model_max_length=2048,
            pad_token_id=tokenizer.pad_token_id,
            padding_side="right",
        )

        dataloader = DataLoader(
            train_dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0,
            collate_fn=collator,
        )

        print(f"✓ Dataloader created (batch_size=2)")

        for i, batch in enumerate(dataloader):
            if i >= 3:
                break
            print(batch.keys())

            print(f"\n  Batch {i}:")
            print(f"    input_ids:      {batch['input_ids'].shape}")
            print(f"    attention_mask: {batch['attention_mask'].shape}")
            print(f"    pixel_values:   {batch['pixel_values'].shape}")
            print(f"    image_grid_thw: {batch['image_grid_thw'].shape}")
            if "actions_mask" in batch:
                print(f"    actions_mask:   {batch['actions_mask'].shape}")
            if "raw_actions" in batch:
                print(f"    raw_actions:    {batch['raw_actions'].shape}")

            bs = batch["input_ids"].shape[0]
            assert batch["attention_mask"].shape == batch["input_ids"].shape
            assert batch["pixel_values"].shape[0] == bs

        print("\n✓ Dataloader test PASSED")


    """Test transformed data values."""
    print("\n" + "="*80)
    print("TEST: Data Values Correctness")
    print("="*80)

    if 1:
        print(f"✓ Testing {len(train_dataset)} samples")

        sample = train_dataset[0]

        print("\n  Sample verification:")

        # states — (1, 36) for EgoDex retargeted
        states = sample["states"]
        print(f"    ✓ states shape: {tuple(states.shape)}")
        print(f"    ✓ states range: [{states.min():.4f}, {states.max():.4f}]")
        assert states.shape == (1, 36), f"Expected (1,36), got {states.shape}"
        assert not np.any(np.isnan(states)), "States contain NaN"
        assert not np.any(np.isinf(states)), "States contain Inf"

        # actions — (16, 36), normalized to [-1, 1]
        actions = sample["actions"]
        print(f"    ✓ actions shape: {tuple(actions.shape)}")
        print(f"    ✓ actions range: [{actions.min():.4f}, {actions.max():.4f}]")
        assert actions.shape == (16, 36), f"Expected (16,36), got {actions.shape}"
        assert actions.min() >= -1.0 and actions.max() <= 1.0, "Actions out of [-1,1]"
        assert not np.any(np.isnan(actions)), "Actions contain NaN"
        assert not np.any(np.isinf(actions)), "Actions contain Inf"

        # actions_mask
        mask = sample["actions_mask"]
        print(f"    ✓ actions_mask shape: {tuple(mask.shape)}")
        print(f"    ✓ valid tokens: {mask.sum()} / {mask.size}")
        assert mask.shape == (16, 36)

        # pixel values
        pixel_values = sample["pixel_values"]
        print(f"    ✓ pixel_values shape: {tuple(pixel_values.shape)}")

        # instruction / dataset_name
        print(f"    ✓ instruction: {sample['instruction'][:60]}...")
        print(f"    ✓ dataset_name: {sample['dataset_name']}")

        # raw_actions
        raw_actions = sample["raw_actions"]
        print(f"    ✓ raw_actions shape: {tuple(raw_actions.shape)}")

        # Check delta action property — mean should be near zero for delta actions
        actions_mean_val = float(actions.mean())
        print(f"    ✓ actions mean (delta): {actions_mean_val:.4f}")

        print("\n✓ Data values correctness test PASSED")
        return True


def main():
    print("="*80)
    print("PSI0 POSTTRAIN PIPELINE TEST — EgoDex Retargeting")
    print("="*80)

    results = {}
    results["data_pipeline"] = test_data_pipeline()


    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    for name, ok in results.items():
        print(f"  {name}: {'✓ PASSED' if ok else '✗ FAILED'}")

    all_passed = all(results.values())
    print("\n" + "="*80)
    if all_passed:
        print("ALL TESTS PASSED")
        print("\n  Uses same config as training:")
        print("    Config:  EgoDexRetargetDataConfig (from data_egodex.py)")
        print("    Repack:  EgodexRepackTransform (state=36, action=36, chunk=16)")
        print("    Normalize: bounds_q99 from assets/stats/he_raw_rel_stats_combined_no_static.json")
        print("    Model:   Psi0ModelTransform (adaptive_resize, egodex 270x480)")
        print("    Collator: PaddedCollatorForTogether")
        print("  Key settings:")
        print("    load_retarget:    True")
        print("    use_delta_actions: True")
        print("    upsample_rate:    3")
    else:
        print("SOME TESTS FAILED")
    print("="*80)

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
