#!/usr/bin/env python3
"""
Psi0 posttrain pipeline test for EgoDex Retargeting data.

Tests the full transform chain via EgoDexA2DRetargetDataConfig:
  1. Dataset construction & sampling
  2. Dataloader with PaddedCollatorForTogether
  3. Transformed data value correctness (shapes, ranges, no NaN/Inf)
"""


import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = "/huggingface/huggingface"

import json
import sys
from pathlib import Path
from typing import Any

import psi.config.transform as pt

import torch
import numpy as np

from pydantic import model_validator
from typing import Optional
from psi.config.config import DataConfig



def test_data_pipeline():
    from psi.config.transform import DataTransform
    from psi.config import transform as pt
    from transformers import AutoProcessor
    from torch.utils.data import DataLoader
    from psi.trainers.qwen3vl_mixin import PaddedCollatorForTogether
    from psi.config.data_egodex_a2d_2 import EgoDexA2DRetargetDataConfig
    from transformers import AutoTokenizer
    from psi.config.augmentation import ResizeImage

    print("\n" + "="*80)
    print("TEST: Complete Data Pipeline (via EgoDexRetargetDataConfig)")
    print("="*80)

    egodex_root = "/huggingface/huggingface/data/psi0_data/egodex"
    stats_path = "/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d_2_lerobot/meta/stats.json"

    data_cfg = EgoDexA2DRetargetDataConfig(
        root_dir=egodex_root,
        retarget_data_root="/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d_2",
        upsample_rate=1,
        chunk_size=16,
        use_delta_actions=True,
        load_retarget=True,
        data_downsample=10000,
        transform=DataTransform(
            repack=pt.A2DEgoDexRepackTransform(
                dataset_name="a2d_egodex_2",
                # action_chunk_size=16, 
                # use_delta_actions=True,
                pad_action_dim=22,
                # pad_state_dim=20,
            ),
            field=pt.ActionStateTransform(
                stat_path=stats_path,
                # action_norm_type="bounds",
                use_norm_mask=True,
                pad_action_dim=22,
                action_norm_masks=[True]*16+ [False]*2+ [True]*2 + [False]*2

            ),
            model=pt.Psi0ModelTransform(
                img_aug=False,
                resize= ResizeImage(size=(270, 480)),
            ),
        ),
    )

    model_name = getattr(data_cfg, "model_name_or_path", None) or "Qwen/Qwen3-VL-2B-Instruct"
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    train_dataset = data_cfg(split="train",
                              transform_kwargs=dict(vlm_processor=processor)
                              )
    val_dataset = data_cfg(split="val",
                            transform_kwargs=dict(vlm_processor=processor)
                            )

    print(f"✓ Train: {len(train_dataset)} samples | Val: {len(val_dataset)} samples")
    print(f"  Repack: {data_cfg.transform.repack.dataset_name} | "
          f"State dim: {data_cfg.transform.repack.pad_state_dim} | "
          f"Action dim: {data_cfg.transform.repack.pad_action_dim}")

    # --- sample stats ---
    n_samples = min(10, len(train_dataset))
    print(f"\nSampling {n_samples} samples:")

    states_shapes, actions_shapes, pixel_shapes = [], [], []
    actions_min, actions_max, actions_mean, mask_valid = [], [], [], []

    for i in range(2):
        sample = train_dataset[i]
        print(sample.keys())
        states_shapes.append(tuple(sample["states"].shape))
        actions_shapes.append(tuple(sample["raw_actions"].shape))
        pixel_shapes.append(tuple(sample["raw_images"][0].size))
        acts = sample["actions"]
        actions_min.append(float(acts.min()))
        actions_max.append(float(acts.max()))
        actions_mean.append(float(acts.mean()))
        mask_valid.append(int(sample["actions_mask"].sum()))

    print(f"  States shapes:    {set(states_shapes)}")
    print(f"  Actions shapes:   {set(actions_shapes)}")
    print(f"  Pixel shapes:     {set(pixel_shapes)}")
    print(f"  Actions range:    [{min(actions_min):.3f}, {max(actions_max):.3f}]")
    print(f"  Valid tokens:     {min(mask_valid)}–{max(mask_valid)} / {16*36}")
    print("\n✓ Data pipeline test PASSED")

    # --- dataloader ---
    print("\n" + "="*80)
    print("TEST: Dataloader with PaddedCollatorForTogether")
    print("="*80)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-VL-2B-Instruct", trust_remote_code=True)
    collator = PaddedCollatorForTogether(
        model_max_length=2048, pad_token_id=tokenizer.pad_token_id, padding_side="right",
    )
    dataloader = DataLoader(train_dataset, batch_size=2, shuffle=False, num_workers=0, collate_fn=collator)
    print(f"✓ Dataloader created (batch_size=2)")

    for i, batch in enumerate(dataloader):
        if i >= 3:
            break
        bs = batch["input_ids"].shape[0]
        print(f"  Batch {i}: input_ids={batch['input_ids'].shape}, "
              f"pixel_values={batch['pixel_values'].shape}")
        assert batch["attention_mask"].shape == batch["input_ids"].shape
        assert batch["pixel_values"].shape[0] == bs

    print("\n✓ Dataloader test PASSED")

    # --- value correctness ---
    print("\n" + "="*80)
    print("TEST: Data Values Correctness")
    print("="*80)

    sample = train_dataset[0]
    states, actions = sample["states"], sample["actions"]
    mask = sample["actions_mask"]

    print(f"  states:  {tuple(states.shape)}  [{states.min():.4f}, {states.max():.4f}]")
    print(f"  actions: {tuple(actions.shape)}  [{actions.min():.4f}, {actions.max():.4f}]")
    print(f"  mask:    {mask.sum()}/{mask.size} valid")
    print(f"  pixel_values: {tuple(sample['pixel_values'].shape)}")
    print(f"  instruction: {sample['instruction'][:60]}...")
    print(f"  raw_actions: {tuple(sample['raw_actions'].shape)}")

    states_np, actions_np = np.asarray(states), np.asarray(actions)
    assert not np.any(np.isnan(states_np)) and not np.any(np.isinf(states_np)), "NaN/Inf in states"
    assert actions_np.min() >= -1.0 and actions_np.max() <= 1.0, "Actions out of [-1,1]"
    assert not np.any(np.isnan(actions_np)) and not np.any(np.isinf(actions_np)), "NaN/Inf in actions"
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

    print("="*80)

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
