#!/usr/bin/env python3
"""
Psi0 posttrain pipeline test for EgoDex Retargeting data.

Tests the full transform chain via EgoDexA2DRetargetDataConfig:
  1. Dataset construction & sampling
  2. Dataloader with PaddedCollatorForTogether
  3. Transformed data value correctness (shapes, ranges, no NaN/Inf)
"""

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


class EgoDexA2DRetargetDataConfig(DataConfig):
    """EgoDex retargeting data config."""
    root_dir: str
    retarget_data_root: str
    upsample_rate: int = 3
    chunk_size: int = 16
    use_delta_actions: bool = True
    load_retarget: bool = True
    data_downsample: Optional[int] = None

    @model_validator(mode="after")
    def load_stats(self):
        if not isinstance(self.transform.field, pt.ActionStateTransform):
            return self
        if self.transform.field.stat_path:
            with open(self.transform.field.stat_path, "r") as f:
                stats = json.load(f)
                self.transform.field.populate_stats(stats)
        return self

    def __call__(self, split: str = "train", transform_kwargs={}, **kwargs) -> Any:
        from psi.data.egodex.egodex_a2d_dataset import EgoDexA2DDataset
        from psi.data.dataset import Dataset as MapStyleDataset

        dataset = EgoDexA2DDataset(
            data_root=self.root_dir,
            retarget_data_root=self.retarget_data_root,
            upsample_rate=self.upsample_rate,
            val=(split != "train"),
            chunk_size=self.chunk_size,
            img_history_size=1,
            use_delta_actions=self.use_delta_actions,
            load_retarget=self.load_retarget,
            data_downsample=self.data_downsample or 1,
        )
        return MapStyleDataset(self, dataset, transform_kwargs=transform_kwargs, **kwargs)


def test_data_pipeline():
    from psi.config.transform import DataTransform
    from psi.config import transform as pt
    from transformers import AutoProcessor
    from torch.utils.data import DataLoader
    from psi.trainers.qwen3vl_mixin import PaddedCollatorForTogether
    from transformers import AutoTokenizer

    print("\n" + "="*80)
    print("TEST: Complete Data Pipeline (via EgoDexRetargetDataConfig)")
    print("="*80)

    egodex_root = "/huggingface/huggingface/data/psi0_data/egodex"
    stats_path = "/root/Psi0/data/a2d_v21/245699c6916d441b996a3865b13a9cb9/meta/stats.json"

    data_cfg = EgoDexA2DRetargetDataConfig(
        root_dir=egodex_root,
        retarget_data_root="/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d_2",
        upsample_rate=3,
        chunk_size=16,
        use_delta_actions=True,
        load_retarget=True,
        data_downsample=10000,
        transform=DataTransform(
            repack=pt.A2DEgoDexRepackTransform(action_chunk_size=16, use_delta_actions=True,
                                               pad_action_dim=22,
                                               pad_state_dim=20,
                                               ),
            field=pt.A2DMixActionStateTransform(
                stat_path=stats_path,
                action_norm_type="bounds_q99",
                use_norm_mask=True,
                action_norm_masks=[True]*16+ [False]*2+ [True]*2 + [False]*2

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

    train_dataset = data_cfg(split="train", transform_kwargs=dict(vlm_processor=processor))
    val_dataset = data_cfg(split="val", transform_kwargs=dict(vlm_processor=processor))

    print(f"✓ Train: {len(train_dataset)} samples | Val: {len(val_dataset)} samples")
    print(f"  Repack: {data_cfg.transform.repack.dataset_name} | "
          f"State dim: {data_cfg.transform.repack.pad_state_dim} | "
          f"Action dim: {data_cfg.transform.repack.pad_action_dim}")

    # --- sample stats ---
    n_samples = min(10, len(train_dataset))
    print(f"\nSampling {n_samples} samples:")

    states_shapes, actions_shapes = [], []
    actions_min, actions_max, actions_mean, mask_valid = [], [], [], []

    for i in range(n_samples):
        sample = train_dataset[i]
        states_shapes.append(tuple(sample["states"].shape))
        actions_shapes.append(tuple(sample["actions"].shape))
        acts = sample["actions"]
        actions_min.append(float(acts.min()))
        actions_max.append(float(acts.max()))
        actions_mean.append(float(acts.mean()))
        mask_valid.append(int(sample["actions_mask"].sum()))

    print(f"  States shapes:    {set(states_shapes)}")
    print(f"  Actions shapes:   {set(actions_shapes)}")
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
