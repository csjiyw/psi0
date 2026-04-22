#!/usr/bin/env python3
"""
Compare camera/image data between G1 LeRobot and EgoDex Retargeting datasets.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import torch


def analyze_g1_lerobot_images():
    """Analyze raw camera images from G1 LeRobot dataset"""
    print("\n" + "="*80)
    print("G1 LeRobot Camera Data Analysis")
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

        # Analyze images from each camera (via raw wrapper)
        n_samples = min(50, len(dataset))
        print(f"\nAnalyzing {n_samples} samples from raw LeRobot wrapper...")

        # Per-camera stats
        cam_stats = {
            "head": {"shapes": [], "brightness": [], "std": [], "size_mb": []},
            "hand_left": {"shapes": [], "brightness": [], "std": [], "size_mb": []},
            "hand_right": {"shapes": [], "brightness": [], "std": [], "size_mb": []},
        }

        for i in range(n_samples):
            raw = lerobot_wrapper[i]

            for cam_key in ["observation.images.head", "observation.images.hand_left", "observation.images.hand_right"]:
                if cam_key not in raw:
                    continue
                cam_name = cam_key.split(".")[-1]
                img_tensor = raw[cam_key]

                if isinstance(img_tensor, torch.Tensor):
                    img_arr = img_tensor.cpu().numpy()
                    if img_arr.shape[0] == 3:  # C,H,W -> H,W,C
                        img_arr = np.transpose(img_arr, (1, 2, 0))
                    if img_tensor.max() <= 1.0:
                        img_arr = (img_arr * 255).astype(np.uint8)
                    else:
                        img_arr = img_arr.astype(np.uint8)

                    cam_stats[cam_name]["shapes"].append(tuple(img_arr.shape))
                    cam_stats[cam_name]["brightness"].append(float(img_arr.mean()))
                    cam_stats[cam_name]["std"].append(float(img_arr.std()))
                    cam_stats[cam_name]["size_mb"].append(img_arr.nbytes / (1024 * 1024))

        # Print results
        for cam_name, stats in cam_stats.items():
            if stats["shapes"]:
                print(f"\n  {cam_name}:")
                shapes = set(stats["shapes"])
                print(f"    Shape: {shapes}")
                print(f"    Size: {stats['size_mb'][0]:.3f} MB")
                print(f"    Brightness: {np.mean(stats['brightness']):.1f} ± {np.std(stats['brightness']):.1f}")
                print(f"    Std: {np.mean(stats['std']):.1f} ± {np.std(stats['std']):.1f}")

        return True

    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def analyze_egodex_images():
    """Analyze raw camera images from EgoDex Retargeting dataset"""
    print("\n" + "="*80)
    print("EgoDex Retargeting Camera Data Analysis")
    print("="*80)

    try:
        from psi.config.transform import EgodexRepackTransform, G1Psi0ModelTransform
        from psi.data.egodex.egodex_dataset import EgoDexDataset

        egodex_dataset = EgoDexDataset(
            data_root=Path("/huggingface/huggingface/data/psi0_data/egodex"),
            upsample_rate=3,
            val=False,
            chunk_size=16,
            img_history_size=1,
            use_delta_actions=True,
            load_retarget=True,
        )

        print(f"✓ EgoDexDataset: {len(egodex_dataset)} samples")

        # Create repack transform (includes image conversion)
        repack = EgodexRepackTransform(
            action_chunk_size=16,
            pad_action_dim=36,
            pad_state_dim=36,
            use_delta_actions=True,
            stage="postpre",
        )
        model = G1Psi0ModelTransform(img_aug=False)

        n_samples = min(50, len(egodex_dataset))
        print(f"\nAnalyzing {n_samples} samples through repack transform...")

        stats = {"shapes": [], "brightness": [], "std": [], "size_mb": []}

        for i in range(n_samples):
            raw = egodex_dataset[i]
            transformed = repack(raw)
            transformed = model(transformed)

            for pil_img in transformed["observations"]:
                img_arr = np.array(pil_img)
                stats["shapes"].append(tuple(img_arr.shape))
                stats["brightness"].append(float(img_arr.mean()))
                stats["std"].append(float(img_arr.std()))
                stats["size_mb"].append(img_arr.nbytes / (1024 * 1024))

        if stats["shapes"]:
            print(f"\n  egocentric:")
            shapes = set(stats["shapes"])
            print(f"    Shape: {shapes}")
            print(f"    Size: {stats['size_mb'][0]:.3f} MB")
            print(f"    Brightness: {np.mean(stats['brightness']):.1f} ± {np.std(stats['brightness']):.1f}")
            print(f"    Std: {np.mean(stats['std']):.1f} ± {np.std(stats['std']):.1f}")

        return True

    except Exception as e:
        print(f"\n✗ FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*80)
    print("G1 LeRobot vs EgoDex Retargeting Camera Comparison")
    print("="*80)

    g1_ok = analyze_g1_lerobot_images()
    egodex_ok = analyze_egodex_images()

    print("\n" + "="*80)
    print("CAMERA COMPARISON SUMMARY")
    print("="*80)
    print("""
  | Feature         | G1 LeRobot              | EgoDex Retargeting         |
  |-----------------|-------------------------|----------------------------|
  | Cameras         | 3 (head + 2 hands)      | 1 (egocentric)             |
  | Resolution      | 480×640×3               | 1080×1920×3                |
  | Viewpoint       | Third-person            | First-person (egocentric)  |
  | Pixel count     | 921,600                 | 6,220,800 (6.75× larger)   |

  Key differences:
    1. G1: 3 cameras give multi-view context (head + hand detail)
    2. EgoDex: 1 egocentric camera provides body-anchored view
    3. EgoDex images are 6.75× larger in pixel count
    4. Different viewpoints require different model preprocessing
""")
    print("="*80)
    print(f"G1 LeRobot: {'✓ PASSED' if g1_ok else '✗ FAILED'}")
    print(f"EgoDex Retargeting: {'✓ PASSED' if egodex_ok else '✗ FAILED'}")
    print("="*80)


if __name__ == "__main__":
    main()
