#!/usr/bin/env python3
"""
测试脚本：直接读取 LeRobot v21 格式数据

用法:
    python scripts/test_lerobot_g1.py
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import json
import torch
import numpy as np
from tqdm import tqdm
import lerobot.common.datasets
from lerobot.common.datasets.lerobot_dataset import (
    LeRobotDataset,
    MultiLeRobotDataset,
    LeRobotDatasetMetadata,
)

def test_single_dataset(dataset_path: Path):
    """测试单个 LeRobot v21 数据集"""
    print("\n" + "="*60)
    print(f"测试单个数据集：{dataset_path.name}")
    print("="*60)
    
    
    # 加载元数据
    meta = LeRobotDatasetMetadata(dataset_path.name, str(dataset_path))
    print(f"✓ 元数据加载成功")
    print(f"  - FPS: {meta.fps}")
    # print(f"  - 总 episode 数：{meta.num_episodes}")
    # print(f"  - 总帧数：{meta.num_frames}")
    print(f"  - 特征: {list(meta.features.keys())[:5]}...")

    chunk_size = 16
    
    # 创建数据集
    dataset = LeRobotDataset(
        repo_id=dataset_path.name,
        root=str(dataset_path),
        delta_timestamps={"action": [1.0 / meta.fps * (i + 1) for i in range(chunk_size)]},  # ✅ 这是字典
        image_transforms=None,
    )
    print(f"✓ 数据集加载成功")
    print(f"  - 数据集长度：{len(dataset)}")
    
    # 测试读取一个样本
    print("\n测试读取样本...")
    sample = dataset[0]
    
    print(f"✓ 样本读取成功")
    print(f"  样本键: {list(sample.keys())}")
    
    # 打印每个键的形状
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"    {key}: shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, np.ndarray):
            print(f"    {key}: shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, str):
            print(f"    {key}: {type(value)} = {str(value)[:50]}")
        else:
            print(f"    {key}: {type(value)}")
    
    # 特别检查视频和动作
    if "observation.images" in sample:
        print(f"\n  📹 视频数据:")
        for cam_name, img_tensor in sample["observation.images"].items():
            print(f"    - {cam_name}: shape={img_tensor.shape}")
    
    if "action" in sample:
        print(f"\n  🎯 动作数据:")
        print(f"    - action: shape={sample['action'].shape}")
        print(f"    - action dim: {sample['action'].shape[-1]}")
    
    if "states" in sample:
        print(f"\n  📊 状态数据:")
        print(f"    - states: shape={sample['states'].shape}")
    
    return True
        
  


def test_multi_dataset(datasets_root: Path, dataset_names: list):
    """测试多个 LeRobot v21 数据集"""
    print("\n" + "="*60)
    print(f"测试多数据集：{len(dataset_names)} 个数据集")
    print("="*60)

    chunk_size = 16
    delta_timestamps = {
        "action": [1.0 / 30 * (i + 1) for i in range(chunk_size)],  # ✅ 这是字典
    }
    
   
    # 创建多数据集加载器
    dataset = MultiLeRobotDataset(
        repo_ids=dataset_names,
        root=str(datasets_root),
        delta_timestamps=delta_timestamps,  # 假设 30fps, 16 帧 chunk
        image_transforms=None,
    )
    print(f"✓ 多数据集加载成功")
    # print(f"  - 数据集名称：{dataset.dataset_names}")
    print(f"  - 总长度：{len(dataset)}")
    # print(f"  - 总 episode 数：{dataset.num_episodes}")
    # print(f"  - 总帧数：{dataset.num_frames}")

    # 测试读取一个样本
    print("\n测试读取样本...")
    sample = dataset[0]
    
    print(f"✓ 样本读取成功")
    print(f"  样本键: {list(sample.keys())}")
    
    # 打印每个键的形状
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"    {key}: shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, np.ndarray):
            print(f"    {key}: shape={value.shape}, dtype={value.dtype}")
        elif isinstance(value, str):
            print(f"    {key}: {type(value)} = {str(value)[:50]}")
        else:
            print(f"    {key}: {type(value)}")
    
    # 特别检查视频和动作
    if "observation.images" in sample:
        print(f"\n  📹 视频数据:")
        for cam_name, img_tensor in sample["observation.images"].items():
            print(f"    - {cam_name}: shape={img_tensor.shape}")
    
    if "action" in sample:
        print(f"\n  🎯 动作数据:")
        print(f"    - action: shape={sample['action'].shape}")
        print(f"    - action dim: {sample['action'].shape[-1]}")
    
    if "states" in sample:
        print(f"\n  📊 状态数据:")
        print(f"    - states: shape={sample['states'].shape}")
    
    # 测试读取多个样本
    print("\n测试读取多个样本...")
    for i in tqdm(range(min(10, len(dataset))), desc="读取样本"):
        sample = dataset[i]
        
        # 检查关键数据
        assert "action" in sample, f"样本 {i} 缺少 action"
        assert sample["action"].shape[-1] > 0, f"样本 {i} 动作维度为 0"
        
        # 检查视频
        if "observation.images" in sample:
            for cam_name in sample["observation.images"]:
                img = sample["observation.images"][cam_name]
                assert img is not None, f"样本 {i} 相机 {cam_name} 视频为 None"
                assert img.numel() > 0, f"样本 {i} 相机 {cam_name} 视频为空"
    
    print(f"✓ 成功读取 10 个样本")
    
    # 打印统计信息
    # print("\n数据集统计:")
    # for name in dataset.dataset_names:
    #     idx = dataset.dataset_names.index(name)
    #     print(f"  - {name}: {dataset.dataset_lengths[idx]} 帧")
    
    return True
        



def main():
    # 配置你的数据路径
    DATASETS_ROOT = Path("/root/pink/ddd/output_g1_v21")
    DATASET_NAMES = [
        "245699c6916d441b996a3865b13a9cb9",
        "cc9e6f7a8c484a1f98d373295b844124",
    ]
    
    print("="*60)
    print("LeRobot v21 格式数据测试")
    print("="*60)
    print(f"数据根目录：{DATASETS_ROOT}")
    print(f"数据集：{DATASET_NAMES}")
    
    # 检查路径是否存在
    if not DATASETS_ROOT.exists():
        print(f"✗ 错误：数据根目录不存在：{DATASETS_ROOT}")
        return
    
    # 测试单个数据集
    print("\n【测试 1】单个数据集")
    single_success = False
    for name in DATASET_NAMES:
        dataset_path = DATASETS_ROOT / name
        if dataset_path.exists():
            if test_single_dataset(dataset_path):
                single_success = True
        else:
            print(f"⚠ 跳过：{dataset_path} 不存在")
    
    # 测试多数据集
    print("\n【测试 2】多数据集")
    multi_success = test_multi_dataset(DATASETS_ROOT, DATASET_NAMES)
    
    # 总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    print(f"单个数据集测试：{'✓ 成功' if single_success else '✗ 失败'}")
    print(f"多数据集测试：{'✓ 成功' if multi_success else '✗ 失败'}")
    
    if single_success and multi_success:
        print("\n🎉 所有测试通过！你的 LeRobot v21 数据可以正常读取。")
    else:
        print("\n⚠ 部分测试失败，请检查错误信息。")


if __name__ == "__main__":
    main()