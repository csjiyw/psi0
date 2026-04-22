#!/usr/bin/env python3
"""
Test script to inspect lerobot dataset structure and verify data loading
"""
import os
import sys
import json
import numpy as np
from pathlib import Path

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def inspect_lerobot_dataset():
    """Inspect the structure of lerobot datasets"""
    from psi.data.lerobot.compat import LeRobotDatasetMetadata
    
    root_dir = "/root/pink/ddd/output_g1_v21"
    repo_ids = ["245699c6916d441b996a3865b13a9cb9", "cc9e6f7a8c484a1f98d373295b844124"]
    
    for repo_id in repo_ids:
        print(f"\n{'='*80}")
        print(f"Inspecting dataset: {repo_id}")
        print(f"{'='*80}")
        
        dataset_path = f"{root_dir}/{repo_id}"
        print(f"Dataset path: {dataset_path}")
        print(f"Exists: {os.path.exists(dataset_path)}")
        
        if os.path.exists(dataset_path):
            # List files in the directory
            print(f"\nFiles in dataset directory:")
            for item in os.listdir(dataset_path)[:20]:
                print(f"  - {item}")
            
            # Try to load metadata
            try:
                meta = LeRobotDatasetMetadata(repo_id, dataset_path)
                print(f"\nMetadata loaded successfully")
                print(f"Number of episodes: {meta.num_episodes}")
                print(f"FPS: {meta.fps}")
                
                # Print observation keys
                print(f"\nObservation keys:")
                for key in meta.observation_keys:
                    print(f"  - {key}")
                
                # Print action keys
                print(f"\nAction keys:")
                for key in meta.action_keys:
                    print(f"  - {key}")
                
                # Print state keys if available
                if hasattr(meta, 'state_keys'):
                    print(f"\nState keys:")
                    for key in meta.state_keys:
                        print(f"  - {key}")
                
                # Check stats file
                stat_path = os.path.join(dataset_path, "stats.json")
                if os.path.exists(stat_path):
                    print(f"\nStats file found: {stat_path}")
                    with open(stat_path, 'r') as f:
                        stats = json.load(f)
                    print(f"Stats keys: {list(stats.keys())}")
                    for key, value in stats.items():
                        if isinstance(value, dict):
                            print(f"  {key}:")
                            for k, v in value.items():
                                if isinstance(v, (int, float)):
                                    print(f"    {k}: {v}")
                                elif isinstance(v, list) and len(v) < 10:
                                    print(f"    {k}: {v}")
                                else:
                                    print(f"    {k}: [list of length {len(v)}]")
                else:
                    print(f"\nStats file NOT found at: {stat_path}")
                    
            except Exception as e:
                print(f"Error loading metadata: {e}")
                import traceback
                traceback.print_exc()

if __name__ == "__main__":
    inspect_lerobot_dataset()
