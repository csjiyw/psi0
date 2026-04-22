from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

dataset_path = "/root/Psi0/data/g1_v21/245699c6916d441b996a3865b13a9cb9"
dataset = LeRobotDataset(
    repo_id="245699c6916d441b996a3865b13a9cb9",
    root=dataset_path)
stats = dataset.meta.stats

print(stats.keys()) # 有哪些字段
print(stats["action"].keys()) # 比如 mean/std/min/max…
print(stats["action"]["mean"])
print(stats["observation.state"]["std"]) #write code to test