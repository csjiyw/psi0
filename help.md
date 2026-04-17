# 临时笔记整理

## 1. Hugging Face / 数据下载

### 1.1 Xperience 数据集
```bash
HF_ENDPOINT=https://hf-mirror.com HF_HOME=/mnt/cfs/datasets/huggingface hf download ropedia-ai/xperience-10m --repo-type dataset

HF_ENDPOINT=https://hf-mirror.com HF_HOME=/mnt/cfs/datasets/huggingface hf download ropedia-ai/xperience-10m-sample --repo-type dataset
````

### 1.2 PSI 模型

仓库：

* `USC-PSI-Lab/psi-model`

相关 checkpoint：

* `psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k`
* `psi0/postpre.1by1.pad36.2601131206.ckpt.he30k`
* `psi0/pre.fast.egodex.2512241941.ckpt200k`

下载示例：

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HOME=/huggingface/huggingface \
hf download USC-PSI-Lab/psi-model \
  --repo-type model \
  --local-dir checkpoints \
  --include "psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k/*"
```

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HOME=/huggingface/huggingface \
hf download USC-PSI-Lab/psi-model \
  --repo-type model \
  --local-dir checkpoints \
  --include "psi0/pre.fast.egodex.2512241941.ckpt200k/*"
```

同时下载两个 checkpoint：

```bash
hf download USC-PSI-Lab/psi-model \
  --include "psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k/*" \
  --include "psi0/postpre.1by1.pad36.2601131206.ckpt.he30k/*" \
  --local-dir /root/Psi0/cache/checkpoints
```

> 备注：原文中有一条把 `USC-PSI-Lab/psi-model` 写成 `--repo-type dataset`，大概率是笔误；同一批内容里其余命令均为 `--repo-type model`。

---

### 1.3 Humanoid Everyday 数据集

仓库：

* `USC-PSI-Lab/humanoid-everyday`

下载：

```bash
HF_ENDPOINT=https://hf-mirror.com hf download USC-PSI-Lab/humanoid-everyday --local-dir humanoid_everyday --repo-type dataset
```

### 1.4 Qwen3-VL

```bash
HF_HUB_OFFLINE=1
HF_ENDPOINT=https://hf-mirror.com HF_HOME=/huggingface/huggingface python scripts/predownload_qwen3vl.py
```

```bash
HF_ENDPOINT=https://hf-mirror.com HF_HOME=/huggingface/huggingface hf download Qwen/Qwen3-VL-2B-Instruct
```

---

## 2. SSH / 远程连接

### 2.1 生成 SSH Key

```bash
ssh-keygen -t ed25519 -C "615896840@qq.com"
```

### 2.2 SSH 连接

```bash
ssh root@172.16.128.30 -p 38022
```

### 2.3 反向端口转发

```bash
ssh -R 0.0.0.0:17897:127.0.0.1:7897 -p 30022 root@120.48.21.249
```

---

## 3. 数据路径 / 云端路径 / 下载源

### 3.1 本地或远端路径

* `jiyingwei@154.85.44.128/mnt/cfs/datasets/egodex/part1.zip`

### 3.2 Rclone 路径

* `huawei-cloud:openloong-apps-prod-private/data-collector-svc`
* `baidu:openloong-bj-model/jiyingwei`

列目录：

```bash
./rclone lsf huawei-cloud:openloong-apps-prod-private
./rclone lsf baidu:openloong-bj-model/jiyingwei
```

### 3.3 EgoDex Apple 下载

```bash
curl -L -C - \
  https://ml-site.cdn-apple.com/datasets/egodex/part1.zip \
  -o part1.zip
```

---

## 4. 数据转换 / 训练任务

### 4.1 任务名

```bash
Hold_lunch_bag_with_both_hands_and_squat_to_put_on_the_coffee_table
```

或：

```bash
export task=Hold_lunch_bag_with_both_hands_and_squat_to_put_on_the_coffee_table
```

### 4.2 raw_to_lerobot

```bash
python scripts/data/raw_to_lerobot.py \
  --data-root=/root/Psi0/data/real_teleop_g1/g1_real_raw \
  --work-dir=/root/Psi0/data/real \
  --repo-id=psi0-real-g1 \
  --robot-type=g1 \
  --task=$task
```

### 4.3 Finetune

```bash
scripts/train/psi0/finetune-real-psi0.sh $task
```

### 4.4 预训练

```bash
bash scripts/train/psi0/pretrain-egodex-psi0-fast.sh 2>&1 | tee train.log
```

### 4.5 Finetune benchmark 记录

* `rtx4090 Traing steps: 1% | 491/40000 [01:59<1:22:29, 7.98it/s, ...]`

---

## 5. 环境配置

### 5.1 Conda / UV

```bash
conda activate psi0
```

```bash
export UV_PROJECT_ENVIRONMENT="$CONDA_PREFIX"
GIT_LFS_SKIP_SMUDGE=1 uv sync --all-groups --index-strategy unsafe-best-match --active
```

### 5.2 动态库

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
```

---

## 6. LeRobot 兼容修复

安装旧版 lerobot：

```bash
uv pip install git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5
```

修复：
文件路径：

* `/root/miniforge3/envs/psi0/lib/python3.10/site-packages/datasets/features/__init__.py`

修改内容：

```python
__all__ = [
    "Audio",
    "Array2D",
    "Array3D",
    "Array4D",
    "Array5D",
    "ClassLabel",
    "Features",
    "LargeList",
    "Sequence",
    "Value",
    "Image",
    "Translation",
    "TranslationVariableLanguages",
    "Video",
    "Pdf",
    "_FEATURE_TYPES",  # Add this to __all__
]

from .audio import Audio
from .features import Array2D, Array3D, Array4D, Array5D, ClassLabel, Features, LargeList, Sequence, Value, _FEATURE_TYPES
from .image import Image
from .pdf import Pdf
from .translation import Translation, TranslationVariableLanguages
from .video import Video

_FEATURE_TYPES['List'] = Sequence
```

---

## 7. 解压 / 文件处理

进入目录：

```bash
cd /huggingface/huggingface/data/rclone-v1.68.2-linux-amd64/data
```

解压：

```bash
7z x extra.zip -oegodex
```

```bash
7z x data -oegodex_k
```

> 备注：`7z x data -oegodex_k` 里的 `data` 可能是文件名，也可能记录不完整，保留原样。

---

## 8. 软链接

```bash
ln -s /huggingface/huggingface/data/psi0_data/cache/checkpoints/ checkpoints
```

```bash
mkdir data
ln -s /huggingface/huggingface/data/rclone-v1.68.2-linux-amd64/egodex/ egodex
```

---

## 9. CUDA / P2P 测试

```bash
python -c "
import torch
torch.cuda.set_device(0)
torch.cuda.set_device(1)
print('P2P access:', torch.cuda.can_device_access_peer(0, 1))
"
```

---

## 10. Pip / 镜像源

百度源：

* `https://mirror.baidu.com/pypi/simple/`



---

## 11. 关键词 / 零散记录

* `psi0`

