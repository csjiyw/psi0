#!/bin/bash

set -e


export WANDB_API_BASE=http://120.48.56.54:58280/api
export WANDB_BASE_URL=http://120.48.56.54:58280
export WANDB_MODE=online
export WANDB_ENTITY=bigmodel
export WANDB_PROJECT="psi0-batch64-post"
export WANDB_API_KEY=local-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
export WANDB_DISABLE_ARTIFACT=true

export HF_HUB_OFFLINE=1
export HF_HOME=/huggingface/huggingface

export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

NNODES=1
NPROC_PER_NODE=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

args="posttrain_egodex_a2d_2_psi0_config \
--seed=292285 \
--exp=posttrain \
--timestamp=$(date +"%y%m%d%H%M") \
--train.name=posttrain \
--train.data_parallel=ddp \
--train.mixed_precision=bf16 \
--train.train_batch_size=64 \
--train.resume_from_checkpoint=latest \
--train.max_checkpoints_to_keep=5 \
--train.gradient_accumulation_steps=1 \
--train.learning_rate=1e-4 \
--train.max_training_steps=1000000 \
--train.warmup_ratio=None \
--train.warmup_steps=500 \
--train.checkpointing_steps=100 \
--train.validation_steps=1000 \
--train.val_num_batches=20 \
--train.max_grad_norm=1.0 \
--train.lr_scheduler_type=constant \
--train.lr_scheduler_kwargs.betas 0.9 0.999 \
--train.lr_scheduler_kwargs.weight_decay=0.0 \
--train.lr_scheduler_kwargs.eps=1e-8 \
--log.report_to=wandb \
--log.log_freq=100 \
--data.root-dir=/huggingface/huggingface/data/psi0_data/egodex \
--data.retarget-data-root=/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d_2 \
--data.upsample-rate=1 \
--data.chunk-size=16 \
--data.use-delta-actions \
--data.load-retarget \
--data.transform.repack.dataset_name=a2d_egodex_2 \
--data.transform.repack.pad-action-dim=22 \
--data.transform.repack.pad-state-dim=20 \
--data.transform.field.stat-path=/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d_2_lerobot/meta/stats.json \
--data.transform.field.no-normalize-state \
--data.transform.field.pad-action-dim=22 \
--data.transform.field.use_norm_mask \
--data.transform.field.action_norm_masks True True True True True True True True True True True True True True True True False False True True False False \
--data.transform.model.resize.size 270 480 \
--data.transform.model.no-img-aug \
--model.model_name_or_path=/huggingface/huggingface/data/psi0_data/cache/checkpoints/psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k \
--model.noise-scheduler=flow \
--model.n_conditions=0 \
--model.action-chunk-size=16 \
--model.action-dim=22 \
--model.action-exec-horizon=16 \
--model.observation-horizon=1 \
--model.odim=20 \
--model.view_feature_dim=2048 \
--model.no-tune-vlm \
--model.no-use_film \
--model.no-combined_temb
"

torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=29501 scripts/train.py \
    ${args}
