#!/bin/bash

set -e

export HF_HUB_OFFLINE=1 
export HF_HOME=/huggingface/huggingface

export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

NNODES=1
NPROC_PER_NODE=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

args="posttrain_lerobot_psi0_config \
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
--train.warmup_steps=1000 \
--train.checkpointing_steps=100 \
--train.validation_steps=1000 \
--train.val_num_batches=20 \
--train.max_grad_norm=1.0 \
--train.lr_scheduler_type=constant \
--log.report_to=wandb \
--data.root-dir=/root/pink/ddd/output_g1_v21 \
--data.train-repo-ids=245699c6916d441b996a3865b13a9cb9,cc9e6f7a8c484a1f98d373295b844124 \
--data.transform.repack.action-chunk-size=16 \
--data.transform.repack.use-delta-actions \
--data.transform.repack.pad-action-dim=22 \
--data.transform.repack.pad-state-dim=27 \
--data.transform.field.action_norm_type=bounds_q99 \
--data.transform.field.no-normalize-state \
--data.transform.field.pad-action-dim=22 \
--data.transform.field.pad-state-dim=27 \
--data.transform.model.resize.size 240 320 \
--data.transform.model.center_crop.size 240 320 \
--data.transform.model.no-img-aug \
--model.model_name_or_path=/huggingface/huggingface/data/psi0_data/cache/checkpoints/psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k \
--model.noise-scheduler=flow \
--model.n_conditions=0 \
--model.action-chunk-size=16 \
--model.action-dim=22 \
--model.action-exec-horizon=16 \
--model.observation-horizon=1 \
--model.odim=27 \
--model.view_feature_dim=2048 \
--model.no-tune-vlm \
--model.no-use_film \
--model.no-combined_temb
"

torchrun --nproc_per_node=$NPROC_PER_NODE --master_port=29500 scripts/train.py \
    ${args}