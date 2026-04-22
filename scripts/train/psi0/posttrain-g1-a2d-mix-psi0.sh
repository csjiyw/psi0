#!/bin/bash

set -e

export HF_HUB_OFFLINE=1 
export HF_HOME=/huggingface/huggingface

export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

NNODES=1
NPROC_PER_NODE=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

args="posttrain_g1_a2d_mix_psi0_config \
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
--data.root-dir=/root/Psi0/data/g1_v21 \
--data.train-repo-ids 245699c6916d441b996a3865b13a9cb9 \
--data.egodex-a2d.root-dir=/huggingface/huggingface/data/psi0_data/egodex \
--data.egodex-a2d.retarget-root-dir=/huggingface/huggingface/data/psi0_data/egodex_retargeted_a2d \
--data.egodex-a2d.ratio=0.5 \
--data.egodex-a2d.upsample-rate=3 \
--data.sampler=token_mixture \
--data.tokens_per_device=8640 \
--data.transform.repack.action-chunk-size=16 \
--data.transform.repack.use-delta-actions \
--data.transform.repack.pad-action-dim=22 \
--data.transform.repack.pad-state-dim=20 \
--data.transform.repack.stage=posttrain \
--data.transform.field.action_norm_type=bounds_q99 \
--data.transform.field.no-normalize-state \
--data.transform.field.pad-action-dim=22 \
--data.transform.field.pad-state-dim=20 \
--data.transform.model.adaptive-resize \
--data.transform.model.img-sizes.g1_a2d_g1 480 640 \
--data.transform.model.img-sizes.g1_a2d_a2d 270 480 \
--data.transform.model.no-img-aug \
--model.model_name_or_path=/hfm/cache/checkpoints/psi0/pre.fast.1by1.2601091803.ckpt.ego200k.he30k \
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
