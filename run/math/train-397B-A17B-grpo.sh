#!/bin/bash

# ============================================
# WandB 配置
# ============================================
export WANDB_KEY="2f5b27e9a1ac007a98399b734b9f74f4e886add6"
export WANDB_PROJECT="agentic-rl"
export WANDB_GROUP="qwen3.5-397B-A17B-gspo-math"
export WANDB_BASE_URL="https://api.wandb.ai"

# ============================================
# 业务配置
# ============================================
export TASK_NAME="qwen3.5-397B-A17B-gspo-math"
export HF_CHECKPOINT="/share/fuhongyi/Qwen3.5-397B-A17B/hf_checkpoint"
export REF_LOAD="/share/fuhongyi/Qwen3.5-397B-A17B/ref_load"
export CKPT_PATH="/share/fuhongyi/Qwen3.5-397B-A17B/ckpt_path" 
export PROMPT_DATA="/share/chenyingpeng/krl/orz_math_13k_collection_hard.slime.boxed.jsonl"
export LOG_DIR="/wl_intelligent_ext/agentic-rl-logs"

# ============================================
# 训练超参
# ============================================
export ROLLOUT_BATCH_SIZE=16
export N_SAMPLES_PER_PROMPT=8
export GLOBAL_BATCH_SIZE=128
export ROLLOUT_MAX_RESPONSE_LEN=30720
export MAX_TOKENS_PER_GPU=15360
export NUM_ROLLOUT=3000
export TOTAL_TRAINING_STEPS=1000000
export LOG_PROBS_CHUNK_SIZE=-1  # -1 表示不启用 log-probs 分块计算
export SAVE_INTERVAL=9999        # checkpoint 保存间隔（步）

# ============================================
# 并行策略配置
# ============================================
export TP_SIZE=2                # tensor-model-parallel-size
export CP_SIZE=2                # context-parallel-size
export PP_SIZE=8                # pipeline-model-parallel-size
export EP_SIZE=16               # expert-model-parallel-size
export ETP_SIZE=1               # expert-tensor-parallel-size
export SEQUENCE_PARALLEL=1      # 1 开启 --sequence-parallel，0 关闭

# ============================================
# SGLang 推理引擎并行与 MoE 配置
# ============================================
export ROLLOUT_ENGINE_SIZE=32                  # --rollout-num-gpus-per-engine（每个 sglang 引擎占用的 GPU 数）
export SGLANG_DP_SIZE=4                  # --sglang-dp-size
export SGLANG_EP_SIZE=32                 # --sglang-ep-size
export SGLANG_MOE_A2A_BACKEND=deepep     # --sglang-moe-a2a-backend
export SGLANG_DEEPEP_MODE=auto           # --sglang-deepep-mode
export SGLANG_ENABLE_DP_ATTENTION=1      # 1 开启 --sglang-enable-dp-attention，0 关闭
export SGLANG_ENABLE_DP_LM_HEAD=1        # 1 开启 --sglang-enable-dp-lm-head，0 关闭

# ============================================
# 可选开关（默认关闭，置 1 开启）
# ============================================
# export USE_TIS=1              # 1 开启 --use-tis，0/未设置关闭
# export USE_ROLLOUT_ROUTING_REPLAY=1  # 1 开启 --use-rollout-routing-replay，0/未设置关闭
# export DISABLE_GRPO_STD_NORMALIZATION=1   # 1 开启 --disable-grpo-std-normalization（Dr.GRPO，去掉 std 归一化），0/未设置关闭
# export DISABLE_REWARDS_NORMALIZATION=1    # 1 开启 --disable-rewards-normalization（关闭 reward 组内归一化），0/未设置关闭
export OPTIMIZER_CPU_OFFLOAD=1          # 1 开启 --optimizer-cpu-offload，0/未设置关闭
export OVERLAP_CPU_OPTIMIZER_D2H_H2D=1  # 1 开启 --overlap-cpu-optimizer-d2h-h2d，0/未设置关闭
export USE_PRECISION_AWARE_OPTIMIZER=1  # 1 开启 --use-precision-aware-optimizer，0/未设置关闭

# ============================================
# 启动训练：所有配置通过 export 传递给子脚本
# 训练日志由 runner 内部 tee 到 ${LOG_DIR}，此处仅保留 bootstrap 输出
# ============================================
mkdir -p "${LOG_DIR}"
BOOTSTRAP_LOG="${LOG_DIR}/bootstrap_$(date +%Y%m%d_%H%M%S).log"

nohup bash scripts/math/run-397B-A17B-grpo.sh > "${BOOTSTRAP_LOG}" 2>&1 &

echo "训练任务已在后台启动"
echo "  bootstrap 日志: ${BOOTSTRAP_LOG}"
echo "  训练日志目录:   ${LOG_DIR}"
echo "  WandB:          ${WANDB_PROJECT} / ${WANDB_GROUP}"