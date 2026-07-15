#!/bin/bash

# =============================================================================
# 清理残留进程与环境
# =============================================================================
# 终止可能占用 GPU / Ray 的旧进程，确保干净启动
pkill -9 sglang
sleep 3
ray stop --force || true
pkill -9 ray
pkill -9 python
sleep 3
pkill -9 ray
pkill -9 python

set -euxo pipefail  # 开启调试输出、遇错即停、未定义变量报错

# =============================================================================
# 基础环境变量
# =============================================================================
export PYTHONBUFFERED=16
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY   # 移除代理，避免干扰分布式通信

# WandB 服务地址（默认使用私有化部署，可通过环境变量覆盖）
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.bandw.top}"

# 可见 GPU 设备（默认全部 8 卡）
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

# NVLink 开关（默认关闭，避免某些 NCCL 问题）
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"

# 任务名称，用于标识本次训练运行
export TASK_NAME="${TASK_NAME:-qwen3.5-9B-orzmath-gspo}"

# MPI hostfile 路径（可通过第一个命令行参数或默认路径指定）
MPI_HOST_FILE="${MPI_HOST_FILE:-${1:-/etc/mpi/hostfile}}"

# =============================================================================
# 分布式配置：主节点地址与节点数量
# =============================================================================
MASTER_ADDR="${MASTER_ADDR:-$(hostname -i | awk '{print $1}')}"
if [ -z "${MASTER_ADDR}" ]; then
  echo "MASTER_ADDR is not set."
  exit 1
fi

# 根据 hostfile 确定节点总数（单节点或多节点）
if [ -f "${MPI_HOST_FILE}" ]; then
  NUM_NODES=$(awk 'NF && $1 !~ /^#/ {count++} END {print count + 0}' "${MPI_HOST_FILE}")
  if [ "${NUM_NODES}" -gt 1 ]; then
    echo "Multi-node mode: ${NUM_NODES} nodes, hostfile: ${MPI_HOST_FILE}"
  else
    NUM_NODES=1
    echo "Single-node mode: hostfile has <= 1 node (${MPI_HOST_FILE})"
  fi
else
  NUM_NODES=1
  echo "Single-node mode: hostfile not found (${MPI_HOST_FILE})"
fi

# 检测 NVLink 是否存在，并将结果用于 NCCL 配置
NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

# =============================================================================
# 路径与模型配置（加载模型定义脚本）
# =============================================================================
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/../.." &>/dev/null && pwd)"
source "${SCRIPT_DIR}/../models/qwen3.5-397B-A17B.sh"   # 该脚本定义 MODEL_ARGS 等变量

# 仅保留可从 HF_CHECKPOINT 派生的值；其余业务配置由外部 launcher 负责传入
CHAT_TEMPLATE="${CHAT_TEMPLATE:-${HF_CHECKPOINT}/chat_template.jinja}"

# =============================================================================
# 命令行参数组（各功能模块）
# =============================================================================

# 检查点相关参数
CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --ref-load "${REF_LOAD}"
   --load "${CKPT_PATH}"
   --save "${CKPT_PATH}"
   --save-interval "${SAVE_INTERVAL:-9999}"
)

# Rollout（数据采样）相关参数
ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_DATA}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --rm-type deepscaler
   --num-rollout "${NUM_ROLLOUT}"
   --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
   --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
   --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
   --rollout-temperature 1
   --total-training-steps "${TOTAL_TRAINING_STEPS}"
   --global-batch-size "${GLOBAL_BATCH_SIZE}"
   --balance-data
)

# 评估参数（默认注释部分为可选评估集）
EVAL_ARGS=(
   # --eval-interval 20
   # --eval-prompt-data aime /root/aime-2024/aime-2024.jsonl
   --n-samples-per-eval-prompt 16
   --eval-max-response-len 16384
   --eval-top-p 0.7
)

# 性能优化与并行策略参数
PERF_ARGS=(
   --tensor-model-parallel-size "${TP_SIZE}"
   --pipeline-model-parallel-size "${PP_SIZE:-1}"
   --context-parallel-size "${CP_SIZE}"
   --expert-model-parallel-size "${EP_SIZE:-1}"
   --expert-tensor-parallel-size "${ETP_SIZE:-1}"
   --decoder-last-pipeline-num-layers 4

   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1

   --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
   --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE:--1}"
)

# --sequence-parallel 是布尔开关，根据 SEQUENCE_PARALLEL 决定是否追加
if [ "${SEQUENCE_PARALLEL:-1}" = "1" ]; then
  PERF_ARGS+=(--sequence-parallel)
fi

# GRPO / GSPO 损失函数与优势估计参数
GRPO_ARGS=(
   --use-rollout-entropy
   --advantage-estimator gspo
   --policy-loss gspo
   --kl-loss-coef 0.00
   --kl-loss-type low_var_kl
   --entropy-coef 0.00
   --eps-clip 0.0003
   --eps-clip-high 0.0006
   --eps-clip-c 3.0
)

# --use-tis 是布尔开关，默认关闭；由 train-*.sh 通过 USE_TIS=1 显式开启
if [ "${USE_TIS:-0}" = "1" ]; then
  GRPO_ARGS+=(--use-tis)
fi

# --use-rollout-routing-replay 是布尔开关，默认关闭；由 train-*.sh 通过 USE_ROLLOUT_ROUTING_REPLAY=1 显式开启
if [ "${USE_ROLLOUT_ROUTING_REPLAY:-0}" = "1" ]; then
  GRPO_ARGS+=(--use-rollout-routing-replay)
fi

# --disable-grpo-std-normalization 是布尔开关，默认关闭；由 train-*.sh 通过 DISABLE_GRPO_STD_NORMALIZATION=1 显式开启（Dr.GRPO，去掉 std 归一化）
if [ "${DISABLE_GRPO_STD_NORMALIZATION:-0}" = "1" ]; then
  GRPO_ARGS+=(--disable-grpo-std-normalization)
fi

# --disable-rewards-normalization 是布尔开关，默认关闭；由 train-*.sh 通过 DISABLE_REWARDS_NORMALIZATION=1 显式开启（关闭 reward 组内归一化）
if [ "${DISABLE_REWARDS_NORMALIZATION:-0}" = "1" ]; then
  GRPO_ARGS+=(--disable-rewards-normalization)
fi

# 优化器参数
OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style linear
   --weight-decay 0.01
   --adam-beta1 0.9
   --adam-beta2 0.999
   --lr-warmup-fraction 0.0
)

# --optimizer-cpu-offload 是布尔开关，默认关闭；由 train-*.sh 通过 OPTIMIZER_CPU_OFFLOAD=1 显式开启
if [ "${OPTIMIZER_CPU_OFFLOAD:-0}" = "1" ]; then
  OPTIMIZER_ARGS+=(--optimizer-cpu-offload)
fi

# --overlap-cpu-optimizer-d2h-h2d 是布尔开关，默认关闭；由 train-*.sh 通过 OVERLAP_CPU_OPTIMIZER_D2H_H2D=1 显式开启
if [ "${OVERLAP_CPU_OPTIMIZER_D2H_H2D:-0}" = "1" ]; then
  OPTIMIZER_ARGS+=(--overlap-cpu-optimizer-d2h-h2d)
fi

# --use-precision-aware-optimizer 是布尔开关，默认关闭；由 train-*.sh 通过 USE_PRECISION_AWARE_OPTIMIZER=1 显式开启
if [ "${USE_PRECISION_AWARE_OPTIMIZER:-0}" = "1" ]; then
  OPTIMIZER_ARGS+=(--use-precision-aware-optimizer)
fi

# WandB 日志记录参数（重要：API Key 应优先从环境变量读取，此处有硬编码示例）
WANDB_ARGS=(
   --use-wandb
   --wandb-host "${WANDB_HOST:-https://api.wandb.ai}"
   --wandb-project "${WANDB_PROJECT:-x40-256bs}"
   --wandb-group "${WANDB_GROUP:-qwen3.5-35B-test}"
   --wandb-key "${WANDB_KEY:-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}"
)

# SGLang 推理引擎参数
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine "${ROLLOUT_ENGINE_SIZE}"
   --sglang-mem-fraction-static 0.6
   --router-balance-abs-threshold 4
   --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 256)

   --sglang-ep-size "${SGLANG_EP_SIZE}"
   --sglang-moe-a2a-backend "${SGLANG_MOE_A2A_BACKEND:-deepep}"
   --sglang-deepep-mode "${SGLANG_DEEPEP_MODE:-auto}"

   --sglang-max-running-requests 256
   --sglang-served-model-name kwaipilot_model
   --sglang-chat-template "${CHAT_TEMPLATE}"
   --sglang-server-concurrency 256
)

# --sglang-enable-dp-attention 是布尔开关，由 train-*.sh 通过 SGLANG_ENABLE_DP_ATTENTION=1 开启
# 仅当开启 dp-attention 时才传 --sglang-dp-size
if [ "${SGLANG_ENABLE_DP_ATTENTION:-1}" = "1" ]; then
  SGLANG_ARGS+=(--sglang-enable-dp-attention)
  SGLANG_ARGS+=(--sglang-dp-size "${SGLANG_DP_SIZE}")
fi

# --sglang-enable-dp-lm-head 是布尔开关，由 train-*.sh 通过 SGLANG_ENABLE_DP_LM_HEAD=1 开启
if [ "${SGLANG_ENABLE_DP_LM_HEAD:-1}" = "1" ]; then
  SGLANG_ARGS+=(--sglang-enable-dp-lm-head)
fi

# 杂项（dropout、精度等）
MISC_ARGS=(
   --attention-dropout 0.0
   --hidden-dropout 0.0
   --accumulate-allreduce-grads-in-fp32
   --attention-softmax-in-fp32
   --attention-backend flash
   --no-gradient-accumulation-fusion
)

# =============================================================================
# 启动 Ray 集群（head 节点）
# =============================================================================
export MASTER_ADDR
/opt/xray/deps/ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

# 多节点模式：通过 SSH 在 worker 节点上启动 Ray
if [ "${NUM_NODES}" -gt 1 ]; then
  for WORKER_IP in $(awk 'NF && $1 !~ /^#/ {print $1}' "${MPI_HOST_FILE}"); do
    if [[ "${WORKER_IP}" == "${MASTER_ADDR}" ]]; then
      echo "Skip Ray head node: ${WORKER_IP}"
      continue
    fi

    echo "Starting Ray worker: ${WORKER_IP}"
    ssh root@"${WORKER_IP}" \
      "unset -v http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY; \
       export WANDB_BASE_URL='${WANDB_BASE_URL}'; \
       export CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'; \
       export NCCL_NVLS_ENABLE='${NCCL_NVLS_ENABLE}'; \
       pkill -9 sglang; pkill -9 python; sleep 3; ray stop --force || true; pkill -9 ray; \
       /opt/xray/deps/ray start --address=${MASTER_ADDR}:6379 --num-gpus 8 \
         --node-ip-address ${WORKER_IP} --disable-usage-stats \
         --dashboard-host=0.0.0.0 --dashboard-port=8265" &
  done
  wait
  echo "All Ray workers started"
fi

# =============================================================================
# 准备 WandB 运行 ID 及运行时环境变量 JSON
# =============================================================================
WANDB_RUN_ID="run_$(date +%Y%m%d_%H%M%S)_$$"

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"/share/internal/megatron-internal/:/share/internal/sglang-internal/python:/usr/local/cuda-13.0/lib64/:${REPO_DIR}:\${PYTHONPATH}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"MASK_ATTN_ENABLE\": \"0\",
    \"TORCH_CUDA_ARCH_LIST\": \"9.0\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"WANDB_RUN_ID\": \"${WANDB_RUN_ID}\"
  }
}"

# =============================================================================
# 日志文件准备
# =============================================================================
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="${LOG_DIR:-/share/agentic-rl-logs}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/RL_${JOB_NAME:-local}_${TASK_NAME}_${TIMESTAMP}.log"

# =============================================================================
# 提交 Ray Job 执行训练脚本
# =============================================================================
/opt/xray/deps/ray job submit --address="http://127.0.0.1:8265" \
   --runtime-env-json="${RUNTIME_ENV_JSON}" \
   -- python3 train.py \
   --actor-num-nodes "${NUM_NODES}" \
   --actor-num-gpus-per-node 8 \
   --colocate \
   "${MODEL_ARGS[@]}" \
   "${CKPT_ARGS[@]}" \
   "${ROLLOUT_ARGS[@]}" \
   "${OPTIMIZER_ARGS[@]}" \
   "${GRPO_ARGS[@]}" \
   "${WANDB_ARGS[@]}" \
   "${PERF_ARGS[@]}" \
   "${EVAL_ARGS[@]}" \
   "${SGLANG_ARGS[@]}" \
   "${MISC_ARGS[@]}" 2>&1 | tee "${LOG_FILE}"