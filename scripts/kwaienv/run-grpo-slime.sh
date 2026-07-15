#!/bin/bash

: "${VENV_PYTHON:=python3}"
if [ "${VENV_PYTHON}" != "python3" ]; then
  VENV_DIR="$(dirname "$(dirname "${VENV_PYTHON}")")"
  export VENV_DIR
fi

# =============================================================================
# 清理残留进程与环境
# =============================================================================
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
# 函数: opt / flag
# =============================================================================
opt() {   # opt <数组名> <flag> <环境变量名>
  local _val="${!3:-}"
  [ -n "${_val}" ] && eval "$1+=(\"\$2\" \"\$_val\")"
  return 0
}
flag() {  # flag <数组名> <flag> <环境变量名> [默认值(0)]
  [ "${!3:-${4:-0}}" = "1" ] && eval "$1+=(\"\$2\")"
  return 0
}

# =============================================================================
# 基础环境变量
# =============================================================================
export PYTHONBUFFERED=16
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY   # 移除代理，避免干扰分布式通信

export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.bandw.top}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export TASK_NAME="${TASK_NAME:-qwen35_sweagent_verify_multilingual}"

MPI_HOST_FILE="${MPI_HOST_FILE:-${1:-/etc/mpi/hostfile}}"

# =============================================================================
# 分布式配置：主节点地址与节点数量
# =============================================================================
MASTER_ADDR="${MASTER_ADDR:-$(hostname -i | awk '{print $1}')}"
if [ -z "${MASTER_ADDR}" ]; then
  echo "MASTER_ADDR is not set."
  exit 1
fi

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

NVLINK_COUNT=$(nvidia-smi topo -m 2>/dev/null | grep -o 'NV[0-9][0-9]*' | wc -l)
if [ "$NVLINK_COUNT" -gt 0 ]; then
    HAS_NVLINK=1
else
    HAS_NVLINK=0
fi
echo "HAS_NVLINK: $HAS_NVLINK (detected $NVLINK_COUNT NVLink references)"

# =============================================================================
# 路径与模型配置
# =============================================================================
KRL_DIR="${KRL_DIR}"
KwaiEnv_DIR="${KwaiEnv_DIR}"
MODELS_SCRIPT="${MODELS_SCRIPT}"
source "${MODELS_SCRIPT}"

CHAT_TEMPLATE="${CHAT_TEMPLATE:-${HF_CHECKPOINT}/chat_template.jinja}"

# =============================================================================
# 命令行参数组
# =============================================================================

# Ckpt
CKPT_ARGS=(
   --hf-checkpoint "${HF_CHECKPOINT}"
   --ref-load "${REF_LOAD}"
   --load "${CKPT_PATH}"
   --save "${CKPT_PATH}"
   --save-interval "${SAVE_INTERVAL:-9999}"
   --ckpt-fully-parallel-save
   --dist-ckpt-optim-fully-reshardable
   --distrib-optim-fully-reshardable-mem-efficient
)

# Rollout
ROLLOUT_ARGS=(
   --prompt-data "${PROMPT_DATA}"
   --input-key prompt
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
opt ROLLOUT_ARGS --label-key LABEL_KEY   # 不设则沿用 input-key 默认

# Kwai Env multi-agent rollout
KWAI_ENV_ARGS=(
   --custom-generate-function-path "${CUSTOM_GENERATE_FUNCTION_PATH:-examples.kat.rollout_with_multi_agents.generate_with_multi_agents}"
   --metadata-key "${METADATA_KEY:-extra_info}"
   --use-kwai-env
   --use-wanqing-sandbox-verify
   --training-detail-info-dump-path "${TRAINING_DETAIL_INFO_DUMP_PATH}"
   --agent-rollout-addresses "${AGENT_ROLLOUT_ADDRESSES}"
   --agent-timeout "${AGENT_TIMEOUT:-2500}"
   --agent-type claude_code
)
opt  KWAI_ENV_ARGS --max-turn             MAX_TURN
opt  KWAI_ENV_ARGS --agent-yaml           AGENT_YAML
flag KWAI_ENV_ARGS --enable-llm-evaluation ENABLE_LLM_EVALUATION
opt  KWAI_ENV_ARGS --llm-evaluator-config LLM_EVALUATOR_CONFIG
opt  KWAI_ENV_ARGS --proxy-mode           PROXY_MODE
opt  KWAI_ENV_ARGS --model-class-file     MODEL_CLASS_FILE

# 容错 / 健康检查
FT_ARGS=()
flag FT_ARGS --use-fault-tolerance              USE_FAULT_TOLERANCE
opt  FT_ARGS --rollout-health-check-first-wait  ROLLOUT_HEALTH_CHECK_FIRST_WAIT
opt  FT_ARGS --rollout-health-check-timeout     ROLLOUT_HEALTH_CHECK_TIMEOUT
opt  FT_ARGS --rollout-health-check-interval    ROLLOUT_HEALTH_CHECK_INTERVAL
opt  FT_ARGS --abort-drain-timeout              ABORT_DRAIN_TIMEOUT

# 评估
EVAL_ARGS=(
   --n-samples-per-eval-prompt "${N_SAMPLES_PER_EVAL_PROMPT:-16}"
   --eval-max-response-len "${EVAL_MAX_RESPONSE_LEN:-16384}"
   --eval-top-p "${EVAL_TOP_P:-0.7}"
)
opt EVAL_ARGS --eval-prompt-data EVAL_PROMPT_DATA
opt EVAL_ARGS --eval-interval    EVAL_INTERVAL

# Megatron 并行策略
PERF_ARGS=(
   --tensor-model-parallel-size "${TP_SIZE}"
   --pipeline-model-parallel-size "${PP_SIZE:-1}"
   --context-parallel-size "${CP_SIZE}"
   --expert-model-parallel-size "${EP_SIZE:-1}"
   --expert-tensor-parallel-size "${ETP_SIZE:-1}"
   --recompute-granularity full
   --recompute-method uniform
   --recompute-num-layers 1
   --micro-batch-size 1
   --use-dynamic-batch-size
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
)
opt  PERF_ARGS --log-probs-chunk-size           LOG_PROBS_CHUNK_SIZE
opt  PERF_ARGS --data-pad-size-multiplier       DATA_PAD_SIZE_MULTIPLIER
flag PERF_ARGS --sequence-parallel              SEQUENCE_PARALLEL 1   # 默认开启
opt  PERF_ARGS --decoder-last-pipeline-num-layers DECODER_LAST_PIPELINE_NUM_LAYERS

# GRPO / GSPO 损失与优势估计
GRPO_ARGS=(
   --use-rollout-entropy
   --advantage-estimator "${ADVANTAGE_ESTIMATOR:-gspo}"
   --kl-loss-coef "${KL_LOSS_COEF:-0.00}"
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef "${ENTROPY_COEF:-0.00}"
   --eps-clip "${EPS_CLIP:-0.2}"
)
opt  GRPO_ARGS --policy-loss                       POLICY_LOSS
opt  GRPO_ARGS --eps-clip-high                      EPS_CLIP_HIGH
opt  GRPO_ARGS --eps-clip-c                         EPS_CLIP_C
opt  GRPO_ARGS --rollout-sample-filter-path         ROLLOUT_SAMPLE_FILTER_PATH
opt  GRPO_ARGS --custom-rm-path                     CUSTOM_RM_PATH
opt  GRPO_ARGS --custom-reward-post-process-path    CUSTOM_REWARD_POST_PROCESS_PATH
opt  GRPO_ARGS --max-total-len-truncate             MAX_TOTAL_LEN_TRUNCATE
opt  GRPO_ARGS --pad-to-fixed-len                   PAD_TO_FIXED_LEN
opt  GRPO_ARGS --train-pad-to-fixed-len             TRAIN_PAD_TO_FIXED_LEN
opt  GRPO_ARGS --max-parallel-tool                  MAX_PARALLEL_TOOL
opt  GRPO_ARGS --max-think-chars                    MAX_THINK_CHARS
flag GRPO_ARGS --use-tis                            USE_TIS
flag GRPO_ARGS --get-rollout-logprobs               GET_ROLLOUT_LOGPROBS
flag GRPO_ARGS --use-rollout-logprobs               USE_ROLLOUT_LOGPROBS
flag GRPO_ARGS --get-mismatch-metrics               GET_MISMATCH_METRICS
opt  GRPO_ARGS --custom-tis-function-path           CUSTOM_TIS_FUNCTION_PATH
opt  GRPO_ARGS --tis-clip                           TIS_CLIP
opt  GRPO_ARGS --tis-clip-low                       TIS_CLIP_LOW
opt  GRPO_ARGS --kpop-phi                           KPOP_PHI
flag GRPO_ARGS --kpop-reweight                      KPOP_REWEIGHT
flag GRPO_ARGS --use-rollout-routing-replay         USE_ROLLOUT_ROUTING_REPLAY
flag GRPO_ARGS --disable-grpo-std-normalization     DISABLE_GRPO_STD_NORMALIZATION
flag GRPO_ARGS --disable-rewards-normalization      DISABLE_REWARDS_NORMALIZATION
flag GRPO_ARGS --calculate-per-token-loss           CALCULATE_PER_TOKEN_LOSS

# 优化器
OPTIMIZER_ARGS=(
   --optimizer adam
   --lr 1e-6
   --lr-decay-style linear
   --weight-decay 0.01
   --adam-beta1 0.9
   --adam-beta2 0.999
   --lr-warmup-fraction 0.0
)
flag OPTIMIZER_ARGS --optimizer-cpu-offload        OPTIMIZER_CPU_OFFLOAD
flag OPTIMIZER_ARGS --overlap-cpu-optimizer-d2h-h2d OVERLAP_CPU_OPTIMIZER_D2H_H2D
flag OPTIMIZER_ARGS --use-precision-aware-optimizer USE_PRECISION_AWARE_OPTIMIZER

# WandB
WANDB_ARGS=(
   --use-wandb
   --wandb-host         "${WANDB_HOST:-https://api.wandb.ai}"
   --wandb-project      "${WANDB_PROJECT:-x40-256bs}"
   --wandb-group        "${WANDB_GROUP:-qwen3.5-35B-test}"
   --wandb-key          "${WANDB_KEY:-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}"
   --wandb-init-timeout "${WANDB_INIT_TIMEOUT:-300}"
)
# 可选 public run（私有 run 仍记录全量，public 只镜像白名单指标）
if [ -n "${WANDB_PUBLIC_PROJECT:-}" ]; then
   WANDB_ARGS+=(--wandb-public-project "${WANDB_PUBLIC_PROJECT}")
   opt WANDB_ARGS --wandb-public-team   WANDB_PUBLIC_TEAM
   opt WANDB_ARGS --wandb-public-run-id WANDB_PUBLIC_RUN_ID
fi

# SGLang
SGLANG_ARGS=(
   --rollout-num-gpus-per-engine "${ROLLOUT_ENGINE_SIZE}"
   --sglang-mem-fraction-static 0.6
   --router-balance-abs-threshold 4
   --sglang-cuda-graph-bs 1 2 4 8 $(seq 16 8 256)
   --sglang-ep-size "${SGLANG_EP_SIZE:-1}"
   --sglang-moe-a2a-backend "${SGLANG_MOE_A2A_BACKEND:-deepep}"
   --sglang-deepep-mode "${SGLANG_DEEPEP_MODE:-auto}"
   --sglang-max-running-requests 256
   --sglang-served-model-name kwaipilot_model
   --sglang-tool-call-parser qwen3_coder
   --sglang-chat-template "${CHAT_TEMPLATE}"
   --sglang-server-concurrency 256
)
# dp-attention：开启时额外带 --sglang-dp-size（flag+value，保留原写法）
if [ "${SGLANG_ENABLE_DP_ATTENTION:-0}" = "1" ]; then
  SGLANG_ARGS+=(--sglang-enable-dp-attention --sglang-dp-size "${SGLANG_DP_SIZE}")
fi
flag SGLANG_ARGS --sglang-enable-dp-lm-head SGLANG_ENABLE_DP_LM_HEAD
# MTP 推测解码：一组参数，保留原写法
if [ "${USE_SPECULATIVE:-0}" = "1" ]; then
  SGLANG_ARGS+=(
    --sglang-speculative-algorithm "${SGLANG_SPECULATIVE_ALGORITHM:-EAGLE}"
    --sglang-speculative-num-steps "${SGLANG_SPECULATIVE_NUM_STEPS:-2}"
    --sglang-speculative-eagle-topk "${SGLANG_SPECULATIVE_EAGLE_TOPK:-1}"
    --sglang-speculative-num-draft-tokens "${SGLANG_SPECULATIVE_NUM_DRAFT_TOKENS:-3}"
  )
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
opt MISC_ARGS --qwen-gdn-backend          QWEN_GDN_BACKEND
opt MISC_ARGS --distributed-timeout-minutes DISTRIBUTED_TIMEOUT_MINUTES
# flag + 固定值 flex（保留原写法）
if [ "${USE_MOE_FLEX_DISPATCHER:-0}" = "1" ]; then
  MISC_ARGS+=(--moe-token-dispatcher-type flex)
fi

# =============================================================================
# 启动 Ray 集群（head 节点）
# =============================================================================
export MASTER_ADDR
/opt/xray/deps/ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus 8 --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265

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

# venv：把 site-packages 塞到 PYTHONPATH 头部，actor 才能看到 fla / flash_qla
VENV_PYTHONPATH_PREFIX=""
VENV_ENV_FRAGMENT=""
if [ -n "${VENV_DIR:-}" ]; then
  VENV_PYTHONPATH_PREFIX="${VENV_DIR}/lib/python3.12/site-packages:"
  VENV_ENV_FRAGMENT=",
    \"VIRTUAL_ENV\": \"${VENV_DIR}\",
    \"PATH\": \"${VENV_DIR}/bin:\${PATH}\""
fi

# TileLang JIT cache —— 真实目录按超参派生，换 TP/CP/PP/序列长度 各自独立 cache
TILELANG_ENV_FRAGMENT=""
if [ -n "${TILELANG_CACHE_BASE_DIR:-}" ]; then
  _tl_model="${MODEL_TAG:-$(basename "${HF_CHECKPOINT:-unknown_model}")}"
  _tl_subdir="${_tl_model}/tp${TP_SIZE:-1}-cp${CP_SIZE:-1}-pp${PP_SIZE:-1}-maxlen${MAX_TOTAL_LEN_TRUNCATE:-0}-mtpg${MAX_TOKENS_PER_GPU:-0}"
  TILELANG_CACHE_DIR="${TILELANG_CACHE_BASE_DIR}/${_tl_subdir}"
  mkdir -p "${TILELANG_CACHE_DIR}"
  echo "[TILELANG] cache dir = ${TILELANG_CACHE_DIR}"
  TILELANG_ENV_FRAGMENT=",
    \"TILELANG_CACHE_DIR\": \"${TILELANG_CACHE_DIR}\""
fi

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"${VENV_PYTHONPATH_PREFIX}/share/youling/Megatron-LM/:/share/internal/sglang-internal/python:/usr/local/cuda-13.0/lib64/:${KRL_DIR}:\${PYTHONPATH}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"MASK_ATTN_ENABLE\": \"0\",
    \"TORCH_CUDA_ARCH_LIST\": \"9.0\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"WANDB_RUN_ID\": \"${WANDB_RUN_ID}\"${VENV_ENV_FRAGMENT}${TILELANG_ENV_FRAGMENT}
  }
}"

# =============================================================================
# Debug 开关（默认全关）
# =============================================================================
DEBUG_ARGS=()
flag DEBUG_ARGS --debug-rollout-only DEBUG_ROLLOUT_ONLY
flag DEBUG_ARGS --debug-train-only   DEBUG_TRAIN_ONLY
opt  DEBUG_ARGS --dump-details                     DUMP_DETAILS
opt  DEBUG_ARGS --save-debug-rollout-data          SAVE_DEBUG_ROLLOUT_DATA
opt  DEBUG_ARGS --load-debug-rollout-data          LOAD_DEBUG_ROLLOUT_DATA
opt  DEBUG_ARGS --load-debug-rollout-data-subsample LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE
echo "[DEBUG] DEBUG_ARGS=${DEBUG_ARGS[*]:-<empty, running as normal training>}"

# =============================================================================
# 日志文件准备
# =============================================================================
TIMESTAMP=$(date +"%m%d-%H%M%S")
LOG_DIR="${LOG_DIR:-/share/agentic-rl-logs}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${TIMESTAMP}_train.log"

# =============================================================================
# 提交 Ray Job 执行训练脚本
# =============================================================================
tmux new-session -d -s train_job \
  "/opt/xray/deps/ray job submit --address='http://127.0.0.1:8265' \
   --runtime-env-json='${RUNTIME_ENV_JSON}' \
   -- ${VENV_PYTHON} train.py \
   --actor-num-nodes '${NUM_NODES}' \
   --actor-num-gpus-per-node 8 \
   --colocate \
   ${MODEL_ARGS[*]} \
   ${CKPT_ARGS[*]} \
   ${ROLLOUT_ARGS[*]} \
   ${KWAI_ENV_ARGS[*]} \
   ${FT_ARGS[*]} \
   ${OPTIMIZER_ARGS[*]} \
   ${GRPO_ARGS[*]} \
   ${WANDB_ARGS[*]} \
   ${PERF_ARGS[*]} \
   ${EVAL_ARGS[*]} \
   ${SGLANG_ARGS[*]} \
   ${MISC_ARGS[*]} \
   ${DEBUG_ARGS[*]} 2>&1 | tee '${LOG_FILE}'"

echo "Ray Job 已在 tmux 'train_job' 中提交"
echo "  训练日志: ${LOG_FILE}"

# =============================================================================
# 启动 KwaiEnv Agent Server（仅 AGENT_ROLLOUT_ADDRESSES 指向本机时本机起，否则提示手动起）
# =============================================================================
KWAIENV_DIR="${KwaiEnv_DIR:-/share/luoyongle/kwai-env}"
AGENT_SERVER_LOG="${LOG_DIR}/${TIMESTAMP}_server.log"

AGENT_SERVER_HOST="${AGENT_ROLLOUT_ADDRESSES%%,*}"
AGENT_SERVER_HOST="${AGENT_SERVER_HOST%:*}"
LOCAL_IPS="$( { hostname -I 2>/dev/null || hostname -i 2>/dev/null; } | tr ' ' '\n' | grep -v '^$' )"

IS_LOCAL_AGENT_SERVER=0
case "${AGENT_SERVER_HOST}" in
  localhost|127.0.0.1|0.0.0.0) IS_LOCAL_AGENT_SERVER=1 ;;
  *) for _ip in ${LOCAL_IPS}; do
       [ "${_ip}" = "${AGENT_SERVER_HOST}" ] && IS_LOCAL_AGENT_SERVER=1 && break
     done ;;
esac

if [ "${IS_LOCAL_AGENT_SERVER}" = "1" ]; then
  tmux new-session -d -s agent_server \
    "cd '${KWAIENV_DIR}' && python -m scripts.server.server 2>&1 | tee '${AGENT_SERVER_LOG}'"
  echo "Agent server 已在本机 tmux 'agent_server' 中启动（host=${AGENT_SERVER_HOST}）"
  echo "  日志: ${AGENT_SERVER_LOG}"
else
  echo "Agent server host=${AGENT_SERVER_HOST} 非本机（本机 IP: ${LOCAL_IPS//$'\n'/ }）"
  echo "  -> 本机不启动，请手动到 ${AGENT_SERVER_HOST} 执行: cd '${KWAIENV_DIR}' && python -m scripts.server.server"
fi
