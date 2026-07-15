#!/bin/bash
# ============================================
# 静止变量
# ============================================
export KRL_DIR="$(d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; while [ "$d" != "/" ] && [ "${d##*/}" != "krl" ]; do d="$(dirname "$d")"; done; echo "$d")"   # 自动推断:从脚本位置向上找 krl 仓库根
export KwaiEnv_DIR="$(dirname "$KRL_DIR")/kwai-env"   # kwai-env 与 krl 同级
export RUN_DATE="${RUN_DATE:-$(date +%m%d)}"   # MMDD，自动取当天
export LOG_DIR="/wl_intelligent/agentic-rl-logs3"

# ============================================
# 模型 / 版本配置
# ============================================
export TASK_NAME="qwen35_swerebenchv2_miniagent_${RUN_DATE}"
export MODELS_SCRIPT="/share/fuhongyi/model-scripts/qwen3.5-35B-A3B.sh"        # 模型结构定义脚本
export HF_CHECKPOINT="/share/fuhongyi/Qwen3.5-35B-A3B/hf_checkpoint"
export REF_LOAD="/wl_intelligent/fuhongyi/Qwen3.5-35B-A3B/torch_dist/kat-2.5/merge-1"
export CKPT_PATH="/wl_intelligent_ext/fuhongyi/Qwen3.5-35B-A3B/ckpt_path/0623-0142-exp1"   # 续训需路径稳定，故不自动按日期生成；换实验时手动改这一行
# export CHAT_TEMPLATE="/share/zhangminglei/workspace/krl/runs/chat_template_think.jinja"  # --sglang-chat-template（think 模板）

# ============================================
# 数据 / Task 配置
# ============================================
export PROMPT_DATA="/share/zhangminglei/workspace/kwai-env/train_datasets/swe_rebench_v2_mini_agent_train_978.parquet"  # swe_rebench_v2 mini-agent 978
export AGENT_YAML="/share/fuhongyi/agent-config/mini_agent/mini_150_default.yaml"   # mini-agent yaml
# export LABEL_KEY="label"                                  # --label-key（reward/label 取数 key）
export METADATA_KEY="extra_info"                          # --metadata-key

# ============================================
# mask（filter）/ 自定义 reward 处理
# ============================================
export MAX_PARALLEL_TOOL=8                                # 单轮并行工具调用 > 8 的轨迹被 parallel_tool cohort loss-mask（≤8 保留）
export MAX_THINK_CHARS=30720                              # 单轮“无 tool call”的 think > 30720 字符的轨迹被 giant_think cohort loss-mask
# custom_v4 filter：mask harness 失败(4) + any_finish_length + length_truncated + reach_max_tokens
export ROLLOUT_SAMPLE_FILTER_PATH="examples.mask.mini_agent_mask.mini_agent_mask_custom_v4"
export CUSTOM_REWARD_POST_PROCESS_PATH="examples.mask.mini_agent_mask.reward_mask_post_process"   # 自定义 reward 后处理函数（按 cohort 重算/置零 reward）

# ============================================
# 训练超参
# ============================================
export ROLLOUT_BATCH_SIZE=32
export N_SAMPLES_PER_PROMPT=8
export GLOBAL_BATCH_SIZE=128
export NUM_ROLLOUT=31250
export TOTAL_TRAINING_STEPS=1000000
export SAVE_INTERVAL=3           # checkpoint 保存间隔（步）

# ============================================
# GRPO / GSPO 损失与 clip 配置（紧邻训练超参；对齐 KAT 235b 脚本）
# ============================================
export POLICY_LOSS="gspo"                 # --policy-loss
export KL_LOSS_COEF=0.001                 # --kl-loss-coef
export ENTROPY_COEF=0.0                   # --entropy-coef
export EPS_CLIP=0.0003                    # --eps-clip（下界）
export EPS_CLIP_HIGH=0.0006               # --eps-clip-high（上界）
export EPS_CLIP_C=3.0                     # --eps-clip-c（dual-clip 系数）
export CALCULATE_PER_TOKEN_LOSS=1

# ============================================
# Megatron 并行策略
# ============================================
export MAX_TOTAL_LEN_TRUNCATE=204800    # prompt+response 总长上限；超出压缩并标 length_truncated
# export PAD_TO_FIXED_LEN=153600  # 仅测试：把每条样本 prompt+response 强制 pad/截断到该 token 数，用小 batch 复现最坏序列长度压 OOM / context 上限
# export TRAIN_PAD_TO_FIXED_LEN=204800  # 仅测试：同 PAD_TO_FIXED_LEN 但作用在 convert 阶段，对离线回放(LOAD_DEBUG_ROLLOUT_DATA)也生效；padded token loss_mask=0（压显存不产生梯度）

export MAX_TOKENS_PER_GPU=25600
# export LOG_PROBS_CHUNK_SIZE=1024   # --log-probs-chunk-size：logprob 分块计算（-1=不启用）

export TP_SIZE=2                # tensor-model-parallel-size
export CP_SIZE=8                # context-parallel-size
export PP_SIZE=1                # pipeline-model-parallel-size
export EP_SIZE=8                # expert-model-parallel-size
export ETP_SIZE=1               # expert-tensor-parallel-size
export SEQUENCE_PARALLEL=1      # 1 开启 --sequence-parallel，0 关闭

# ============================================
# SGLang 推理引擎并行（与 Megatron 并行相邻；ROLLOUT_ENGINE_SIZE 属于这里）
# ============================================
export ROLLOUT_MAX_RESPONSE_LEN=15000   # response token 上限
export ROLLOUT_ENGINE_SIZE=2    # --rollout-num-gpus-per-engine
# 其余 SGLang EP/DP（SGLANG_EP_SIZE / SGLANG_DP_SIZE / dp-attention …）走 runner 默认

# ============================================
# TIS / rollout-logprobs 采集（off-policy 修正；与 use-rollout-logprobs 互斥）
# ============================================
export GET_ROLLOUT_LOGPROBS=1   # --get-rollout-logprobs（采集 rollout logprob）
export USE_TIS=1                # --use-tis

# ============================================
# TITO（proxy mode：chat | generate=TITO）
# ============================================
export PROXY_MODE="chat"
export MODEL_CLASS_FILE="/share/fuhongyi/model-class/kwai_mini_model.py"



# ============================================
# Kwai Env multi-agent rollout 配置
# ============================================
export AGENT_ROLLOUT_ADDRESSES="$(hostname -i | awk '{print $1}'):8090"  # agent server 地址（自动取本机 IP）
# export WANQING_SANDBOX_BASE_URL="http://kml-sandbox.internal"    # sandbox 网关地址（被 agent server 的 wanqing.py 读取）
export TRAINING_DETAIL_INFO_DUMP_PATH="${LOG_DIR}/$(date +%m%d-%H%M%S)"  # 采样明细落盘目录（自动按时间）
export AGENT_TIMEOUT=2800                                        # 单 agent 请求超时（秒）
export CUSTOM_GENERATE_FUNCTION_PATH="examples.kat.rollout_with_multi_agents.generate_with_multi_agents"

# ============================================
# Debug 开关（按需取消注释；落盘路径复用 TRAINING_DETAIL_INFO_DUMP_PATH）
# ============================================
# export SAVE_DEBUG_ROLLOUT_DATA="${TRAINING_DETAIL_INFO_DUMP_PATH}/rollout_{rollout_id}.pt"  # 存采样数据
# export LOAD_DEBUG_ROLLOUT_DATA="${TRAINING_DETAIL_INFO_DUMP_PATH}/rollout_{rollout_id}.pt"  # 只跑训练侧+load（自动跳过 SGLang）
# export LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE=0.1   # load 时只用部分数据加速
# export DEBUG_ROLLOUT_ONLY=1                    # 只跑 rollout 不训练

# =============================================================================
# Triton / FLA 编译产物离线 cache（本变体新增）
#   流程：fill → pack → restore
# =============================================================================
export TRITON_CACHE_MODE="restore"                          # off|fill|pack|restore
export TRITON_CACHE_PAD_MULTIPLIER=1024                  # --data-pad-size-multiplier：大 pad 收敛 shape

# ============================================
# 静止变量
# ============================================
# =============================================================================
# Triton / FLA 编译产物离线 cache（本变体新增）
# =============================================================================
export TRITON_CACHE_BASE="/share/triton_cache"           # 共享盘根目录（持久 · 跨机可见）
export MPI_HOST_FILE="${MPI_HOST_FILE:-/etc/mpi/hostfile}"  # 节点列表（pack/restore 用）
export TRITON_CACHE_FORCE="${TRITON_CACHE_FORCE:-0}"     # 1=强制重灌
TRITON_MODEL_NAME="$(basename "${MODELS_SCRIPT}" .sh)"
TRITON_CACHE_PARAMS="tp${TP_SIZE}-cp${CP_SIZE}-pad${TRITON_CACHE_PAD_MULTIPLIER}"
export TRITON_CACHE_SOURCE="${TRITON_CACHE_BASE}/${TRITON_MODEL_NAME}/${TRITON_CACHE_PARAMS}"
export TRITON_CACHE_VERSION="${TRITON_MODEL_NAME}-${TRITON_CACHE_PARAMS}"
export TRITON_CACHE_LOCAL_DIR="/tmp/triton_cache/${TRITON_MODEL_NAME}/${TRITON_CACHE_PARAMS}"

if [ "${TRITON_CACHE_MODE}" != "off" ]; then
  echo "[TRITON-CACHE] mode=${TRITON_CACHE_MODE}"
  echo "[TRITON-CACHE]   share  =${TRITON_CACHE_SOURCE}"
  echo "[TRITON-CACHE]   local  =${TRITON_CACHE_LOCAL_DIR}"
  echo "[TRITON-CACHE]   version=${TRITON_CACHE_VERSION}"
fi

# ============================================
# Eval 配置
# ============================================
# export EVAL_PROMPT_DATA="/wl_intelligent/yuankun03/combined_export_verl_500_sweverified_sweagent.parquet"
# export N_SAMPLES_PER_EVAL_PROMPT=16
export EVAL_MAX_RESPONSE_LEN=16384
export EVAL_TOP_P=0.7

# ============================================
# WandB 配置
# ============================================
export WANDB_KEY="2f5b27e9a1ac007a98399b734b9f74f4e886add6"
export WANDB_PROJECT="agentic-rl"
export WANDB_GROUP="qwen35_swerebenchv2_miniagent_${RUN_DATE}"
export WANDB_BASE_URL="https://api.wandb.ai"

# ============================================
# 启动训练：所有配置通过 export 传递给子脚本
# ============================================
mkdir -p "${LOG_DIR}"
BOOTSTRAP_LOG="${LOG_DIR}/$(date +%m%d-%H%M%S)_run.log"

nohup bash scripts/kwaienv/run-grpo-cache.sh > "${BOOTSTRAP_LOG}" 2>&1 &

echo "${TASK_NAME}（swe_rebench_v2 mini-agent + GSPO dual-clip, custom_v4 mask）训练任务已在后台启动"
echo "  bootstrap 日志: ${BOOTSTRAP_LOG}"
echo "  训练日志目录:   ${LOG_DIR}"
echo "  CKPT_PATH:      ${CKPT_PATH}"
echo "  WandB:          ${WANDB_PROJECT} / ${WANDB_GROUP}"
