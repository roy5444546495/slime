#!/bin/bash

# ============================================
# Runtime backend（venv / GDN / NCCL / TileLang cache）
# ============================================
export VENV_PYTHON="/share/wangjinghui05/venvs/krl-fla/bin/python"    # venv 解释器（fla 0.5.1）；删掉这行就走系统解释器
export QWEN_GDN_BACKEND="flashqla"                                    # GDN backend：flashqla=Qwen 官方 TileLang 实现（H800/SM90+，长序列稳）；切回默认 fla 注释掉即可
export DISTRIBUTED_TIMEOUT_MINUTES=60                                 # NCCL 集合通信超时；TileLang JIT 首跑各节点编译进度不一，必须拉长否则慢 rank 被 watchdog 杀
export TILELANG_CACHE_BASE_DIR="/share/wangjinghui05/tilelang_cache"  # TileLang JIT cache（共享盘 ceph，多节点共用一份 kernel cache）
export MODEL_TAG="Qwen3.5-397B-A17B"

# ============================================
# Path
# ============================================
export KRL_DIR="$(d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; while [ "$d" != "/" ] && [ "${d##*/}" != "krl" ]; do d="$(dirname "$d")"; done; echo "$d")"
export KwaiEnv_DIR="$(dirname "$KRL_DIR")/kwai-env"
export RUN_DATE="${RUN_DATE:-$(date +%m%d)}"
export LOG_DIR="/wl_intelligent/agentic-rl-logs3"

# ============================================
# Model
# ============================================
export TASK_NAME="qwen35_397B_slime_${RUN_DATE}"
export MODELS_SCRIPT="/share/fuhongyi/model-scripts/qwen3.5-397B-A17B.sh"
export HF_CHECKPOINT="/share/fuhongyi/Qwen3.5-397B-A17B/hf_checkpoint"
export REF_LOAD="/wl_intelligent/fuhongyi/Qwen3.5-397-A17B/torch_dist/kat-2.5/sft-exp1-6"
export CKPT_PATH="/wl_intelligent_ext/fuhongyi/Qwen3.5-397B-A17B/ckpt_path/$(date +%m%d-%H%M)"

# export CHAT_TEMPLATE="/share/zhangminglei/workspace/krl/runs/chat_template_think.jinja"

# ============================================
# Task / Dataset
# ============================================
export PROMPT_DATA="/share/zhangminglei/workspace/kwai-env/train_datasets/swe_rebench_v2_mini_agent_train_978.parquet"
export AGENT_YAML="/share/fuhongyi/agent-config/mini_agent/mini_150_default.yaml"
export METADATA_KEY="extra_info"

# export LABEL_KEY="label"

# ============================================
# Reward & Mask
# ============================================
export MAX_PARALLEL_TOOL=8
export MAX_THINK_CHARS=30720
# export CUSTOM_RM_PATH=""
export ROLLOUT_SAMPLE_FILTER_PATH="examples.mask.mini_agent_mask.mini_agent_mask_custom_v4"
export CUSTOM_REWARD_POST_PROCESS_PATH="examples.mask.mini_agent_mask.reward_mask_post_process"

# ============================================
# Batch & Save Interval
# ============================================
export ROLLOUT_BATCH_SIZE=64
export N_SAMPLES_PER_PROMPT=8
export GLOBAL_BATCH_SIZE=256
export SAVE_INTERVAL=3

export NUM_ROLLOUT=31250
export TOTAL_TRAINING_STEPS=1000000

# ============================================
# GRPO / GSPO
# ============================================
export ADVANTAGE_ESTIMATOR="gspo"         # --advantage-estimator
# export POLICY_LOSS="gspo"                # --policy-loss
export KL_LOSS_COEF=0.001                 # --kl-loss-coef
export ENTROPY_COEF=0.0                   # --entropy-coef
export EPS_CLIP=0.0003                    # --eps-clip（下界）
export EPS_CLIP_HIGH=0.0006               # --eps-clip-high（上界）
export EPS_CLIP_C=3.0                     # --eps-clip-c（dual-clip 系数）
export CALCULATE_PER_TOKEN_LOSS=1

# ============================================
# Megatron
# ============================================
export MAX_TOTAL_LEN_TRUNCATE=196608     # 144 x 1024
# export TRAIN_PAD_TO_FIXED_LEN=147456
# export PAD_TO_FIXED_LEN=147456
export MAX_TOKENS_PER_GPU=12288          # (144 / 16 x 2) * 1024
export DATA_PAD_SIZE_MULTIPLIER=512      # --data-pad-size-multiplier：pad 分桶粒度（pad_size=TP×本值），大值收敛 shape、提升 kernel cache 命中
export LOG_PROBS_CHUNK_SIZE=1024         # --log-probs-chunk-size
export TP_SIZE=2                # tensor-model-parallel-size
export CP_SIZE=16               # context-parallel-size
export PP_SIZE=8                # pipeline-model-parallel-size
export EP_SIZE=32               # expert-model-parallel-size
export ETP_SIZE=1               # expert-tensor-parallel-size
export SEQUENCE_PARALLEL=1      # 1 开启 --sequence-parallel，0 关闭
export DECODER_LAST_PIPELINE_NUM_LAYERS=4   # --decoder-last-pipeline-num-layers（PP 不均匀切分；60 层 / PP=8）
export OPTIMIZER_CPU_OFFLOAD=1          # 1 开启 --optimizer-cpu-offload
export OVERLAP_CPU_OPTIMIZER_D2H_H2D=1  # 1 开启 --overlap-cpu-optimizer-d2h-h2d
export USE_PRECISION_AWARE_OPTIMIZER=1  # 1 开启 --use-precision-aware-optimizer

# ============================================
# SGLang
# ============================================
export ROLLOUT_MAX_RESPONSE_LEN=15000   # response token 上限
export ROLLOUT_ENGINE_SIZE=32           # --rollout-num-gpus-per-engine
export SGLANG_DP_SIZE=4                  # --sglang-dp-size
export SGLANG_EP_SIZE=32                 # --sglang-ep-size
export SGLANG_MOE_A2A_BACKEND=deepep     # --sglang-moe-a2a-backend
export SGLANG_DEEPEP_MODE=auto           # --sglang-deepep-mode
export SGLANG_ENABLE_DP_ATTENTION=1      # 1 开启 --sglang-enable-dp-attention
export SGLANG_ENABLE_DP_LM_HEAD=1        # 1 开启 --sglang-enable-dp-lm-head

# ============================================
# TIS
# ============================================
export GET_ROLLOUT_LOGPROBS=1   # --get-rollout-logprobs（采集 rollout logprob）
export USE_TIS=1                # --use-tis

# ============================================
# TITO
# ============================================
export PROXY_MODE="chat"
export MODEL_CLASS_FILE="/share/fuhongyi/model-class/kwai_mini_model.py"

# ============================================
# Kwaienv Server
# ============================================
export AGENT_ROLLOUT_ADDRESSES="$(hostname -i | awk '{print $1}'):8090"  # agent server 地址（自动取本机 IP）
export TRAINING_DETAIL_INFO_DUMP_PATH="${LOG_DIR}/$(date +%m%d-%H%M%S)"  # 采样明细落盘目录（自动按时间）
export AGENT_TIMEOUT=3200                                                # 单 agent 请求超时（秒）
export CUSTOM_GENERATE_FUNCTION_PATH="examples.kat.rollout_with_multi_agents.generate_with_multi_agents"

# ============================================================================================================================================================================================================================
# ============================================
# Rollout Engine Tolerance
# ============================================
export USE_FAULT_TOLERANCE=1                  # --use-fault-tolerance（总开关；=1 开启）
export ROLLOUT_HEALTH_CHECK_FIRST_WAIT=300    # onload 后延迟 300s 再开始健康检查（大模型/flashqla 编译热身，必须）
export ROLLOUT_HEALTH_CHECK_TIMEOUT=60        # 单次 /health_generate 等待上限（秒），放宽避免高负载误杀
export ROLLOUT_HEALTH_CHECK_INTERVAL=30       # 两次健康检查间隔（秒）
export ABORT_DRAIN_TIMEOUT=120                # abort 后等所有 engine running-req==0 再 offload（397B 慢模型必须 >0，否则 release 撞 mamba KV pool 不一致 -> CUDA illegal access）

# ============================================
# Debug
# ============================================
# export LOAD_DEBUG_ROLLOUT_DATA="/wl_intelligent/agentic-rl-logs3/0624-144951/rollout_{rollout_id}.pt"
# export LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE=0.1   # 想更快可只用部分数据
export SAVE_DEBUG_ROLLOUT_DATA="${TRAINING_DETAIL_INFO_DUMP_PATH}/rollout_{rollout_id}.pt"  # 存采样数据
# export DEBUG_ROLLOUT_ONLY=1                    # 反向：只跑 rollout 不训练（本脚本不用）

# ============================================
# Eval
# ============================================
# export EVAL_PROMPT_DATA="/wl_intelligent/yuankun03/combined_export_verl_500_sweverified_sweagent.parquet"
# export N_SAMPLES_PER_EVAL_PROMPT=16
export EVAL_MAX_RESPONSE_LEN=16384
export EVAL_TOP_P=0.7

# ============================================
# WandB
# ============================================
export WANDB_KEY="2f5b27e9a1ac007a98399b734b9f74f4e886add6"
export WANDB_PROJECT="agentic-rl"
export WANDB_GROUP="qwen35_397B_${RUN_DATE}"
export WANDB_BASE_URL="https://api.wandb.ai"
export WANDB_INIT_TIMEOUT=300                          # wandb.init() 超时秒数（默认 90）；连 wandb 慢/抖时调大
# export WANDB_PUBLIC_PROJECT="agentic-rl-kat"
# export WANDB_PUBLIC_TEAM="your-public-team"          # 不设则继承私有 run 的 team
# export WANDB_PUBLIC_RUN_ID=""                        # 续训复用同一 public run 时再填

# ============================================
# 启动训练：所有配置通过 export 传递给子脚本
# ============================================
mkdir -p "${LOG_DIR}"
BOOTSTRAP_LOG="${LOG_DIR}/$(date +%m%d-%H%M%S)_run.log"
nohup bash scripts/kwaienv/run-grpo-slime.sh > "${BOOTSTRAP_LOG}" 2>&1 &
echo "  bootstrap 日志: ${BOOTSTRAP_LOG}"
echo "  WandB 私有:     ${WANDB_PROJECT} / ${WANDB_GROUP}"
echo "  WandB public:   ${WANDB_PUBLIC_PROJECT:-<未开启>}"
