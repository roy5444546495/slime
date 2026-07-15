#!/bin/bash

# =============================================================================
# run-grpo-cache.sh —— run-grpo.sh 的 Triton-cache 变体
#
# 在原 run-grpo.sh 基础上，仅增加「Triton/FLA 编译产物离线复用」能力，其余完全一致：
#   TRITON_CACHE_MODE=off      不介入，等价 run-grpo.sh（默认）
#   TRITON_CACHE_MODE=fill     第一次填 cache：不 restore，照常训练编译进本地 /tmp
#   TRITON_CACHE_MODE=pack     仅把各节点 /tmp 打包到共享盘，不训练，做完退出
#   TRITON_CACHE_MODE=restore  启动前从共享盘解包回 /tmp，再训练（免编译）
#
# 相关变量全部由 launcher（0623-big-cache.sh）派生并 export 进来，详见该脚本注释。
# 新增逻辑集中在标有「[TRITON-CACHE]」的注释块中，原有逻辑一律不动。
# =============================================================================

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
export TASK_NAME="${TASK_NAME:-qwen35_sweagent_verify_multilingual}"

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

# =============================================================================
# [TRITON-CACHE] Triton/FLA 编译产物离线复用（仅 run-grpo-cache.sh 新增）
#
# 现在 MPI_HOST_FILE / NUM_NODES / TP_SIZE / CP_SIZE / pad 都已就绪，可以：
#   - 派生本地 /tmp 目录、共享盘目录、version（全部绑定 model/TP/CP/pad）
#   - restore 模式：启动训练前从共享盘解包回各节点 /tmp
#   - pack    模式：把各节点 /tmp 打包到共享盘后直接退出（不训练）
#   - fill    模式：什么都不做，让后面的训练把 kernel 编进本地 /tmp
#   - off     模式：完全跳过本块，行为与 run-grpo.sh 一致
#
# 由 launcher 派生并 export 的变量：
#   TRITON_CACHE_MODE          off|fill|pack|restore（默认 off）
#   TRITON_CACHE_LOCAL_DIR     本地 /tmp 目录（默认按 model/TP/CP/pad 派生）
#   TRITON_CACHE_SOURCE        共享盘目录 /share/<model>/tp-cp-pad
#   TRITON_CACHE_VERSION       <model>-tp<TP>-cp<CP>-pad<MULT>（restore 跳过判据）
#   TRITON_CACHE_PAD_MULTIPLIER  --data-pad-size-multiplier 取值（shape 收敛粒度）
#   TRITON_CACHE_FORCE         1=强制重灌（透传成 HYDRATE_FORCE）
# =============================================================================
TRITON_CACHE_MODE="${TRITON_CACHE_MODE:-off}"

# data-pad-size-multiplier：cache 模式下由 TRITON_CACHE_PAD_MULTIPLIER 决定，
# 透传给 train.py（见文末 PERF_ARGS）。off 模式不强制，沿用 train.py 默认。
DATA_PAD_SIZE_MULTIPLIER="${TRITON_CACHE_PAD_MULTIPLIER:-${DATA_PAD_SIZE_MULTIPLIER:-}}"

if [ "${TRITON_CACHE_MODE}" != "off" ]; then
  TRITON_CACHE_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/triton_cache.sh"
  [ -f "${TRITON_CACHE_SCRIPT}" ] || { echo "triton_cache.sh not found: ${TRITON_CACHE_SCRIPT}"; exit 1; }

  echo "[TRITON-CACHE] mode=${TRITON_CACHE_MODE}"
  echo "[TRITON-CACHE]   local  = ${TRITON_CACHE_LOCAL_DIR:-<unset>}"
  echo "[TRITON-CACHE]   share  = ${TRITON_CACHE_SOURCE:-<unset>}"
  echo "[TRITON-CACHE]   version= ${TRITON_CACHE_VERSION:-<unset>}"
  echo "[TRITON-CACHE]   pad_multiplier = ${DATA_PAD_SIZE_MULTIPLIER:-<unset, use train.py default>}"

  case "${TRITON_CACHE_MODE}" in
    restore)
      TRITON_CACHE_LOCAL_DIR="${TRITON_CACHE_LOCAL_DIR}" \
      TRITON_CACHE_SOURCE="${TRITON_CACHE_SOURCE}" \
      TRITON_CACHE_VERSION="${TRITON_CACHE_VERSION}" \
      TRITON_CACHE_HYDRATE_FORCE="${TRITON_CACHE_FORCE:-0}" \
        bash "${TRITON_CACHE_SCRIPT}" restore "${MPI_HOST_FILE}"
      ;;
    pack)
      # 存盘工具：把各节点 /tmp 打包到共享盘后直接退出，不进入训练。
      # 前提：cache 已由一次 fill 模式训练填好。
      TRITON_CACHE_LOCAL_DIR="${TRITON_CACHE_LOCAL_DIR}" \
      TRITON_CACHE_SOURCE="${TRITON_CACHE_SOURCE}" \
      TRITON_CACHE_PACK_DIR="${TRITON_CACHE_SOURCE}" \
      TRITON_CACHE_VERSION="${TRITON_CACHE_VERSION}" \
        bash "${TRITON_CACHE_SCRIPT}" pack "${MPI_HOST_FILE}"
      echo "[TRITON-CACHE] pack done, exit without training"
      exit 0
      ;;
    fill)
      # 第一次填 cache：不 restore，让下面的训练把 kernel 现编进本地 /tmp。
      # 跑数十 step 覆盖所有 shape 后手动停，再用 TRITON_CACHE_MODE=pack 存盘。
      echo "[TRITON-CACHE] fill mode: skip restore, training will compile into ${TRITON_CACHE_LOCAL_DIR}"
      ;;
    *)
      echo "[TRITON-CACHE] unknown TRITON_CACHE_MODE='${TRITON_CACHE_MODE}' (want off|fill|pack|restore)"; exit 1
      ;;
  esac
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
# 路径与模型配置（由外部 launcher 传入，此处设默认值兜底）
# =============================================================================
KRL_DIR="${KRL_DIR}"                            # 仓库根目录（train.py 所在目录）
KwaiEnv_DIR="${KwaiEnv_DIR}" 
MODELS_SCRIPT="${MODELS_SCRIPT}"  # 模型定义脚本路径
source "${MODELS_SCRIPT}"   # 该脚本定义 MODEL_ARGS 等变量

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
   --ckpt-fully-parallel-save
   --dist-ckpt-optim-fully-reshardable
   --distrib-optim-fully-reshardable-mem-efficient
)

# Rollout（数据采样）相关参数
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

# --label-key 由 train-*.sh 通过 LABEL_KEY 显式开启，不设置则不追加（沿用 input-key 默认行为）
if [ -n "${LABEL_KEY:-}" ]; then
  ROLLOUT_ARGS+=(--label-key "${LABEL_KEY}")
fi

# Kwai Env multi-agent rollout 相关参数（由 train-*.sh 注入）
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

# --max-turn 由 train-*.sh 通过 MAX_TURN 显式开启，不设置则不追加（交给 agent server / yaml 自己决定轮数）
if [ -n "${MAX_TURN:-}" ]; then
  KWAI_ENV_ARGS+=(--max-turn "${MAX_TURN}")
fi

# --agent-yaml 由 train-*.sh 通过 AGENT_YAML 显式开启，不设置则使用 agent server 默认配置
if [ -n "${AGENT_YAML:-}" ]; then
  KWAI_ENV_ARGS+=(--agent-yaml "${AGENT_YAML}")
fi

# --enable-llm-evaluation 是布尔开关，默认关闭；由 train-*.sh 通过 ENABLE_LLM_EVALUATION=1 显式开启
if [ "${ENABLE_LLM_EVALUATION:-0}" = "1" ]; then
  KWAI_ENV_ARGS+=(--enable-llm-evaluation)
fi

# --llm-evaluator-config 由 train-*.sh 通过 LLM_EVALUATOR_CONFIG 显式开启，不设置则使用内置默认配置
if [ -n "${LLM_EVALUATOR_CONFIG:-}" ]; then
  KWAI_ENV_ARGS+=(--llm-evaluator-config "${LLM_EVALUATOR_CONFIG}")
fi

# --proxy-mode 由 train-*.sh 通过 PROXY_MODE 显式开启（chat|chat_simple|generate），不设置则 kwaienv 默认 chat
if [ -n "${PROXY_MODE:-}" ]; then
  KWAI_ENV_ARGS+=(--proxy-mode "${PROXY_MODE}")
fi

# --model-class-file 由 train-*.sh 通过 MODEL_CLASS_FILE 显式开启（自定义 mini model class .py 宿主机路径），不设置则走 mini 默认 LitellmModel
if [ -n "${MODEL_CLASS_FILE:-}" ]; then
  KWAI_ENV_ARGS+=(--model-class-file "${MODEL_CLASS_FILE}")
fi

# 评估参数（默认注释部分为可选评估集）
EVAL_ARGS=(
   # --eval-interval 20
   # --eval-prompt-data /wl_intelligent/yuankun03/combined_export_verl_500_sweverified_sweagent.parquet
   --n-samples-per-eval-prompt "${N_SAMPLES_PER_EVAL_PROMPT:-16}"
   --eval-max-response-len "${EVAL_MAX_RESPONSE_LEN:-16384}"
   --eval-top-p "${EVAL_TOP_P:-0.7}"
)

# --eval-prompt-data / --eval-interval 由 train-*.sh 通过 EVAL_PROMPT_DATA / EVAL_INTERVAL 显式开启
if [ -n "${EVAL_PROMPT_DATA:-}" ]; then
  EVAL_ARGS+=(--eval-prompt-data "${EVAL_PROMPT_DATA}")
fi
if [ -n "${EVAL_INTERVAL:-}" ]; then
  EVAL_ARGS+=(--eval-interval "${EVAL_INTERVAL}")
fi

# 性能优化与并行策略参数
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

# --log-probs-chunk-size 是可选项，由 LOG_PROBS_CHUNK_SIZE 显式开启（分块计算 logprob 省显存）
# 未设置则不追加（走默认，不分块）
if [ -n "${LOG_PROBS_CHUNK_SIZE:-}" ]; then
  PERF_ARGS+=(--log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE}")
fi

# [TRITON-CACHE] --data-pad-size-multiplier：pad 的「分桶粒度」。
# ★注意：本仓库(krl/slime/.../data.py:79)的大 pad 分支受环境开关 ENABLE_PACKED_TOKEN_PADDING
#   gate。本参数只决定「桶多大」，真正开启 padding 的开关在 --train-env-vars 里注入，两者配套。
# 大 pad（如 1024）→ shape 收敛成 1 种 → cache 体积小、命中率高。
# 仅在显式给出 DATA_PAD_SIZE_MULTIPLIER（cache 模式下由 launcher 派生）时追加；
# 否则不传，沿用 train.py 默认（128），与原 run-grpo.sh 行为一致。
if [ -n "${DATA_PAD_SIZE_MULTIPLIER:-}" ]; then
  PERF_ARGS+=(--data-pad-size-multiplier "${DATA_PAD_SIZE_MULTIPLIER}")
fi

# --sequence-parallel 是布尔开关，根据 SEQUENCE_PARALLEL 决定是否追加
if [ "${SEQUENCE_PARALLEL:-1}" = "1" ]; then
  PERF_ARGS+=(--sequence-parallel)
fi

# --decoder-last-pipeline-num-layers：PP 不均匀切分时指定最后一个 pipeline stage 的层数
# 由 train-*.sh 通过 DECODER_LAST_PIPELINE_NUM_LAYERS 显式传入；未设置则不追加（走 Megatron 均匀切分）
if [ -n "${DECODER_LAST_PIPELINE_NUM_LAYERS:-}" ]; then
  PERF_ARGS+=(--decoder-last-pipeline-num-layers "${DECODER_LAST_PIPELINE_NUM_LAYERS}")
fi

# GRPO / GSPO 损失函数与优势估计参数
GRPO_ARGS=(
   --use-rollout-entropy
   --advantage-estimator grpo
   --kl-loss-coef "${KL_LOSS_COEF:-0.00}"
   --kl-loss-type low_var_kl
   --kl-coef 0.00
   --entropy-coef "${ENTROPY_COEF:-0.00}"
   --eps-clip "${EPS_CLIP:-0.2}"
)

# --policy-loss 由 train-*.sh 通过 POLICY_LOSS 显式开启（gspo|gspo_turn|none），不设置则走代码默认 gspo
if [ -n "${POLICY_LOSS:-}" ]; then
  GRPO_ARGS+=(--policy-loss "${POLICY_LOSS}")
fi

# --eps-clip-high 由 train-*.sh 通过 EPS_CLIP_HIGH 显式开启（PPO clip 上界），不设置则代码内回退为 eps-clip
if [ -n "${EPS_CLIP_HIGH:-}" ]; then
  GRPO_ARGS+=(--eps-clip-high "${EPS_CLIP_HIGH}")
fi

# --eps-clip-c 由 train-*.sh 通过 EPS_CLIP_C 显式开启（dual-clip 下界系数），不设置则走代码默认
if [ -n "${EPS_CLIP_C:-}" ]; then
  GRPO_ARGS+=(--eps-clip-c "${EPS_CLIP_C}")
fi

# --rollout-sample-filter-path 由 train-*.sh 通过 ROLLOUT_SAMPLE_FILTER_PATH 显式开启
if [ -n "${ROLLOUT_SAMPLE_FILTER_PATH:-}" ]; then
  GRPO_ARGS+=(--rollout-sample-filter-path "${ROLLOUT_SAMPLE_FILTER_PATH}")
fi

# --custom-rm-path 由 train-*.sh 通过 CUSTOM_RM_PATH 显式开启
# （自定义 reward 函数。kat / kwai-env 路径下由 kwai_env_system.postprocess 在
#   episode_metrics 填好后调用，可用于 asym terminal reward 等依赖 submit 状态的打分）
if [ -n "${CUSTOM_RM_PATH:-}" ]; then
  GRPO_ARGS+=(--custom-rm-path "${CUSTOM_RM_PATH}")
fi

# --custom-reward-post-process-path 由 train-*.sh 通过 CUSTOM_REWARD_POST_PROCESS_PATH 显式开启
# （替换默认 GRPO 组内归一化，例如实现 reward-mask：把 exclude_from_baseline 样本排除出组均值）
if [ -n "${CUSTOM_REWARD_POST_PROCESS_PATH:-}" ]; then
  GRPO_ARGS+=(--custom-reward-post-process-path "${CUSTOM_REWARD_POST_PROCESS_PATH}")
fi

# --max-total-len-truncate 由 train-*.sh 通过 MAX_TOTAL_LEN_TRUNCATE 显式开启
# （kat / kwai-env：prompt+response 超过该 token 上限的样本压缩到上限并标 length_truncated）
if [ -n "${MAX_TOTAL_LEN_TRUNCATE:-}" ]; then
  GRPO_ARGS+=(--max-total-len-truncate "${MAX_TOTAL_LEN_TRUNCATE}")
fi

# --pad-to-fixed-len 由 train-*.sh 通过 PAD_TO_FIXED_LEN 显式开启（仅测试用）
# （把每条样本的 prompt+response 总长强制 pad/截断到该 token 数，用一个小 batch
#  复现最坏序列长度来压 OOM / context-length 上限；不设则不启用）
if [ -n "${PAD_TO_FIXED_LEN:-}" ]; then
  GRPO_ARGS+=(--pad-to-fixed-len "${PAD_TO_FIXED_LEN}")
fi

# --train-pad-to-fixed-len 由 TRAIN_PAD_TO_FIXED_LEN 显式开启（仅测试用）
# 与 PAD_TO_FIXED_LEN 同义但作用在 convert（_convert_samples_to_train_data）阶段，
# 因此对离线回放（LOAD_DEBUG_ROLLOUT_DATA，不走 rollout 故不会被 PAD_TO_FIXED_LEN pad）
# 同样生效；padded token loss_mask=0（压显存不产生梯度）。不设则不启用。
if [ -n "${TRAIN_PAD_TO_FIXED_LEN:-}" ]; then
  GRPO_ARGS+=(--train-pad-to-fixed-len "${TRAIN_PAD_TO_FIXED_LEN}")
fi

# 注：length_truncated 样本是否被 mask 不再有独立开关；改由 ROLLOUT_SAMPLE_FILTER_PATH
# 指向的 mask 入口是否把 "length_truncated" 列进 enabled 集决定（见 mini_agent_mask.py）。
# 截断本身仍由 MAX_TOTAL_LEN_TRUNCATE 触发并打 metadata[length_truncated] 标记。

# --max-parallel-tool 由 train-*.sh 通过 MAX_PARALLEL_TOOL 显式开启
# （单轮并行工具调用量超过该值的轨迹由 mini_agent_mask 的 parallel_tool cohort 做 loss-mask；不设则不启用该 cohort）
if [ -n "${MAX_PARALLEL_TOOL:-}" ]; then
  GRPO_ARGS+=(--max-parallel-tool "${MAX_PARALLEL_TOOL}")
fi

# --max-think-chars 由 train-*.sh 通过 MAX_THINK_CHARS 显式开启
# （单轮“无 tool call”的 <think> 字符数超过该值的轨迹由 mini_agent_mask 的 giant_think cohort 做 loss-mask；不设则不启用该 cohort）
if [ -n "${MAX_THINK_CHARS:-}" ]; then
  GRPO_ARGS+=(--max-think-chars "${MAX_THINK_CHARS}")
fi

# --use-tis 是布尔开关，默认关闭；由 train-*.sh 通过 USE_TIS=1 显式开启
if [ "${USE_TIS:-0}" = "1" ]; then
  GRPO_ARGS+=(--use-tis)
fi

# --get-rollout-logprobs 是布尔开关，默认关闭；由 train-*.sh 通过 GET_ROLLOUT_LOGPROBS=1 显式开启
# 数据采集开关：让 rollout engine 采集 logprob 并挂到 sample，与 --use-rollout-logprobs 配套
if [ "${GET_ROLLOUT_LOGPROBS:-0}" = "1" ]; then
  GRPO_ARGS+=(--get-rollout-logprobs)
fi

# --use-rollout-logprobs 是布尔开关，默认关闭；由 train-*.sh 通过 USE_ROLLOUT_LOGPROBS=1 显式开启
# 与 --use-tis 互斥（arguments.py 中有 assert），开启后 PPO 的 old_log_probs 直接用 rollout engine 的 logprobs
if [ "${USE_ROLLOUT_LOGPROBS:-0}" = "1" ]; then
  GRPO_ARGS+=(--use-rollout-logprobs)
fi

# --get-mismatch-metrics 是布尔开关，默认关闭；由 train-*.sh 通过 GET_MISMATCH_METRICS=1 显式开启
# 触发 tis_func 调度（必须配 --custom-tis-function-path），用于 icepop / 自定义 mismatch 修正
if [ "${GET_MISMATCH_METRICS:-0}" = "1" ]; then
  GRPO_ARGS+=(--get-mismatch-metrics)
fi

# --custom-tis-function-path 由 train-*.sh 通过 CUSTOM_TIS_FUNCTION_PATH 显式开启，不设置则走 vanilla_tis_function
if [ -n "${CUSTOM_TIS_FUNCTION_PATH:-}" ]; then
  GRPO_ARGS+=(--custom-tis-function-path "${CUSTOM_TIS_FUNCTION_PATH}")
fi

# --tis-clip / --tis-clip-low：TIS 与 icepop 共用的 clip 区间（不设则用代码默认 2.0 / 0）
if [ -n "${TIS_CLIP:-}" ]; then
  GRPO_ARGS+=(--tis-clip "${TIS_CLIP}")
fi
if [ -n "${TIS_CLIP_LOW:-}" ]; then
  GRPO_ARGS+=(--tis-clip-low "${TIS_CLIP_LOW}")
fi

# --kpop-phi / --kpop-reweight：KPop 专用（custom-tis-function-path 指向 kpop_function 时生效）
# phi 为对称二元 KL 阈值（nats），不设则用代码默认 0.1；KPOP_REWEIGHT=1 开启「mask + IS 重加权」语义
if [ -n "${KPOP_PHI:-}" ]; then
  GRPO_ARGS+=(--kpop-phi "${KPOP_PHI}")
fi
if [ "${KPOP_REWEIGHT:-0}" = "1" ]; then
  GRPO_ARGS+=(--kpop-reweight)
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

# --calculate-per-token-loss 是布尔开关，默认关闭（per sample loss）；由 train-*.sh 通过 CALCULATE_PER_TOKEN_LOSS=1 显式开启（改为 per token loss）
if [ "${CALCULATE_PER_TOKEN_LOSS:-0}" = "1" ]; then
  GRPO_ARGS+=(--calculate-per-token-loss)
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

   --sglang-ep-size "${SGLANG_EP_SIZE:-1}"
   --sglang-moe-a2a-backend "${SGLANG_MOE_A2A_BACKEND:-deepep}"
   --sglang-deepep-mode "${SGLANG_DEEPEP_MODE:-auto}"

   --sglang-max-running-requests 256
   --sglang-served-model-name kwaipilot_model
   --sglang-tool-call-parser qwen3_coder
   --sglang-chat-template "${CHAT_TEMPLATE}"
   --sglang-server-concurrency 256
)

# --sglang-enable-dp-attention 是布尔开关，由 train-*.sh 通过 SGLANG_ENABLE_DP_ATTENTION=1 开启
# 仅当开启 dp-attention 时才传 --sglang-dp-size
if [ "${SGLANG_ENABLE_DP_ATTENTION:-0}" = "1" ]; then
  SGLANG_ARGS+=(--sglang-enable-dp-attention)
  SGLANG_ARGS+=(--sglang-dp-size "${SGLANG_DP_SIZE}")
fi

# --sglang-enable-dp-lm-head 是布尔开关，由 train-*.sh 通过 SGLANG_ENABLE_DP_LM_HEAD=1 开启
if [ "${SGLANG_ENABLE_DP_LM_HEAD:-0}" = "1" ]; then
  SGLANG_ARGS+=(--sglang-enable-dp-lm-head)
fi

# MTP 推测解码相关参数，默认关闭，由 train-*.sh 通过 USE_SPECULATIVE=1 显式开启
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

# --moe-token-dispatcher-type flex 仅 MoE 模型需要，默认关闭，由 train-*.sh 通过 USE_MOE_FLEX_DISPATCHER=1 显式开启
if [ "${USE_MOE_FLEX_DISPATCHER:-0}" = "1" ]; then
  MISC_ARGS+=(--moe-token-dispatcher-type flex)
fi

# =============================================================================
# [TRITON-CACHE] --train-env-vars：把 Triton/FLA 相关环境变量注入「训练 actor 进程」
#
# 三类 env，缺一不可：
#   1) ENABLE_PACKED_TOKEN_PADDING=1 —— 打开 data.py:79 的大 pad 分支。
#      ★本仓库(krl/slime)的 padding 受此开关 gate，不设则那段不执行、shape 不收敛，
#        cache 命中率崩。这是 cache 生效的前提，必须注入。
#   2) TRITON_CACHE_DIR —— 指向 restore/fill 用的本地 /tmp 目录，编译命中/落盘都用它。
#   3) FLA / autotune 缓存开关 —— 让 FLA 与 autotune 结果也进 cache，restore 连调优都免。
# 仅 cache 模式（非 off）追加，off 模式不传 → 与原 run-grpo.sh 完全一致。
# 注：pad 的「档数粒度」由 --data-pad-size-multiplier 决定（见 PERF_ARGS），与此处开关配套。
# =============================================================================
TRAIN_EXTRA_ARGS=()
if [ "${TRITON_CACHE_MODE:-off}" != "off" ] && [ -n "${TRITON_CACHE_LOCAL_DIR:-}" ]; then
  TRITON_TRAIN_ENV_JSON="{\"ENABLE_PACKED_TOKEN_PADDING\":\"1\",\"FLA_CACHE_RESULTS\":\"1\",\"FLA_CONV_BACKEND\":\"triton\",\"TRITON_CACHE_DIR\":\"${TRITON_CACHE_LOCAL_DIR}\",\"TRITON_CACHE_AUTOTUNING\":\"1\",\"TRITON_PRINT_AUTOTUNING\":\"0\",\"RAY_DEDUP_LOGS\":\"0\"}"
  # ★用字面单引号包住 JSON：本命令最终整体塞进 tmux 单字符串里被 sh -c 二次解析，
  #   裸 {..,..,..} 会触发 bash 花括号展开 + 引号去除，把 JSON 拆成 'ENABLE_PACKED_TOKEN_PADDING:1' 等碎片。
  #   外层单引号在二次解析时保护它不被展开/分裂。
  TRAIN_EXTRA_ARGS+=(--train-env-vars "'${TRITON_TRAIN_ENV_JSON}'")
  echo "[TRITON-CACHE] inject --train-env-vars: ${TRITON_TRAIN_ENV_JSON}"
fi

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
    \"PYTHONPATH\": \"/share/internal/megatron-internal/:/share/internal/sglang-internal/python:/usr/local/cuda-13.0/lib64/:${KRL_DIR}:\${PYTHONPATH}\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"MASK_ATTN_ENABLE\": \"0\",
    \"TORCH_CUDA_ARCH_LIST\": \"9.0\",
    \"NCCL_NVLS_ENABLE\": \"${HAS_NVLINK}\",
    \"WANDB_RUN_ID\": \"${WANDB_RUN_ID}\"
  }
}"

# =============================================================================
# Debug 开关（由 train-*.sh 通过环境变量开启，默认全部关闭，按需组合）
#   - DEBUG_ROLLOUT_ONLY=1   只跑 SGLang + rollout，不起 Megatron actor
#   - DEBUG_TRAIN_ONLY=1     跳过 SGLang，只跑训练侧
#   - DEBUG_ROLLOUT_ONLY / DEBUG_TRAIN_ONLY 不能同时为 1
# =============================================================================
DEBUG_ARGS=()

if [ "${DEBUG_ROLLOUT_ONLY:-0}" = "1" ]; then
  DEBUG_ARGS+=(--debug-rollout-only)
fi

if [ "${DEBUG_TRAIN_ONLY:-0}" = "1" ]; then
  DEBUG_ARGS+=(--debug-train-only)
fi

if [ -n "${DUMP_DETAILS:-}" ]; then
  DEBUG_ARGS+=(--dump-details "${DUMP_DETAILS}")
fi

if [ -n "${SAVE_DEBUG_ROLLOUT_DATA:-}" ]; then
  DEBUG_ARGS+=(--save-debug-rollout-data "${SAVE_DEBUG_ROLLOUT_DATA}")
fi

if [ -n "${LOAD_DEBUG_ROLLOUT_DATA:-}" ]; then
  DEBUG_ARGS+=(--load-debug-rollout-data "${LOAD_DEBUG_ROLLOUT_DATA}")
fi

if [ -n "${LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE:-}" ]; then
  DEBUG_ARGS+=(--load-debug-rollout-data-subsample "${LOAD_DEBUG_ROLLOUT_DATA_SUBSAMPLE}")
fi

echo "[DEBUG] DEBUG_ARGS=${DEBUG_ARGS[*]:-<empty, running as normal training>}"

# =============================================================================
# 日志文件准备
# =============================================================================
TIMESTAMP=$(date +"%m%d-%H%M%S")
LOG_DIR="${LOG_DIR:-/share/agentic-rl-logs}"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${TIMESTAMP}_train.log"

# =============================================================================
# 提交 Ray Job 执行训练脚本（tmux 中运行，不阻塞后续操作）
# =============================================================================
tmux new-session -d -s train_job \
  "/opt/xray/deps/ray job submit --address='http://127.0.0.1:8265' \
   --runtime-env-json='${RUNTIME_ENV_JSON}' \
   -- python3 train.py \
   --actor-num-nodes '${NUM_NODES}' \
   --actor-num-gpus-per-node 8 \
   --colocate \
   ${MODEL_ARGS[*]} \
   ${CKPT_ARGS[*]} \
   ${ROLLOUT_ARGS[*]} \
   ${KWAI_ENV_ARGS[*]} \
   ${OPTIMIZER_ARGS[*]} \
   ${GRPO_ARGS[*]} \
   ${WANDB_ARGS[*]} \
   ${PERF_ARGS[*]} \
   ${EVAL_ARGS[*]} \
   ${SGLANG_ARGS[*]} \
   ${MISC_ARGS[*]} \
   ${TRAIN_EXTRA_ARGS[*]} \
   ${DEBUG_ARGS[*]} 2>&1 | tee '${LOG_FILE}'"

echo "Ray Job 已在 tmux 'train_job' 中提交"
echo "  训练日志: ${LOG_FILE}"

# =============================================================================
# 启动 KwaiEnv Agent Server（在独立 tmux 中运行）
# =============================================================================
KWAIENV_DIR="${KwaiEnv_DIR:-/share/luoyongle/kwai-env}"
AGENT_SERVER_LOG="${LOG_DIR}/${TIMESTAMP}_server.log"
tmux new-session -d -s agent_server \
  "cd '${KWAIENV_DIR}' && python -m scripts.server.server 2>&1 | tee '${AGENT_SERVER_LOG}'"
echo "Agent server 已在 tmux 'agent_server' 中启动"
echo "  日志: ${AGENT_SERVER_LOG}"
