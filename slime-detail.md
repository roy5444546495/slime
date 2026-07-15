Memory Analysis
Log-probs / Logits 显存占用
RL 训练里最常见的 OOM 点之一就是 per-token log-probs 计算——在长序列 + 大词表场景下，fused cross-entropy 内部会在 fp32 中间 buffer 上爆显存。调用链见 Trainer → Loss Function 中 policy_loss_function 的第 2 步；以下聚焦关键参数与显存估算。

关键参数：--log-probs-chunk-size
定义：slime/utils/arguments.py:157，type=int, default=-1
消费：slime/backends/megatron_utils/loss.py:425 chunk_size = args.log_probs_chunk_size
默认 -1 表示不切块，整条序列一次性走 fused CE；长序列 + 大词表场景务必显式设一个正值（例如 1024 / 2048）。
显存估算
定义：S = 该 micro-batch 进入 fused CE 的 token 数、V_tp = vocab_size / TP_size（每个 TP rank 持有的词表分片）。当 micro-batch-size=1 且不开 CP 时，S = seq_len；开 CP 时 S = seq_len / cp_size。

单块 fp32 中间 buffer（就是报错那条）：

mem_fp32 = S · V_tp · 4 bytes
no-chunk 分支的峰值（同一时刻还叠着原始 logits + logits.clone() + fused CE 内部 fp32 中间量）：

peak ≈ S · V_tp · 8  B                       # 不算熵（bf16 logits + 1 次 clone + fp32 buffer）
peak ≈ S · V_tp · 14 B                       # with_entropy=True（额外 clone + entropy 内部 fp32）
以 V_tp = 124160 为例（Qwen 系列、TP 切完后的典型词表分片大小），几个 seq_len 的估算：

seq_len (S)	仅 fp32 buffer	no-chunk 峰值（无熵）	no-chunk 峰值（含熵）
15 000	~6.94 GiB	~13.9 GiB	~24.3 GiB
20 000	~9.25 GiB	~18.5 GiB	~32.4 GiB
25 000	~11.56 GiB	~23.1 GiB	~40.5 GiB
30 000	~13.88 GiB	~27.8 GiB	~48.6 GiB
一张 80 GiB 的卡还要同时塞模型权重、优化器状态分片、activation、grad buffer，长序列下光这一步就能顶穿。

开 chunk 后的峰值：fp32 buffer 降到 chunk_size · V_tp · 4 B，例如 chunk_size=2048, V_tp=124160 → ~0.95 GiB，基本可控。

缓解手段（按代价从小到大）
显式设置 --log-probs-chunk-size（例如 1024 / 2048），走 chunk 分支。
仅在必要时开熵（with_entropy），熵路径还有一次 logits.clone() — ppo_utils.py:672。
排查同卡残留进程（例如 sglang offload 未干净），nvidia-smi 确认实际可用显存。
降 --max-tokens-per-gpu / micro-batch，或设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 缓解碎片。 

[
slime 内置的 debug 开关（最高性价比）
slime 已经把 RL pipeline 拆成「rollout / train」两段可独立跑的管道，靠以下四个 flag 组合（全部定义在 add_debug_arguments — slime/utils/arguments.py:1100）：

Flag	作用	适用场景
--debug-rollout-only	只跑 rollout（不起训练 actor），见 arguments.py:1401、rollout.py:488	验证数据生成、奖励函数、过滤器；不需要 Megatron
--debug-train-only	只跑训练（不起 SGLang），见 arguments.py:1402、placement_group.py:83	复现训练侧 loss/反向/优化器 bug
--save-debug-rollout-data / --save-debug-train-data	把 Sample 列表和 rollout_data dump 成 .pt（train_dump_utils.py:9、rollout.py:637）	把线上一轮数据落盘，供离线回放
--load-debug-rollout-data	直接从 .pt 读回 rollout，跳过 SGLang 整个链路（rollout.py:569、arguments.py:1618 会自动置 debug_train_only=True）	最重要：离线复现训练问题，秒级启动
--dump-details	一键同时开启上面两个 save（arguments.py:1614-1616）	一次性保全现场
推荐的两步调试范式：

# 步骤 1：线上跑一次，把 rollout 数据 dump 下来（只加两行参数）
--dump-details /tmp/slime_dump  

# 步骤 2：后续所有训练侧改动，直接回放，不再起 sglang
--load-debug-rollout-data /tmp/slime_dump/rollout_data/{rollout_id}.pt \
--load-debug-rollout-data-subsample 0.1   # 只用 10% 数据，迭代更快
Dump 落盘点参考：

rollout 侧：RolloutManager._save_debug_rollout_data — slime/ray/rollout.py:637
训练侧：save_debug_train_data — slime/utils/train_dump_utils.py:9（被 actor.py:494 调用）

]

[


]
/Users/roy/Desktop/Kwai-RL/slime/3-single-turn-thinking.md

[
    reinforce vs grpo 
    /Users/roy/Desktop/Kwai-RL/slime/6-reinforce.md
]