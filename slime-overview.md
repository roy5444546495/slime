# slime 训练全链路

> 以 slime v0.3.0（`v0.3.0-38-geae4eabb`）代码为准。全文分三段：Overview 讲入口、编排与 GPU 切分；Rollout 覆盖从采样到把训练数据交付训练侧的全过程；Train 覆盖从训练侧拿到数据、反传梯度、再把权重写回推理引擎的全过程。所有代码位置均以 v0.3.0 为准。

## 目录

- [Overview](#overview)
  - [The Only Training Loop](#the-only-training-loop)
- [Init](#init)
  - [GPU Allocation: One PACK Group, Three Roles](#gpu-allocation-one-pack-group-three-roles)
  - [Rollout Components: RolloutManager and SGLang Engines](#rollout-components-rolloutmanager-and-sglang-engines)
  - [Train Components: Ray Actor and Initialization](#train-components-ray-actor-and-initialization)
  - [The Handoff at a Glance](#the-handoff-at-a-glance)
- [Rollout](#rollout)
  - [Sampling, Reward, Packing](#sampling-reward-packing)
  - [Evaluation](#evaluation)
  - [Handoff to Training: Pause + Offload](#handoff-to-training-pause--offload)
- [Train](#train)
  - [Train Actor](#train-actor)
    - [Micro-batch Scheduling](#micro-batch-scheduling)
    - [Log-Prob Recompute](#log-prob-recompute)
    - [Advantages and Returns](#advantages-and-returns)
    - [Forward + Backward](#forward--backward)
      - [Policy Loss](#policy-loss)
  - [Train Critic](#train-critic)
  - [Checkpoint and Weight Snapshots](#checkpoint-and-weight-snapshots)
- [Weight Sync Back to SGLang](#weight-sync-back-to-sglang)
- [Resume Generation: onload_kv + continue_generation](#resume-generation-onload_kv--continue_generation)
- [Off-Policy Correction](#off-policy-correction)
  - [The Shared Contract](#the-shared-contract)
  - [IcePop vs KPop](#icepop-vs-kpop)
  - [Selecting KPop](#selecting-kpop)

---

## Overview

slime 一次训练 = 一次性建好资源，然后在唯一的 rollout 循环里反复走「采样 → 训练 → 写回权重 → 恢复采样」。下面各章按这个顺序展开：

<pre>
train(args)
  ├─ setup:  create_placement_groups → rollout_manager → training_models → 首次 update_weights   — 见 <a href="#init">Init</a>
  └─ for rollout_id in range(...):        — 唯一的训练循环
       ├─ <a href="#rollout">Rollout</a>            generate: 采样 + reward + 打包 → Ray Box
       ├─ <a href="#handoff-to-training-pause--offload">Pause + Offload</a>    (if offload_rollout) 推理让出 GPU
       ├─ <a href="#train">Train</a>              async_train: 一步 Megatron 训练
       ├─ <a href="#weight-sync-back-to-sglang">Weight Sync</a>        update_weights: 新权重 → SGLang
       └─ <a href="#resume-generation-onload_kv--continue_generation">Resume</a>             onload_kv + continue_generation
</pre>

本章讲入口与唯一的训练循环；循环前的一次性资源建立见 [Init](#init)，循环内各阶段见后续 Rollout / Train / Weight Sync / Resume 各章。

### The Only Training Loop

整个训练由 [train.py](train.py) 拉起，唯一的训练循环位于 [train.py:91](train.py#L91)。`train(args)`（[train.py:37](train.py#L37)）先一次性切好 GPU、拉起推理引擎与训练模型，把训练权重推给 SGLang，然后进入 rollout 循环。一次 rollout 周期内的调用顺序如下：

<pre>
<a href="train.py#L37">train</a>(args)
  ├─ <a href="slime/ray/placement_group.py#L119">create_placement_groups</a>(args)                       — PACK 策略, 一次性占满 GPU
  ├─ init_tracking(args)
  ├─ <a href="slime/ray/placement_group.py#L214">create_rollout_manager</a>(args, pgs["rollout"])          — 构造 RolloutManager + 计算 num_rollout
  ├─ <a href="slime/ray/placement_group.py#L150">create_training_models</a>(args, pgs, rollout_manager)    — 构造 actor / critic Ray group
  ├─ actor_model.<a href="slime/ray/actor_group.py#L144">update_weights</a>()                        — 首次同步训练权重到 SGLang
  └─ for rollout_id in range(args.start_rollout_id, args.num_rollout):
       ├─ rollout_manager.<a href="slime/ray/rollout.py#L613">generate</a>.remote(rollout_id)      — 采样 + reward + 打包
       ├─ if offload_rollout: <a href="slime/ray/rollout.py#L655">pause_generation</a>() + <a href="slime/ray/rollout.py#L646">offload</a>()  — 关闭新请求, 让出推理显存
       ├─ actor_model.<a href="slime/ray/actor_group.py#L120">async_train</a>(rollout_id, ref)        — Megatron 训练一次
       ├─ offload_train()                                    — 训练侧显存让位
       ├─ if offload_rollout: <a href="slime/ray/rollout.py#L670">onload_weights</a>()             — 唤回推理权重显存
       ├─ actor_model.<a href="slime/ray/actor_group.py#L144">update_weights</a>()                      — 训练权重 → SGLang
       └─ if offload_rollout: <a href="slime/ray/rollout.py#L674">onload_kv</a>() + <a href="slime/ray/rollout.py#L665">continue_generation</a>()  — 恢复 KV / CUDA graph 并放行采样
</pre>

循环的三处结构要点。第一，暂停与显存让位由 `--offload-rollout` 决定：只有开启时才 `pause_generation → offload`，训练后再 `onload_weights → update_weights → onload_kv → continue_generation`（[train.py:97-127](train.py#L97-L127)）。第二，显存唤回分为 `onload_weights`（只唤回权重）与 `onload_kv`（唤回 KV cache 与 CUDA graph）两步，卡在 `update_weights` 前后。第三，`create_rollout_manager` 返回 `(rollout_manager, num_rollout_per_epoch)` 二元组（[placement_group.py:236](slime/ray/placement_group.py#L236)），`num_rollout` 由 `num_rollout_per_epoch * num_epoch` 反推。循环结束后 `rollout_manager.dispose()`（[train.py:132](train.py#L132)）回收资源。

---

## Init

循环开始前，`train(args)` 一次性建好所有资源：切分 GPU、拉起推理侧的 `RolloutManager` 与 SGLang 引擎、拉起训练侧的 actor group，最后做一次权重同步。这些都只跑一次，之后才进入 rollout 循环。

<pre>
Init (循环前, 只跑一次)
  ├─ <a href="slime/ray/placement_group.py#L119">create_placement_groups</a>      — 1 个 PACK group 切给 3 个角色   — <a href="#gpu-allocation-one-pack-group-three-roles">GPU Allocation</a>
  ├─ <a href="slime/ray/placement_group.py#L214">create_rollout_manager</a>       — router + N 个 SGLang engine    — <a href="#rollout-components-rolloutmanager-and-sglang-engines">RolloutManager and SGLang Engines</a>
  ├─ <a href="slime/ray/placement_group.py#L150">create_training_models</a>       — RayTrainGroup 拉起 actors       — <a href="#train-components-ray-actor-and-initialization">Ray Actor and Initialization</a>
  └─ actor_model.<a href="slime/ray/actor_group.py#L144">update_weights</a>()  — 首次权重同步到 SGLang
</pre>

### GPU Allocation: One PACK Group, Three Roles

GPU 资源由 [_create_placement_group](slime/ray/placement_group.py#L41) 一次性创建，`strategy="PACK"`（[placement_group.py:47](slime/ray/placement_group.py#L47)）把所有 bundle 尽量塞进同一批节点。创建后按 [sort_key](slime/ray/placement_group.py#L20) 排序——先按节点 IP 的数值分段、再按 GPU id——得到稳定的 bundle 顺序，再切给 actor / critic / rollout 三个角色。

切分方式由 [_get_placement_group_layout](slime/ray/placement_group.py#L99) 决定，它返回 `(num_gpus, rollout_offset)` 两个数：

- **colocate 模式**（[placement_group.py:113-114](slime/ray/placement_group.py#L113-L114)）：`return actor_num_gpus, 0`。`rollout_offset=0`，rollout 与 actor 共用同一组 bundle，仅靠 [offload / wake_up](slime/ray/actor_group.py#L148-L152) 与推理侧的 `offload / onload` 切换显存占用。
- **分离部署**（[placement_group.py:116](slime/ray/placement_group.py#L116)）：`return actor_num_gpus + rollout_num_gpus, actor_num_gpus`。`rollout_offset=actor_num_gpus`，rollout 占用排序后的尾部 bundle（[placement_group.py:126-127](slime/ray/placement_group.py#L126-L127) 的 `[rollout_offset:]`）。

`use_critic` 时 critic 复用 actor 的 bundle（[placement_group.py:134](slime/ray/placement_group.py#L134)）。训练侧的 Ray group 由 [allocate_train_group](slime/ray/placement_group.py#L139) 以 `num_gpus_per_actor=0.4` 构造，把逻辑 GPU 让给推理引擎共存。

### Rollout Components: RolloutManager and SGLang Engines

`RolloutManager`（[rollout.py:480](slime/ray/rollout.py#L480)）是一个 Ray Actor，以 `num_cpus=1, num_gpus=0` 调度（[placement_group.py:218-219](slime/ray/placement_group.py#L218-L219)），常驻 CPU。它对外暴露 `generate / eval / save / load / offload / onload / pause_generation / continue_generation / onload_weights / onload_kv / dispose` 等接口。

<pre>
RolloutManager.<a href="slime/ray/rollout.py#L483">__init__</a>(args, pg)
  ├─ self.generate_rollout      = load_function(<a href="slime/utils/arguments.py#L314">rollout_function_path</a>)   — 默认 sglang_rollout.generate_rollout
  ├─ self.eval_generate_rollout = load_function(eval_function_path)     — 默认回落到 rollout_function_path
  ├─ load_function(custom_reward_post_process_path)                     — 可选, 见下
  └─ <a href="slime/ray/rollout.py#L1161">start_rollout_servers</a>(args, pg)                             — 起 router + N 个 SGLang engine
       ├─ <a href="slime/ray/rollout.py#L1091">_start_router</a>(args)                                     — 每个模型一个 sglang_router
       └─ ServerGroup.<a href="slime/ray/rollout.py#L158">start_engines</a>(...)                          — 每个 engine 一个 Ray actor 包 SGLangEngine
</pre>

引擎与路由分层为 `ServerGroup` 与 `RolloutServer`。`__init__` 调用 [start_rollout_servers](slime/ray/rollout.py#L1161)（[rollout.py:509](slime/ray/rollout.py#L509)），后者内部起路由并逐个拉起引擎。一个 `RolloutServer` 代表挂在同一个路由后的一个模型，内含一个或多个 `ServerGroup`，每个 group 用 [start_engines](slime/ray/rollout.py#L158) 把 `SGLangEngine` 包成 Ray actor（[rollout.py:189](slime/ray/rollout.py#L189)）并异步 `init`。路由由 [_start_router](slime/ray/rollout.py#L1091) 以守护进程方式拉起 `sglang_router`（[rollout.py:1191](slime/ray/rollout.py#L1191) 调用）。

每个 SGLang engine 是独立 HTTP 服务进程，由 [SGLangEngine.init](slime/backends/sglang_utils/sglang_engine.py#L140) → [_init_normal](slime/backends/sglang_utils/sglang_engine.py#L207) 启动；后续控制面操作（更新权重、清缓存、profile）走 [_make_request](slime/backends/sglang_utils/sglang_engine.py#L242) 这条 HTTP 通道，而 `pause_generation / continue_generation / flush_cache` 直接发各自的 HTTP POST。

供权重回写取用的引擎句柄由 [get_updatable_engines_and_lock](slime/ray/rollout.py#L595) 返回，一并给出 engines、锁、新增引擎数与 GPU 偏移。

### Train Components: Ray Actor and Initialization

`RayTrainGroup`（[actor_group.py:10](slime/ray/actor_group.py#L10)）是训练侧的 Ray actor 容器，把 `world_size` 个 `MegatronTrainRayActor` 按 placement group 排好序拉起，每个 actor 占 1 张 GPU。

<pre>
<a href="slime/ray/actor_group.py#L46">RayTrainGroup._allocate_gpus_for_actor</a>(pg, num_gpus_per_actor)
  ├─ env_vars: NCCL_CUMEM_ENABLE=0 (<a href="slime/ray/actor_group.py#L56">:56</a>), NOSET_VISIBLE_DEVICES (<a href="slime/ray/actor_group.py#L58">:58</a>),
  │            offload_train 且 backend==megatron ⇒ LD_PRELOAD=torch_memory_saver hook (<a href="slime/ray/actor_group.py#L80">:80</a>)
  └─ for rank in range(world_size):
       <a href="slime/backends/megatron_utils/actor.py#L49">MegatronTrainRayActor</a>.options(num_gpus=1).remote(...)
</pre>

`MegatronTrainRayActor.init`（[actor.py:49](slime/backends/megatron_utils/actor.py#L49)）完成：`monkey_patch_torch_dist` 后注册 torch.dist 与 Gloo group、读取 HF config / tokenizer（[actor.py:100-101](slime/backends/megatron_utils/actor.py#L100-L101)）、把 `dp_size` 写入 `train_parallel_config`（[:122-123](slime/backends/megatron_utils/actor.py#L122-L123)）、配 `torch_memory_saver` 显存余量（[:106-109](slime/backends/megatron_utils/actor.py#L106-L109)）、调用 [initialize_model_and_optimizer](slime/backends/megatron_utils/model.py#L903) 构造模型与优化器，并通过 `weights_backuper`（[actor.py:136](slime/backends/megatron_utils/actor.py#L136)）保存初始 `actor` 权重的 CPU 副本（[:145](slime/backends/megatron_utils/actor.py#L145)）。`weights_backuper` 是 [TensorBackuper](slime/utils/tensor_backper.py#L10) 的实例。加载 ref / load / hf-checkpoint 各路径的职责与冷启动/续训分叉见 [Checkpoint and Weight Snapshots](#checkpoint-and-weight-snapshots)。

init 完成后主循环还会先做一次 `update_weights` 把初始权重推给 SGLang，再进入循环——循环里第一步是 `generate`（[Rollout](#rollout) 章），`pause + offload` 在其后。

### The Handoff at a Glance

Rollout 侧的产物是一组按 DP rank 切好的 `Box`（`ray.put` 后的对象引用），主循环 fan-out 给每个训练 actor；训练侧的产物是一版新权重，经 `update_weights` 写回推理引擎。两侧共享 GPU，靠 `torch_memory_saver` 的 pause / resume 做显存接力。完整时序按 [Rollout](#rollout) → [Train](#train) → [Weight Sync](#weight-sync-back-to-sglang) → [Resume](#resume-generation-onload_kv--continue_generation) 逐章展开。

---

## Rollout

Rollout 侧由常驻 CPU 的 `RolloutManager` 统管（其构造见 [Init](#rollout-components-rolloutmanager-and-sglang-engines)）。循环内它做两件事：`generate` 采样+打分+打包出训练数据，`eval` 按数据集评测；一轮结束后由 `pause + offload` 把 GPU 让给训练。

<pre>
RolloutManager (per rollout_id)
  ├─ generate: 采样 → reward → group 归一化 → DP 切分     — <a href="#sampling-reward-packing">Sampling, Reward, Packing</a>
  ├─ eval:     按数据集分组生成 → reward_key 打分 → 写 tracking  — <a href="#evaluation">Evaluation</a>
  └─ handoff:  pause_generation + offload (推理让出 GPU)  — <a href="#handoff-to-training-pause--offload">Handoff to Training</a>
</pre>

### Sampling, Reward, Packing

`rollout_manager.generate(rollout_id)`（[rollout.py:613](slime/ray/rollout.py#L613)）的全过程如下：

<pre>
<a href="slime/ray/rollout.py#L613">RolloutManager.generate</a>(rollout_id)
  ├─ <a href="slime/ray/rollout.py#L718">_get_rollout_data</a>(rollout_id)                                           — 调 rollout 函数, 拿 list[Sample]
  │    └─ <a href="slime/rollout/base_types.py#L19">call_rollout_fn</a>(<a href="slime/rollout/sglang_rollout.py#L823">generate_rollout</a>, args, ...)                — ★ --rollout-function-path 可整体替换
  │         └─ <a href="slime/rollout/sglang_rollout.py#L569">generate_rollout_async</a>(args, rollout_id, data_source)
  │              ├─ dynamic_filter = load_function(<a href="slime/utils/arguments.py#L428">dynamic_sampling_filter_path</a>)  — ★ 可选, 按 group keep/drop
  │              ├─ state.<a href="slime/rollout/sglang_rollout.py#L227">submit_generate_tasks</a>(samples)                      — 按 group 异步提交
  │              │    └─ <a href="slime/rollout/sglang_rollout.py#L401">generate_and_rm_group</a>(args, group, ...)
  │              │         ├─ for s in group: <a href="slime/rollout/sglang_rollout.py#L331">generate_and_rm</a>(args, s, ...)
  │              │         │    ├─ if <a href="slime/utils/arguments.py#L472">custom_generate_function_path</a>:            — ★ 替换 generate
  │              │         │    │    else: <a href="slime/rollout/sglang_rollout.py#L243">generate</a>(args, sample, sampling_params) — POST /generate
  │              │         │    ├─ if <a href="slime/utils/arguments.py#L1519">group_rm</a>: return sample                    — ★ 推迟到 group 级别
  │              │         │    └─ else: <a href="slime/rollout/rm_hub/__init__.py#L55">async_rm</a>(args, sample)
  │              │         │              └─ if <a href="slime/utils/arguments.py#L1528">custom_rm_path</a>: custom_rm_func(...)     — ★ 替换 RM
  │              │         │                 else: 按 rm_type 分发
  │              │         └─ if group_rm: <a href="slime/rollout/rm_hub/__init__.py#L69">batched_async_rm</a>(args, group)      — group 级 RM 入口
  │              ├─ over-sampling + <a href="slime/utils/arguments.py#L428">dynamic_filter</a>                             — 收满 rollout_batch_size
  │              ├─ if <a href="slime/utils/arguments.py#L1634">rollout_sample_filter_path</a>: 收齐后再过滤 data       — ★
  │              └─ if <a href="slime/utils/arguments.py#L1646">rollout_all_samples_process_path</a>: 处理含丢弃样本的全集 — ★
  ├─ <a href="slime/ray/rollout.py#L769">_post_process_rewards</a>(data)                                            — group 归一化
  ├─ <a href="slime/ray/rollout.py#L796">_convert_samples_to_train_data</a>(data)                                   — Sample → train_data dict
  └─ <a href="slime/ray/rollout.py#L910">_split_train_data_by_dp</a>(data)                                          — 按 DP 切分, ray.put 成 Box
</pre>

`call_rollout_fn`（[base_types.py:19](slime/rollout/base_types.py#L19)）是 rollout 函数的统一入口，把返回值包成 `RolloutFnTrainOutput` / `RolloutFnEvalOutput`。

上面标 ★ 的所有扩展参数都是 slime 主线自带的正式 CLI 参数。它们的定义与注入点集中如下：

| 参数 | 定义（arguments.py） | 注入点 | 作用 |
|------|------|--------|------|
| `--rollout-function-path` | [314](slime/utils/arguments.py#L314) | [rollout.py:492](slime/ray/rollout.py#L492) | 整体替换 rollout 函数（默认 `slime.rollout.sglang_rollout.generate_rollout`） |
| `--custom-generate-function-path` | [472](slime/utils/arguments.py#L472) | [sglang_rollout.py:358](slime/rollout/sglang_rollout.py#L358) | 替换默认 `generate(...)`，走自定义采样 / 工具调用 |
| `--group-rm` | [1519](slime/utils/arguments.py#L1519) | [sglang_rollout.py:344](slime/rollout/sglang_rollout.py#L344),[:434](slime/rollout/sglang_rollout.py#L434) | 把 RM 从单样本推迟到整组 |
| `--custom-rm-path` | [1528](slime/utils/arguments.py#L1528) | [rm_hub/__init__.py:56](slime/rollout/rm_hub/__init__.py#L56),[:99](slime/rollout/rm_hub/__init__.py#L99) | 替换 rule-based RM 分派 |
| `--dynamic-sampling-filter-path` | [428](slime/utils/arguments.py#L428) | [sglang_rollout.py:590](slime/rollout/sglang_rollout.py#L590) | 按 group keep/drop，不通过则继续采样 |
| `--rollout-sample-filter-path` | [1634](slime/utils/arguments.py#L1634) | [sglang_rollout.py:689](slime/rollout/sglang_rollout.py#L689) | 收齐 `rollout_batch_size` 后再过滤 |
| `--rollout-all-samples-process-path` | [1646](slime/utils/arguments.py#L1646) | [sglang_rollout.py:694](slime/rollout/sglang_rollout.py#L694) | 处理含被丢弃样本在内的全集 |
| `--custom-reward-post-process-path` | [1538](slime/utils/arguments.py#L1538) | [rollout.py:770](slime/ray/rollout.py#L770) | 替换默认 group 归一化 / 标 `remove_sample` |

`Sample` 是数据载体（[types.py:8](slime/utils/types.py#L8)）。生成阶段写入 `tokens`（[types.py:24](slime/utils/types.py#L24)）、`response`（[:28](slime/utils/types.py#L28)）、`response_length`（[:29](slime/utils/types.py#L29)）、`reward`（[:31](slime/utils/types.py#L31)）；reward 阶段由 [async_rm](slime/rollout/rm_hub/__init__.py#L55) 按 `rm_type`（[rm_hub/__init__.py:61](slime/rollout/rm_hub/__init__.py#L61)）分发到 `remote_rm / deepscaler / dapo / math / f1 / gpqa / ifbench / random` 之一。rm_hub 支持 `random` 类型（[:86](slime/rollout/rm_hub/__init__.py#L86)）和 `boxed_` 前缀剥离逻辑（[:64-66](slime/rollout/rm_hub/__init__.py#L64-L66)）。

`_post_process_rewards`（[rollout.py:769](slime/ray/rollout.py#L769)）在 `advantage_estimator` 为 `grpo / gspo / reinforce_plus_plus_baseline` 且 `rewards_normalization` 开启时（[rollout.py:774-777](slime/ray/rollout.py#L774-L777)），对每个 prompt 的样本做 group 内减均值（[:785-786](slime/ray/rollout.py#L785-L786)）。只有 `grpo / gspo` 在 `grpo_std_normalization` 开启时再除标准差（[:788-790](slime/ray/rollout.py#L788-L790)）；`reinforce_plus_plus_baseline` 减均值但不除标准差。自定义 filter 可通过 `--custom-reward-post-process-path` 注入，并在此把样本标记为 `remove_sample=True`。

`_convert_samples_to_train_data`（[rollout.py:796](slime/ray/rollout.py#L796)）把 Sample 列表展平为以 list 为单位的 dict，`loss_mask` 的处理是关键：

```python
# rollout.py:837-844
if sample.loss_mask is None:
    sample.loss_mask = [1] * sample.response_length
assert len(sample.loss_mask) == sample.response_length
if sample.remove_sample:
    sample.loss_mask = [0] * sample.response_length   # 全零 mask, 样本仍留在 batch 中
```

`remove_sample=True`（字段定义在 [types.py:36](slime/utils/types.py#L36)）不把样本从 batch 中剔除，而是把它的 `loss_mask` 全零。tokens、rewards 照旧入包，只是这条样本在损失计算时贡献为 0。这一点会在 Train 侧的 `compute_advantages_and_returns` 与 `loss_function` 中被传递使用。

打包完成后由 [_split_train_data_by_dp](slime/ray/rollout.py#L910) 按 DP rank 切分。`dp_size` 从 `self.train_parallel_config`（[rollout.py:922](slime/ray/rollout.py#L922)）读取。序列长度均衡划分与 micro-batch 打包逻辑抽在 [build_dp_schedule](slime/utils/dp_schedule.py#L82)（[rollout.py:926-932](slime/ray/rollout.py#L926-L932) 调用）。每个 DP rank 拿到的子 dict 经 `ray.put` 包成 `Box`（[rollout.py:966](slime/ray/rollout.py#L966)）返回主循环，主循环再 fan-out 给每个训练 actor。Box 承载的是 CPU 上的 list/tensor，不含 autograd 图，是跨进程传递的纯数据。

### Evaluation

`eval` 同样走 RolloutManager。`rollout_manager.eval(rollout_id)`（[rollout.py:629](slime/ray/rollout.py#L629)）经 `call_rollout_fn` 调用 `self.eval_generate_rollout`（默认由 `--eval-function-path` 决定，未设时回落到 `--rollout-function-path`）；默认实现 [eval_rollout](slime/rollout/sglang_rollout.py#L704) 按数据集分组生成、按 `reward_key` 打分，最终 [_log_eval_rollout_data](slime/ray/rollout.py#L1325) 写入 tracking。

### Handoff to Training: Pause + Offload

一轮 `generate` 结束后、进入训练前，主循环先让推理侧交出 GPU，这也是 Rollout 章的收尾、通往 [Train](#train) 的过渡。`pause_generation / continue_generation` 是 SGLang 提供的请求级开关，落实在 [SGLangEngine.pause_generation](slime/backends/sglang_utils/sglang_engine.py#L497)（POST `/pause_generation`）与 [continue_generation](slime/backends/sglang_utils/sglang_engine.py#L502)（POST `/continue_generation`）；主循环用它实现"采样 → 暂停 → 训练 → 更权重 → 恢复"的串行节拍。

若开启 `--offload-rollout`，主循环先 `pause_generation` 关闭新请求、等 in-flight 结束，再 `offload` 释放推理显存，把 GPU 让给训练：

<pre>
if offload_rollout:                                        — 训练前
  ├─ rollout_manager.<a href="slime/ray/rollout.py#L655">pause_generation</a>()               — 关闭新请求, 等 in-flight 结束
  └─ rollout_manager.<a href="slime/ray/rollout.py#L646">offload</a>()                        — 释放推理显存
</pre>

显存 tag（`GPU_MEMORY_TYPE_WEIGHTS / KV_CACHE / CUDA_GRAPH`）从 sglang 导入（[rollout.py:17](slime/ray/rollout.py#L17)）；`offload` 一次性释放全部三类，唤回时再分两步（见 [Weight Sync](#weight-sync-back-to-sglang) 与 [Resume Generation](#resume-generation-onload_kv--continue_generation)）。GPU 让出后，主循环调 `async_train` 进入 [Train](#train)。

---

## Train

训练侧的 actor group 在 [Init](#train-components-ray-actor-and-initialization) 已一次性拉起。本章讲**循环内的一步训练**：`generate` + `pause/offload`（[Rollout](#rollout) 章）之后，训练侧接过 GPU，`async_train` 扇出到每个 actor 的 `train`；`train` 按角色分派到 [Train Actor](#train-actor) 或 [Train Critic](#train-critic)，产出的新权重再交给 [Weight Sync](#weight-sync-back-to-sglang) 写回。

<pre>
Train (每个 rollout 周期, 在 generate + pause/offload 之后)
  └─ async_train → 每个 actor 的 train
       ├─ wake_up + _get_rollout_data          — 唤回训练显存 + Box → GPU
       └─ 按角色分派:
            ├─ <a href="#train-actor">train_actor</a>    (role != critic)
            └─ <a href="#train-critic">train_critic</a>   (use_critic)
</pre>

主循环里的 `actor_model.async_train(rollout_id, rollout_data_ref)`（[actor_group.py:120](slime/ray/actor_group.py#L120)）扇出到每个 actor 的 `train`，它是 actor / critic 共用的入口：

<pre>
<a href="slime/backends/megatron_utils/actor.py#L430">MegatronTrainRayActor.train</a>(rollout_id, rollout_data_ref, external_data)
  ├─ if offload_train: <a href="slime/backends/megatron_utils/actor.py#L236">wake_up</a>()                  — 把训练显存唤回
  ├─ <a href="slime/backends/megatron_utils/actor.py#L248">_get_rollout_data</a>(rollout_data_ref)             — Box → CPU dict → tokens/loss_masks 上 GPU
  └─ if role == "critic": <a href="slime/backends/megatron_utils/actor.py#L452">train_critic</a>(...)
     else:                <a href="slime/backends/megatron_utils/actor.py#L480">train_actor</a>(rollout_id, rollout_data, external_data)
</pre>

`_get_rollout_data`（[actor.py:248](slime/backends/megatron_utils/actor.py#L248)）内还会对 `rollout_log_probs` 做 CP slicing（[slice_log_prob_with_cp](slime/backends/megatron_utils/cp_utils.py#L343)，[actor.py:304](slime/backends/megatron_utils/actor.py#L304)），保证每个 CP rank 拿到自身负责的那一段。

训练侧的显存由 `torch_memory_saver` 托管：进入 `train` 时若开启 `--offload-train` 先 `wake_up()` 唤回训练显存（[actor.py:236-246](slime/backends/megatron_utils/actor.py#L236-L246) 调 `resume()`），本步训练结束后主循环调 `offload_train()` → `sleep()` 让位（[actor.py:217-233](slime/backends/megatron_utils/actor.py#L217-L233) 调 `torch_memory_saver.pause()`）。`sleep` 与 `clear_memory` 是两件事——只有 `sleep` 触发 `torch_memory_saver.pause`，`clear_memory` 走另一条清理 util。

checkpoint 的加载 / 保存与 `weights_backuper` 机制作为 setup 阶段的公共设施，集中放在本章末尾的 [Checkpoint and Weight Snapshots](#checkpoint-and-weight-snapshots)。

### Train Actor

`train_actor` 的核心顺序在 [actor.py:480](slime/backends/megatron_utils/actor.py#L480)：

<pre>
<a href="slime/backends/megatron_utils/actor.py#L480">train_actor</a>(rollout_id, rollout_data, external_data)
  ├─ data_iterator = <a href="slime/backends/megatron_utils/data.py#L269">get_data_iterator</a>(rollout_data)
  ├─ if compute_advantages_and_returns:
  │    ├─ if with_ref: _switch_model("ref"); <a href="slime/backends/megatron_utils/actor.py#L413">compute_log_prob</a>(..., store_prefix="ref_")   — 参考 log_probs
  │    ├─ _switch_model("old_actor" if keep_old_actor else "actor")                             — 计算 old log_probs
  │    ├─ if not use_rollout_logprobs or get_mismatch_metrics: <a href="slime/backends/megatron_utils/actor.py#L413">compute_log_prob</a>(..., store_prefix="")
  │    ├─ if use_rollout_logprobs: 跳过 actor forward, 由 loss 侧用 rollout_log_probs
  │    ├─ _switch_model("actor")
  │    └─ <a href="slime/backends/megatron_utils/loss.py#L574">compute_advantages_and_returns</a>(args, rollout_data)                            — 写入 advantages / returns
  ├─ <a href="slime/backends/megatron_utils/data.py#L276">log_rollout_data</a>(rollout_id, args, rollout_data)
  ├─ <a href="slime/backends/megatron_utils/model.py#L613">train</a>(rollout_id, model, optimizer, ...)  → <a href="slime/backends/megatron_utils/model.py#L419">train_one_step</a>                     — forward + backward
  │    ├─ forward_step: <a href="slime/backends/megatron_utils/data.py#L32">get_batch</a> → model(...) → <a href="slime/backends/megatron_utils/loss.py#L1209">loss_function</a>
  │    ├─ forward_backward_func(..., forward_only=False)
  │    ├─ optimizer.step()
  │    └─ opt_param_scheduler.step()
  └─ weights_backuper.backup("actor")                                                          — 把最新权重备份到 CPU
</pre>

`_switch_model`（[actor.py:329-333](slime/backends/megatron_utils/actor.py#L329-L333)）通过 `weights_backuper.restore(tag)` 把 megatron 模型权重在 GPU 上原地切换为 `ref / old_actor / actor`，避免维护多份 GPU 拷贝。`train_actor` 里没有显式的 `log_probs = rollout_log_probs` 赋值；开启 `use_rollout_logprobs` 时直接跳过 actor forward（[actor.py:534-536](slime/backends/megatron_utils/actor.py#L534-L536)），替换发生在损失侧（[loss.py:895](slime/backends/megatron_utils/loss.py#L895)）。

下面各小节依执行顺序展开：先由 Micro-batch Scheduling 组织 micro-batch，再算 Log-Prob 与 Advantages，最后进入 Forward + Backward 与其中的 Policy Loss。

#### Micro-batch Scheduling

micro-batch 调度不在 `get_data_iterator` 里。[get_data_iterator](slime/backends/megatron_utils/data.py#L269) 只是读取预先算好的 `rollout_data["micro_batch_indices"]`，按 VPP 阶段各包一个 `DataIterator`。真正的调度逻辑在 [build_dp_schedule](slime/utils/dp_schedule.py#L82)，在 rollout 侧的 [_split_train_data_by_dp](slime/ray/rollout.py#L926) 里跑：

- `use_dynamic_batch_size=False`：固定 `micro_batch_size`，顺序切片。
- `use_dynamic_batch_size=True`：按 `max_tokens_per_gpu` 与每条序列长度做全局"先打包、后分发"，`align_to = dp_size * mb_group`（[dp_schedule.py:125](slime/utils/dp_schedule.py#L125)），再用平衡分区（[get_seqlen_balanced_partitions](slime/utils/dp_schedule.py#L196)）把每个 micro-batch 的 token 数拉齐。

micro-batch 数由驱动侧一次性算好全局 schedule，无需跨 rank all-reduce。`DataIterator`（[data.py:229](slime/backends/megatron_utils/data.py#L229)）是对 `rollout_data` 的轻量引用，`get_next(keys)`（[data.py:247-261](slime/backends/megatron_utils/data.py#L247-L261)）按当前 micro-batch 索引切出请求字段，不做 copy。

#### Log-Prob Recompute

`compute_log_prob`（[actor.py:413](slime/backends/megatron_utils/actor.py#L413)）是一层薄包装，真正干活的是 [model.forward_only](slime/backends/megatron_utils/model.py#L261)。`forward_only` 被装饰为 `@torch.no_grad()`（[model.py:260](slime/backends/megatron_utils/model.py#L260)），因此 `log_probs / ref_log_probs` 不带梯度，安全地参与后续 advantage 计算而不污染主 train backward 的计算图。

<pre>
<a href="slime/backends/megatron_utils/actor.py#L413">compute_log_prob</a>(data_iterator, num_microbatches, store_prefix)
  └─ <a href="slime/backends/megatron_utils/model.py#L261">forward_only</a>(<a href="slime/backends/megatron_utils/loss.py#L386">get_log_probs_and_entropy</a>, args, model, data_iterator, num_microbatches, store_prefix)
       ├─ forward_step(data_iterator, model):
       │    ├─ batch = <a href="slime/backends/megatron_utils/data.py#L32">get_batch</a>(iterator, ["tokens", "total_lengths", ...])
       │    ├─ output_tensor = model(input_ids=tokens, ..., packed_seq_params=packed_seq_params)
       │    └─ return output_tensor, partial(get_log_probs_and_entropy, ...)
       └─ forward_backward_func(forward_step_func=forward_step, ..., forward_only=True)
</pre>

`get_batch`（[data.py:32](slime/backends/megatron_utils/data.py#L32)）完成两件事：CP 切片（[slice_with_cp](slime/backends/megatron_utils/cp_utils.py) 把每条序列切成两段后拼接，使 CP 的注意力交换平衡，[data.py:88](slime/backends/megatron_utils/data.py#L88)）与 `PackedSeqParams` 构造（THD 格式 + `cu_seqlens`，[data.py:110-137](slime/backends/megatron_utils/data.py#L110-L137)）。`get_log_probs_and_entropy`（[loss.py:386](slime/backends/megatron_utils/loss.py#L386)）先对整段 `[T, V]` logits 一次算出融合 cross-entropy per-token log prob（[loss.py:434-441](slime/backends/megatron_utils/loss.py#L434-L441)），再用 [_extract_per_sample](slime/backends/megatron_utils/loss.py#L445) 切出每条样本的 response 部分。

#### Advantages and Returns

[loss.py:574](slime/backends/megatron_utils/loss.py#L574) 按 `advantage_estimator` 分支（合法取值 `grpo / gspo / reinforce_plus_plus / reinforce_plus_plus_baseline / ppo`，[arguments.py:1040-1046](slime/utils/arguments.py#L1040-L1046)）：

<pre>
<a href="slime/backends/megatron_utils/loss.py#L574">compute_advantages_and_returns</a>(args, rollout_data)
  ├─ log_probs = rollout_data["rollout_log_probs" if use_rollout_logprobs else "log_probs"]
  ├─ if kl_coef == 0: kl = zeros  else: kl[i] = <a href="slime/utils/ppo_utils.py">compute_approx_kl</a>(...)   — <a href="slime/backends/megatron_utils/loss.py#L615">loss.py:615-627</a>
  ├─ if custom_advantage_function_path: 自定义                                    — <a href="slime/backends/megatron_utils/loss.py#L630">:630-633</a>
  ├─ match advantage_estimator:
  │    ├─ "grpo" / "gspo"                ⇒ get_grpo_returns                       — <a href="slime/backends/megatron_utils/loss.py#L635">:635-639</a>
  │    ├─ "ppo"                          ⇒ get_advantages_and_returns_batch       — <a href="slime/backends/megatron_utils/loss.py#L641">:641-653</a>
  │    ├─ "reinforce_plus_plus"          ⇒ get_reinforce_plus_plus_returns         — <a href="slime/backends/megatron_utils/loss.py#L655">:655-665</a>
  │    └─ "reinforce_plus_plus_baseline" ⇒ get_reinforce_plus_plus_baseline_advantages — <a href="slime/backends/megatron_utils/loss.py#L668">:668-676</a>
  ├─ if use_opd: <a href="slime/backends/megatron_utils/loss.py#L533">apply_opd_kl_to_advantages</a>(...)                             — On-Policy Distillation, <a href="slime/backends/megatron_utils/loss.py#L682">:682-688</a>
  ├─ if normalize_advantages: <a href="slime/utils/distributed_utils.py">distributed_masked_whiten</a>(...)               — <a href="slime/backends/megatron_utils/loss.py#L691">:691-744</a>, CP mask 逐 rank 切片
  └─ advantages = [a.detach() ...]; returns = [r.detach() ...]                     — <a href="slime/backends/megatron_utils/loss.py#L747">:747-748</a>
</pre>

OPD 不是 estimator，而是由 `use_opd` 控制、通过 [apply_opd_kl_to_advantages](slime/backends/megatron_utils/loss.py#L533) 在 advantages 上叠加 KL 惩罚的独立机制。

末尾两次 `detach()` 是必要保护。即便 `forward_only` 已被 `@torch.no_grad()` 装饰，上游分支仍会在 `kl` 上做累加折扣并把结果传给 advantages；`detach()` 显式切断潜在 autograd 链，确保 advantages 进入主 train backward 时只作为常数权重存在。

`remove_sample` 的传播在此处显现：被全零化的 `loss_mask` 走到 returns 计算时需要保证不触发 assert，并返回与当前 CP rank shape 匹配的 detached 零张量；后续 `loss_function` 用 `clamp_min(mask.sum(), 1)` 作分母，自然把这条样本的贡献抹平。

#### Forward + Backward

`train_actor` 里的 `train(...)`（[model.train](slime/backends/megatron_utils/model.py#L613)）就是这一步：调用 [train_one_step](slime/backends/megatron_utils/model.py#L419) 完成一次 micro-batch 调度下的 forward / backward / optimizer step，`forward_step` 与 forward_only 同形，区别是 `forward_only=False` 且带反传与 optimizer / scheduler step：

<pre>
<a href="slime/backends/megatron_utils/model.py#L419">train_one_step</a>(rollout_id, model, optimizer, opt_param_scheduler, data_iterator, num_microbatches, ...)
  ├─ forward_step(data_iterator, model):
  │    ├─ batch = <a href="slime/backends/megatron_utils/data.py#L32">get_batch</a>(iterator, ["tokens", "advantages", "log_probs", "ref_log_probs",
  │    │                                       "rollout_log_probs", "loss_masks", ...])
  │    ├─ output_tensor = model(input_ids=tokens, ..., packed_seq_params=packed_seq_params)
  │    └─ return output_tensor, partial(<a href="slime/backends/megatron_utils/loss.py#L1209">loss_function</a>, args, batch, ...)
  ├─ forward_backward_func(forward_step_func=forward_step, ..., forward_only=False)
  ├─ optimizer.step()
  └─ opt_param_scheduler.step()
</pre>

`forward_step` 的返回值里带一个 `partial(loss_function, ...)`，Megatron 的 `forward_backward_func` 在每个 micro-batch 的 forward 之后调用它算 loss、再反传。loss 的具体计算见下。

##### Policy Loss

`loss_function`（[loss.py:1209](slime/backends/megatron_utils/loss.py#L1209)）是按 `loss_type` 的分派器（`match` 在 [loss.py:1255-1265](slime/backends/megatron_utils/loss.py#L1255-L1265)），并在最后乘上 `num_microbatches / step_global_batch_size * dp_world_size`（[loss.py:1281-1287](slime/backends/megatron_utils/loss.py#L1281-L1287)），或在 `calculate_per_token_loss=True` 时乘 `cp_size`（[:1288-1289](slime/backends/megatron_utils/loss.py#L1288-L1289)），抵消 Megatron 内部对 micro-batch 损失的累积换算。分母用的是入参 `step_global_batch_size`。

`policy_loss_function`（[loss.py:864](slime/backends/megatron_utils/loss.py#L864)）是 PPO / GRPO / GSPO 系列的统一实现：

<pre>
<a href="slime/backends/megatron_utils/loss.py#L864">policy_loss_function</a>(args, batch, logits, ...)
  ├─ advantages    = cat(batch["advantages"])                       — 常数, 已 detach (<a href="slime/backends/megatron_utils/loss.py#L894">:894</a>)
  ├─ old_log_probs = batch["rollout_log_probs" if use_rollout_logprobs else "log_probs"]  — 常数 (<a href="slime/backends/megatron_utils/loss.py#L895">:895</a>)
  ├─ log_probs     = <a href="slime/backends/megatron_utils/loss.py#L386">get_log_probs_and_entropy</a>(logits, ...)          — 当前 train forward 输出, 带 grad (<a href="slime/backends/megatron_utils/loss.py#L901">:901-911</a>)
  ├─ need_full_log_probs = use_opsm or gspo ⇒ <a href="slime/backends/megatron_utils/cp_utils.py#L247">all_gather_with_cp</a>            — 取整段序列 (<a href="slime/backends/megatron_utils/loss.py#L919">:919-935</a>)
  ├─ ppo_kl = log_probs - old_log_probs (gspo 用 compute_gspo_kl)                   — <a href="slime/backends/megatron_utils/loss.py#L948">:948-960</a>
  ├─ pg_loss, ... = <a href="slime/utils/ppo_utils.py#L124">compute_policy_loss</a>(ppo_kl, advantages, ...)               — <a href="slime/backends/megatron_utils/loss.py#L962">:962</a>
  ├─ off-policy correction: custom_tis_function_path 或 <a href="slime/backends/megatron_utils/loss.py#L753">vanilla_tis_function</a>    — <a href="slime/backends/megatron_utils/loss.py#L968">:968-996</a>
  ├─ if use_kl_loss: loss += kl_coef * compute_approx_kl(...)                       — <a href="slime/backends/megatron_utils/loss.py#L1036">:1036-1050</a>
  └─ loss = pg_loss - entropy_coef * entropy_loss                                   — <a href="slime/backends/megatron_utils/loss.py#L1034">:1034</a>
</pre>

`compute_policy_loss`（[ppo_utils.py:124-148](slime/utils/ppo_utils.py#L124-L148)）有两点值得留意。第一，比率是 `ratio = exp(-ppo_kl)`（[ppo_utils.py:132](slime/utils/ppo_utils.py#L132)）；`ppo_kl` 定义为 `log_probs - old_log_probs` 的相反数方向，两处符号自洽。第二，`clamp(ppo_kl, max=10.0)` 在 `compute_approx_kl` 的 `low_var_kl` 分支（[ppo_utils.py:48-49](slime/utils/ppo_utils.py#L48-L49)）。clip 本身是 `ratio.clamp(1-eps_clip, 1+eps_clip_high)`（[:134](slime/utils/ppo_utils.py#L134)），并支持 dual-clip（`eps_clip_c`，[:138-144](slime/utils/ppo_utils.py#L138-L144)）。整条计算图只通过 `log_probs → logits → model_params` 一条路径连回模型，advantages 与 old_log_probs 都是常数叶子。

CP 维度的语义由 [get_sum_of_sample_mean](slime/backends/megatron_utils/cp_utils.py#L53) 与 [all_gather_with_cp](slime/backends/megatron_utils/cp_utils.py#L247) 协同：per-token 损失先在本地 CP rank 求和，再除以全局响应 token 数；GSPO 类型先 gather 出整段序列 log_prob 再算 KL，避免 CP 切分的偏差。[value_loss_function](slime/backends/megatron_utils/loss.py#L1100)（critic）与 [sft_loss_function](slime/backends/megatron_utils/loss.py#L1158)（监督微调）同样接 `loss_function` 的派发口（[loss.py:1258](slime/backends/megatron_utils/loss.py#L1258),[:1260](slime/backends/megatron_utils/loss.py#L1260)），不依赖 advantages。

### Train Critic

`use_critic=True` 时 `train` 派到 [train_critic](slime/backends/megatron_utils/actor.py#L452)（与 [Train Actor](#train-actor) 并列的另一条分派分支）：

<pre>
<a href="slime/backends/megatron_utils/actor.py#L452">train_critic</a>(rollout_id, rollout_data)
  ├─ data_iterator = <a href="slime/backends/megatron_utils/data.py#L269">get_data_iterator</a>(rollout_data)
  ├─ rollout_data.update(<a href="slime/backends/megatron_utils/model.py#L261">forward_only</a>(get_values, ...))               — 算 old values
  ├─ <a href="slime/backends/megatron_utils/loss.py#L574">compute_advantages_and_returns</a>(args, rollout_data)
  ├─ args.loss_type = "value_loss"
  ├─ <a href="slime/backends/megatron_utils/model.py#L613">train</a>(rollout_id, model, optimizer, ...)
  └─ return {"values": tensors_to_cpu(...)}                                — 作为下一步 actor 的 external_data
</pre>

critic 训练把 values 以 CPU 张量返回（[actor.py:474-478](slime/backends/megatron_utils/actor.py#L474-L478)），主循环把它作为 `external_data` 传给 actor 的 `train`（[train.py:110](train.py#L110)），actor 侧在 [actor.py:553-554](slime/backends/megatron_utils/actor.py#L553-L554) 取用。前 `num_critic_only_steps` 个 rollout 只训 critic、不训 actor，让 value head 先收敛。

### Checkpoint and Weight Snapshots

前面 [Init 的 Ray Actor and Initialization](#train-components-ray-actor-and-initialization) 提到 init 时会加载权重、循环内会切换 ref / old_actor / actor，本节把 checkpoint 的加载 / 保存与 `weights_backuper` 的机制集中说明——它是 setup 阶段与周期性存档的公共设施，不在每步热路径上。

[save_model](slime/backends/megatron_utils/actor.py#L613) 走 [model.save](slime/backends/megatron_utils/model.py#L846)（Megatron 原生 checkpoint）；`load_other_checkpoint`（[actor.py:698](slime/backends/megatron_utils/actor.py#L698)）用于加载 ref 权重副本。`weights_backuper` 在 CPU 上维护多份 tag（`actor / old_actor / ref / teacher`），通过 [_switch_model](slime/backends/megatron_utils/actor.py#L329) 在 GPU 上原地切换，是 `compute_log_prob` 阶段用同一个 megatron 模型跑 ref / old_actor / actor 三遍 forward 的前提。

三个加载路径的职责互不重叠：

| 参数 | 定义 / 读取点 | 作用 |
|------|--------|------|
| `--hf-checkpoint` | 定义 [arguments.py:292](slime/utils/arguments.py#L292)，读 [actor.py:100-101](slime/backends/megatron_utils/actor.py#L100-L101) | 仅取 HF config 与 tokenizer，并初始化 SGLang；不提供训练权重 |
| `--ref-load` | 定义 [arguments.py:938](slime/utils/arguments.py#L938)，读 [actor.py:148](slime/backends/megatron_utils/actor.py#L148) | 加载参考模型权重；`--load` 无有效 ckpt 时兼作训练初始权重 |
| `--load` / `--save` | 定义 [arguments.py:949-950](slime/utils/arguments.py#L949-L950)，读 [checkpoint.py:100](slime/backends/megatron_utils/checkpoint.py#L100) | megatron checkpoint 的加载 / 保存目录 |

四个加载路径通过 `--hf-checkpoint / --ref-load / --load / --save` 四个 CLI flag 直接传入，没有环境变量间接层。`--load` 与 `--save` 是独立的加载 / 保存目录。

`--hf-checkpoint` 的说明写明它"只需架构一致、不必是最新权重"（[arguments.py:295-301](slime/utils/arguments.py#L295-L301)）。训练首步之前 megatron 权重就会覆盖 SGLang 中的参数，因此它只承担 HF config、tokenizer 与 SGLang 初始化，与续训的权重恢复无关。

`--ref-load` 通过 [load_other_checkpoint](slime/backends/megatron_utils/actor.py#L698) 以 `ref` tag 单独加载，过程中临时置 `no_load_optim / no_load_rng / finetune=True`（[actor.py:701-703](slime/backends/megatron_utils/actor.py#L701-L703)），加载完毕再还原原 `args`（[:720](slime/backends/megatron_utils/actor.py#L720)）。它仅在开启 KL（`kl_coef != 0 or use_kl_loss`，[placement_group.py:189](slime/ray/placement_group.py#L189) 的 `with_ref`）时才被加载（[actor.py:147-148](slime/backends/megatron_utils/actor.py#L147-L148)）。

`--load` 的加载在 [checkpoint.py:97](slime/backends/megatron_utils/checkpoint.py#L97) 按目录类型分派：

<pre>
<a href="slime/backends/megatron_utils/checkpoint.py#L97">load_checkpoint</a>(...)
  ├─ <a href="slime/backends/megatron_utils/checkpoint.py#L123">_is_megatron_checkpoint</a>(load_path)   — 是否含 latest_checkpointed_iteration.txt / iter_xxxxxxx
  ├─ if megatron: _load_checkpoint_megatron        — 恢复 model + optimizer + rng, 返回真实 iteration
  └─ else:        <a href="slime/backends/megatron_utils/checkpoint.py#L129">_load_checkpoint_hf</a>             — AutoBridge 转 HF 权重, 只载 model, iteration 固定为 0
</pre>

续训与冷启动的分叉在 [slime_validate_args](slime/utils/arguments.py#L1989)。非 bridge 模式的分支如下：

```python
# arguments.py:2054-2066
else:
    if (
        args.load is None
        or not os.path.exists(args.load)
        or not os.path.exists(os.path.join(args.load, "latest_checkpointed_iteration.txt"))
    ):
        args.no_load_optim = True
        args.no_load_rng = True
        args.finetune = True
        args.load = args.ref_load        # 回落到 ref_load 作为初始权重
        if args.ref_ckpt_step is not None:
            args.ckpt_step = args.ref_ckpt_step
        args.start_rollout_id = 0        # 从头开始
```

bridge 模式另有一条冷启动分支（[arguments.py:2041-2053](slime/utils/arguments.py#L2041-L2053)），它改为 `args.load = args.ref_load or args.hf_checkpoint` 并只钉 `start_rollout_id = 0`，不动 `no_load_optim / finetune / ckpt_step`。由此分出两种情形：

| 情形 | 触发条件 | 行为 |
|------|----------|------|
| 冷启动 / 接力 | `--load` 尚无有效 megatron ckpt | `args.load` 改写为 `--ref-load`，只载权重、`finetune=True`、`start_rollout_id=0`，以 ref 权重为起点跑全新 RL |
| 续训 | `--load` 目录已含 `latest_checkpointed_iteration.txt` | 跳过上述分支，`_load_checkpoint_megatron` 恢复 model + optimizer + rng，`start_rollout_id` 由 `iteration + 1` 推出 |

`start_rollout_id` 的推导：`load_checkpoint` 返回的 `iteration` 经 [initialize_model_and_optimizer](slime/backends/megatron_utils/model.py#L903) 透传，actor 内取 `iteration + 1`（[actor.py:111](slime/backends/megatron_utils/actor.py#L111),[:129](slime/backends/megatron_utils/actor.py#L129)），并仅在 `args.start_rollout_id is None`（非冷启动）时落入 `args`（[placement_group.py:201-202](slime/ray/placement_group.py#L201-L202)）；冷启动已被钉为 0，优先生效。主循环据此从 `range(args.start_rollout_id, args.num_rollout)` 接续（[train.py:91](train.py#L91)），并在 `rollout_global_dataset` 时把数据集快进到 `start_rollout_id - 1`（[placement_group.py:208-209](slime/ray/placement_group.py#L208-L209)）。

---

## Weight Sync Back to SGLang

训练完一步后，新权重要写回 SGLang，下一轮采样才用得上最新策略。这一步先唤回推理侧的权重显存，再把 megatron 权重转成 HF 命名分桶发给引擎：

<pre>
Weight Sync
  ├─ (if offload_rollout) <a href="slime/ray/rollout.py#L670">onload_weights</a>()               — 推理侧腾回 [WEIGHTS] 显存
  └─ actor_model.<a href="slime/ray/actor_group.py#L144">update_weights</a>()                          — fan-out 到每个 actor
       └─ <a href="slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L146">UpdateWeightFromTensor.update_weights</a>()
            ├─ colocate:   IPC + Gloo gather_object     — 共享 GPU, 零拷贝
            └─ distributed: NCCL broadcast              — 分离部署的远端 engines
</pre>

### From update_weights to the Engine

训练完成、训练显存让位（`offload_train` → `sleep`）后，主循环把新权重写回 SGLang。若开启 `--offload-rollout`，先 `onload_weights()` 只唤回推理侧的 `[WEIGHTS]` 显存腾出接收空间，再调 `update_weights`：

<pre>
offload_train()                                            — 训练显存让位 (sleep, 见上)
if offload_rollout:
  └─ rollout_manager.<a href="slime/ray/rollout.py#L670">onload_weights</a>()                  — 唤回 [WEIGHTS]
actor_model.<a href="slime/ray/actor_group.py#L144">update_weights</a>()                          — 写权重 (展开如下)
</pre>

`update_weights` 由 [RayTrainGroup.update_weights](slime/ray/actor_group.py#L144) fan-out 到每个 actor 的 [update_weights](slime/backends/megatron_utils/actor.py#L638)，再调 `self.weight_updater.update_weights()`（[actor.py:671](slime/backends/megatron_utils/actor.py#L671)）。`weight_updater` 按后端选择：colocate 用 [UpdateWeightFromTensor](slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L24)（[actor.py:167-171](slime/backends/megatron_utils/actor.py#L167-L171)），`nccl` 用 `UpdateWeightFromDistributed`，`disk` / `delta` 各有对应类。colocate 路径如下：

<pre>
<a href="slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L146">UpdateWeightFromTensor.update_weights</a>()
  ├─ self.weight_version += 1
  ├─ rank 0: <a href="slime/backends/sglang_utils/sglang_engine.py#L497">pause_generation</a>() 然后 <a href="slime/backends/sglang_utils/sglang_engine.py#L497">flush_cache</a>()  — 先暂停再清缓存
  ├─ dist.barrier(group=get_gloo_group())
  ├─ megatron_local_weights = self.weights_getter()
  └─ for hf_named_tensors in self._hf_weight_iterator.get_hf_weight_chunks(...):
       ├─ <a href="slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L192">_send_hf_params</a>(hf_named_tensors)
       │    ├─ <a href="slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L218">_send_to_colocated_engine</a>(...)          — IPC + gather_object(Gloo) + Ray.remote
       │    │    ├─ FlattenedTensorBucket(named_tensors)   — 串成一段 flat tensor + metadata
       │    │    ├─ MultiprocessingSerializer.serialize(...)
       │    │    ├─ dist.gather_object(..., group=ipc_gather_group)
       │    │    └─ ipc_engine.<a href="slime/backends/sglang_utils/sglang_engine.py#L242">update_weights_from_tensor</a>.remote(...)
       │    └─ if distributed: <a href="slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py#L335">update_weights_from_distributed</a>(...)  — NCCL broadcast
       ├─ torch.cuda.ipc_collect()
       └─ del long_lived_tensors
  └─ rank 0: <a href="slime/backends/sglang_utils/sglang_engine.py#L502">continue_generation</a>()
</pre>

colocate 模式下，训练侧与推理侧共享 GPU，因此用 CUDA IPC + Gloo `gather_object` 把 bucket 引用送给 sglang 进程，零拷贝直接拿到 GPU 显存；分离部署多出的远端 engines 走 NCCL broadcast，由源 rank 负责 `dist.broadcast`（[update_weight_from_distributed.py:363](slime/backends/megatron_utils/update_weight/update_weight_from_distributed.py#L363)）。双路径由 `connect_rollout_engines` 里的 `use_distribute` 分流（[update_weight_from_tensor.py:93](slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L93)）。

这条路径上有三个要点：`pause_generation` 前置到 `flush_cache` 之前（[:154-156](slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L154-L156)）；每个 chunk 后显式 `torch.cuda.ipc_collect()`；以及 compressed-tensors 量化的前后处理。`weight_version` 单调自增（[:151](slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L151)），从不回退。权重转换由 `HfWeightIteratorBase`（`raw` → 直转 / `bridge` → AutoBridge）流式把 megatron 张量转成 HuggingFace 命名与形状再分桶发送，避免一次性把全部权重展平到 GPU。

---

## Resume Generation: onload_kv + continue_generation

权重写回后，推理侧唤回剩余显存、放行采样，一个 rollout 周期至此闭合、进入下一个 `rollout_id`：

<pre>
Resume Generation (if offload_rollout)
  ├─ rollout_manager.<a href="slime/ray/rollout.py#L674">onload_kv</a>()                       — 唤回 [KV_CACHE, CUDA_GRAPH]
  └─ rollout_manager.<a href="slime/ray/rollout.py#L665">continue_generation</a>()             — 放行采样 → 回到 <a href="#sampling-reward-packing">generate</a>
</pre>

显存唤回被拆成 `onload_weights`（只唤回权重，见上一节）与 `onload_kv`（唤回 KV cache 与 CUDA graph）两步，卡在 `update_weights` 前后：先唤回权重腾出接收空间，写完权重再唤回 KV / CUDA graph 并 `continue_generation` 放行采样。随后主循环进入下一个 `rollout_id`，回到 [generate](#sampling-reward-packing)。

---

## Off-Policy Correction

训练引擎与推理引擎的逐 token logp 不一致会破坏重要性采样比率，slime 在 `policy_loss_function` 里留了一个统一接管点做修正，默认 TIS，可换成 IcePop / KPop：

<pre>
policy_loss_function 接管点 (<a href="slime/backends/megatron_utils/loss.py#L968">loss.py:968-996</a>)
  ├─ default: <a href="slime/backends/megatron_utils/loss.py#L753">vanilla_tis_function</a>
  └─ custom (--custom-tis-function-path):
       ├─ <a href="slime/backends/megatron_utils/loss.py#L777">icepop_function</a>   — 固定比率区间掩码       — <a href="#icepop-vs-kpop">IcePop vs KPop</a>
       └─ <a href="slime/backends/megatron_utils/loss.py#L803">kpop_function</a>     — 对称二元 KL 自适应掩码   — <a href="#selecting-kpop">Selecting KPop</a>
</pre>

训练引擎重算的 logp（`π_train`）与推理引擎给出的 logp（`π_infer`）并不一致，这个 mismatch 会破坏重要性采样比率。v0.3.0 主线自带一族 off-policy 修正函数，都挂在 `policy_loss_function` 的同一个接管点上（[loss.py:968-996](slime/backends/megatron_utils/loss.py#L968-L996)）：默认 [vanilla_tis_function](slime/backends/megatron_utils/loss.py#L753)，以及可经 `--custom-tis-function-path` 选入的 [icepop_function](slime/backends/megatron_utils/loss.py#L777) 与 [kpop_function](slime/backends/megatron_utils/loss.py#L803)。这三者连同 `--tis-clip / --tis-clip-low / --use-tis / --use-opsm / --get-mismatch-metrics / --use-rollout-logprobs` 都是 v0.3.0 主线代码。下面记录 KPop 的已落地实现。

### The Shared Contract

三个函数签名一致（`pg_loss / train_log_probs / rollout_log_probs / loss_masks / **kwargs`），返回值一致（`(pg_loss, modified_loss_masks, metrics)`），因此彼此可无缝替换，且下游 CP 归一化与指标看板无需改动。它们需要的 `π_train` 与 `π_infer` 就是 `batch["log_probs"]` 与 `batch["rollout_log_probs"]`；在 `use_rollout_logprobs=True` 且 `get_mismatch_metrics=True` 时，训练引擎本就会多跑一次 forward 重算 `log_probs`（[actor.py:534-536](slime/backends/megatron_utils/actor.py#L534-L536)），两个引擎的逐 token logp 都现成可用。

### IcePop vs KPop

`icepop_function`（[loss.py:777](slime/backends/megatron_utils/loss.py#L777)）对训练/推理概率比率 `r = π_train / π_infer` 施加一个全局固定区间 `[tis_clip_low, tis_clip]`，落在区间外的 token 权重置 0：

$$
\mathcal{M}_{\text{IcePop}}(t) = \mathbf{1}\!\left[\alpha \le \frac{\pi_{\text{train}}(y_t)}{\pi_{\text{infer}}(y_t)} \le \beta\right]
$$

问题在于固定比率阈值对所有 token 一视同仁，而比率噪声依赖 token 概率——低概率 token 的固有噪声更大，因此 IcePop 倾向于过度掩掉低概率 token，且随训练推进掩码越来越少、训练-推理 gap 反而扩大。

`kpop_function`（[loss.py:803](slime/backends/megatron_utils/loss.py#L803)）用对称二元 KL 替换固定比率约束。把词表视为「这个 token」vs「其余全部」的二事件分布，计算二元 KL：

$$
D_{\text{KL}}^B\!\left(p \,\|\, q\right) = p\log\frac{p}{q} + (1-p)\log\frac{1-p}{1-q}
$$

其中 $p = \pi_{\text{train}}(y_t)$、$q = \pi_{\text{infer}}(y_t)$。KPop 的对称掩码要求正反两个方向的二元 KL 都小于阈值 $\phi$：

$$
\mathcal{M}_{\text{KPop}}(t) = \mathbf{1}\!\left[D_{\text{KL}}^B(p\,\|\,q) \le \phi\right] \cdot \mathbf{1}\!\left[D_{\text{KL}}^B(q\,\|\,p) \le \phi\right]
$$

整套机制只由单一超参数 $\phi$ 控制，天然给出自适应容差：高概率 token 容差收紧、低概率 token 容差放宽，从而不再过度掩低概率 token。对称性还消除了「只查 forward KL 时推理引擎远比训练引擎自信」那块会泄漏的区域。

| | IcePop | KPop |
|---|---|---|
| 约束量 | 概率比率 `r = π_train/π_infer` | 二元 KL `D^B_KL(π_train ‖ π_infer)` |
| 区间 | 固定常数 `[tis_clip_low, tis_clip]` | 对称 `D^B_KL ≤ φ`（双向） |
| 容差 | 全局统一，过度掩低概率 token | 随 token 概率自适应 |
| 超参 | `tis_clip_low, tis_clip`（两个） | `kpop_phi`（一个） |
| 掩码/重加权 | `where(in_range, ratio, 0)`，掩码 + IS 重加权 | 默认纯 0/1 掩码；`--kpop-reweight` 时叠加 IS 重加权 |

### Selecting KPop

KPop 已实现，无需改 dispatch，两件事即可切换：

第一，新超参 [--kpop-phi](slime/utils/arguments.py#L1191)（默认 0.1，nats 单位）与 [--kpop-reweight](slime/utils/arguments.py#L1202)（默认关闭，开启则叠加 detached IS 重加权，对齐 IcePop 语义）。

第二，把启动脚本里指向 `icepop_function` 的路径换成 `kpop_function`：

```bash
# IcePop
--use-rollout-logprobs \
--get-mismatch-metrics \
--custom-tis-function-path slime/backends/megatron_utils/loss.py:icepop_function \
--tis-clip-low 0.5 --tis-clip 2.0

# 切换为 KPop
--use-rollout-logprobs \
--get-mismatch-metrics \
--custom-tis-function-path slime/backends/megatron_utils/loss.py:kpop_function \
--kpop-phi 0.1
```

`kpop_function` 复用 `tis / tis_abs / tis_clipfrac` 三个指标键（[loss.py:852-859](slime/backends/megatron_utils/loss.py#L852-L859)），其中 `tis_clipfrac` 复用为「被掩掉的 token 比例」，可直接对比 IcePop 与 KPop 的掩码比例曲线；额外的 `kpop_kl_fwd / kpop_kl_rev` 便于观察双向 KL 分布。调参上，math / coding 任务用相对宽松的 $\phi$（偏大），逻辑推理任务用更紧的约束（$\phi=0.1$）；`--kpop-phi` 是主要旋钮。
