# Attention Daily — 2026-06-14

## TL;DR

- **SGLang 合并 unified_kv_triton PD 传输修复**：DeepSeek-V4 的 `unified_kv_triton` KV 布局在 prefill/decode 分离模式下传输数据完全错误（精度归零），PR#27935 于今日修复合并。([链接](https://github.com/sgl-project/sglang/pull/27935))
- **TensorRT-LLM 合并 Qwen-VL mRoPE 性能优化**：PR#11943 重构 Qwen2-VL/2.5-VL/3-VL PyTorch 后端，修复 mRoPE 与视觉 RoPE 的正确性问题并引入逐 tile GPU 旋转缓存，今日落地。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/11943))
- **TensorRT-LLM DeepSeek-V4 稀疏 MLA 栈大规模在审**：PR#14751（稀疏 MLA kernel）、#15265（多流 MLA overlap 崩溃修复）、#15343（SM90+ MLA FMHA kernel 版本门控）同期处于 review，是本日最密集的 attention 工程活动。
- **SGLang SWA Unified RadixCache leaf-lock 修复**：PR#28161 修复在 DeepSeek-V4 长上下文 SWA+Mamba 混合模型下 UnifiedRadixCache 触发的断言崩溃，已在追踪。([链接](https://github.com/sgl-project/sglang/pull/28161))
- **vLLM FP8 KV cache 读越界 bug 上报**：PR#45550 修复 `cp_gather_and_upconvert_fp8_kv_cache` 中因负偏移导致的块表越界，影响大上下文 FP8 推理。([链接](https://github.com/vllm-project/vllm/pull/45550))

---

## vLLM

### Merged PRs

（今日时间窗口内无新合并的 attention/KV cache 相关 PR；最近一次合并为 PR#44774 于 2026-06-11 落地，见 Open PRs 部分。）

### Open PRs / Issues 值得关注

- **#45357** [open] — 修复异步调度 + PD disaggregation 并发场景下的 KV 块竞态：已释放的块在 GPU decode 写操作尚未完成时被重新分配，导致静默数据损坏。([链接](https://github.com/vllm-project/vllm/pull/45357))
- **#45550** [open] — 修复 FP8 KV cache 聚合时块表负偏移越界：`workspace_starts[0]` 超过首个输出 token 时产生非法索引，影响大 batch FP8 推理。([链接](https://github.com/vllm-project/vllm/pull/45550))
- **#45549** [open] — 修复 LMCache 多进程模式下的 LoRA KV cache 盐值碰撞：不同 LoRA adapter 可能共用相同的缓存块，需将 adapter 名纳入缓存盐。([链接](https://github.com/vllm-project/vllm/pull/45549))
- **#44774** [merged 2026-06-11] — Mooncake KV store 新增 SWA 不可达块的 prefix-cache 保留区间配置，避免 DeepSeek-V4 滑窗层的无效写入。([链接](https://github.com/vllm-project/vllm/pull/44774))
- **#43914** [open] — 重构 Triton attention 后端的 KV cache 数据类型校验，新增 SM89+（fp8）和 SM80+（bfloat16）的架构前置检查，在 `torch.compile` 自动调优前提前报错。([链接](https://github.com/vllm-project/vllm/pull/43914))

### Issues 值得关注

- **#45500** [open] — `merge_attn_states.cu` 中 32 位整数溢出：大 batch（seq_len=8066, batch=130）时 `token_idx * num_heads * output_head_stride` 乘积超 int32，导致多头注意力状态合并阶段静默内存损坏。([链接](https://github.com/vllm-project/vllm/issues/45500))
- **#45519** [closed] — `cumem_tag` sleep/wake 在 prefix cache miss 时触发 TP+PP 跨 rank 广播路径的 `cudaErrorIllegalAddress`，最终导致永久死锁。([链接](https://github.com/vllm-project/vllm/issues/45519))
- **#43884** [open] — KV offloading connector 在 prefix caching 开启时的 `update_state_after_alloc` 随机 AssertionError，影响 GPU↔CPU KV 传输稳定性。([链接](https://github.com/vllm-project/vllm/issues/43884))

### Commits 直推 main

（以 merged PR 记录为准，本日无法通过 API 直接枚举外部仓库 commits。）

---

## SGLang

### Merged PRs

- **#27935** [merged 2026-06-13T21:08:28Z] — 修复 `unified_kv_triton` 布局（DeepSeek-V4）在 PD disaggregation 模式下的 KV 传输错误：旧代码假设了旧的 c4/c128/SWA 独立 pool 布局，实际传输字节完全偏移（精度归零）；新增 `StateType.SWA_RING` 组件并将三段 unified_kv buffer 正确映射到两个 PD 传输通道。([链接](https://github.com/sgl-project/sglang/pull/27935))
- **#28133** [merged 2026-06-13T20:04:51Z] — 清理 EAGLE v1 移除后残留的 `RequestStage.SPEC_DRAFT_EXTEND`、`FrozenKVMTPDraftExtendInput` 等死代码，消除 speculative decoding KV 路径中的僵尸状态。([链接](https://github.com/sgl-project/sglang/pull/28133))

### Open PRs / Issues 值得关注

- **#28161** [open] — 将 SWA leaf-lock 提前释放优化移植到 `UnifiedRadixCache`：修复 SWA+Mamba 长上下文场景下滞留的 Full-lock 叶节点触发 `_cascade_evict` 断言崩溃。([链接](https://github.com/sgl-project/sglang/pull/28161))
- **#27942** [open] — 在 TRT-LLM MHA attention 后端支持 EAGLE topk>1 树形 speculative decoding，引入逐分支 KV page table 和持久化 tree-mask 缓冲区支持 CUDA graph capture/replay，依赖 FlashInfer PR#3585。([链接](https://github.com/sgl-project/sglang/pull/27942))
- **#27971** [open] — 重构 speculative decoding 中的 KV 提交计数：`kv_committed_len` 改为在 forward pass 完成后才更新，消除 DP-attention 混合 chunk prefill batch 中的预占/退款竞态（差值最多 37 个 slot）。([链接](https://github.com/sgl-project/sglang/pull/27971))
- **#26639** [open] — 在 ROCm/MI355X 上启用 HiSparse KV 分层卸载（热 KV 留 GPU，其余置 host），修复 CUDA 专属的 swap-in kernel 假设，新增 ROCm allocator 路径，支持 FP8/BF16 KV 布局。([链接](https://github.com/sgl-project/sglang/pull/26639))
- **#27423** [open] — AMD DeepSeek-V4 MoE 通信优化：在 DP-Attention+TP-MoE 下将 all-reduce+dp_scatter 替换为单次 reduce-scatter，减少 MI355X 上 MoE 层与 attention 层间的冗余带宽。([链接](https://github.com/sgl-project/sglang/pull/27423))

### Issues 值得关注

- **#27987** [open] — GLM-5.1-NVFP4 在 GB300 PD-prefill 节点上 DP-attention `forward_idle`（bs=0）路径系统性 CUDA 非法内存访问，可跨 3 个独立 pod 精确复现。([链接](https://github.com/sgl-project/sglang/issues/27987))
- **#28011** [open] — EAGLE Spec V2 verify 阶段在 DSA 后端 + HiCache 组合下间歇性 NCCL 挂死，两种崩溃模式：TP rank allgather 脱同步；`_apply_cuda_graph_metadata` 中 `dsa_backend.py` 的 CUDA 越界断言毒化 stream。([链接](https://github.com/sgl-project/sglang/issues/28011))
- **#27574** [open] — RFC：为 agentic 工作负载设计可编程 KV Cache API，暴露 KV 块会话归属与 pinning 控制给外部编排器，绕过 LRU 驱逐。([链接](https://github.com/sgl-project/sglang/issues/27574))

---

## TensorRT-LLM

### Merged PRs

- **#11943** [merged 2026-06-13T15:56:35Z] — 重构 Qwen2-VL/2.5-VL/3-VL PyTorch 后端：修复 mRoPE 与视觉块 RoPE 的正确性问题，引入逐 tile GPU 旋转缓存，降低视觉塔主机开销，新增分段式 CUDA graph 支持。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/11943))

### Open PRs 值得关注

- **#14751** [open] — 全面支持 DeepSeek-V4 PyTorch 后端：引入稀疏 MLA attention（含 compressor/indexer kernel、QK-norm 融合算子）、稀疏 KV cache 管理和 MoE（MEGAMOE/DeepGEMM/EPLB），是当前最大规模的 attention 架构变更。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14751))
- **#15265** [open] — 修复 DeepSeek-V4 多流 MLA overlap（`TRTLLM_MLA_EXTRA_OVERLAP`）中跨 CUDA stream 张量（aux、compressor、indexer）缺失 `record_stream()` 调用，大 batch（>1024）CUDA graph warmup 时触发 use-after-free 崩溃。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15265))
- **#15343** [open] — 在 `run_MTP()` 入口添加 `get_sm_version() < 90` 前置检查：DeepSeek MLA 生成阶段 FMHA kernel（D=576, DV=512, bf16）仅为 Hopper+（SM≥90）编译，A100 上缺少版本门控会触发 MPI worker `std::terminate`。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15343))
- **#15149** [open] — 新增 `KVCacheManager.prefetch_reuse_blocks()`，提前探测 radix tree 并将磁盘层 KV 页预取到 host 内存，`disk_prefetch_num_reqs` 可配置；260K token ISL 基准测试显示吞吐提升最高达 44%。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15149))
- **#14852** [open] — 修复 FP8 MLA attention 算子 KV reuse 路径中工作空间大小计算错误。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14852))
- **#14988** [open] — 支持 EAGLE-3.1 架构（`norm_output` 后归一化、`fc_norm` 每 aux RMSNorm），使基于 MLA 的草稿 checkpoint（如 `lightseekorg/kimi-k2.6-eagle3.1-mla`）可加载。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14988))
- **#13919** [open] — PyTorch 后端支持 T5/BART encoder-decoder：引入双 KV cache pool（自注意力 pool + 交叉注意力 pool），完整实现 cross-attention 元数据路由与 beam-width 支持。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/13919))

---

## Blogs & 长文

- **SGLang + Miles 支持 NVIDIA Nemotron 3 Ultra** (2026-06-04, LMSYS Blog) — 在 128 块 H200 GPU 上以 TP8·PP4·EP32·DP4 运行 GRPO 强化学习训练，SGLang 引入 `enable_dp_attention` 选项，使 attention 在数据并行而非张量并行下运行，解锁任意 rollout 规模扩展。([链接](https://www.lmsys.org/blog/2026-06-04-nvidia-run-nemotron-3-ultra/))
- **vLLM FP8 KV Cache 状态深度解析** (2026-04-22, vLLM Blog) — 系统评估 FP8 KV 量化对长上下文精度与解码速度的影响，FlashAttention 4 已成为 SM90+ 上 MLA prefill 默认后端，FP8 路径将 Llama-3.1-8B 解码 ITL 斜率近乎减半。([链接](https://vllm.ai/blog/2026-04-22-fp8-kvcache))

---

## 横向观察

**DeepSeek-V4 稀疏 MLA 成三框架共同主线**：今日 TensorRT-LLM 有 5 个 PR 直接触及 DeepSeek-V4 MLA 栈（#14751、#15265、#14852、#15343、#15019），SGLang 已合并 unified_kv_triton PD 传输修复（#27935），vLLM 有 SWA KV 保留策略的配套优化。三家在同一模型架构（稀疏 MLA + SWA 混合）上密集推进，但各自侧重不同层：TRT-LLM 聚焦 CUDA kernel 正确性与 SM 版本兼容，SGLang 聚焦 KV 分层传输与 PD disaggregation，vLLM 聚焦 prefix cache 精确性与 FP8 数值正确性。

**KV cache 分层存储（GPU→CPU→NVMe）正式成为竞争维度**：TRT-LLM PR#15149 的磁盘预取（44% 吞吐提升）、SGLang 的 HiSparse ROCm 扩展（#26639）和 Agentic KV Cache RFC（#27574），三个方向同日活跃，说明 KV offloading 从实验特性进入各框架的产品化阶段。
