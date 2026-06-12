# Attention Daily — 2026-06-12

## TL;DR

- **vLLM** 同日新增两个 PD disaggregation 相关 PR：CP 感知的 scheduler block 计数 ([#45340](https://github.com/vllm-project/vllm/pull/45340)) 与 GQA 复制在 NIXL handshake 中的 block_len 修复 ([#45337](https://github.com/vllm-project/vllm/pull/45337))，disaggregated prefill 工程化明显提速
- **vLLM** ROCm 平台新增 Attention Sinks 支持及 Connector 友好型 KV 布局 ([#45234](https://github.com/vllm-project/vllm/pull/45234))；同时稀疏 MLA 在 Blackwell Ultra (SM121) 上无法选择注意力后端的问题被上报 ([#45317](https://github.com/vllm-project/vllm/issues/45317))
- **SGLang** 修复 EAGLE3 MLA draft 缺失 lm_head weight 时的 crash ([#27908](https://github.com/sgl-project/sglang/pull/27908)，已关闭)，同时 FlashMLA head 对齐优化 ([#27954](https://github.com/sgl-project/sglang/pull/27954)) 针对 DeepSeek-V4 上线
- **TensorRT-LLM** 合并 PyTorch `reset_prefix_cache()` API ([#14970](https://github.com/NVIDIA/TensorRT-LLM/pull/14970))，同时 Skip Softmax 稀疏注意力接口重构 PR ([#14687](https://github.com/NVIDIA/TensorRT-LLM/pull/14687)) 持续活跃
- 三个框架同日均有 MLA、GQA 及 prefix cache 相关工程活动，**MLA 与 Speculative Decoding 的深度结合**以及 **disaggregated prefill 的 KV 路由**是本日两大热点方向

---

## vLLM

### Open PRs 值得关注（近 24h 有更新）

- [#45340](https://github.com/vllm-project/vllm/pull/45340) **[KV Connector][NIXL][Mooncake] CP-scaled scheduler block accounting for PD disaggregation** — 在 disaggregated prefill 架构中引入 CP（Context Parallelism）感知的 scheduler block 数量计算，修复 aligned DCP/PCP 场景下 block 分配逻辑错误
- [#45337](https://github.com/vllm-project/vllm/pull/45337) **[Bugfix] Account for GQA replication in NIXL handshake block_len validation** — 修复 GQA 场景下 KV head 复制时 NIXL 握手协议中 block_len 校验的错误假设；对应 issue #45330
- [#45234](https://github.com/vllm-project/vllm/pull/45234) **[ROCm] Enable Attention Sinks and Connector-Friendly KV Layouts** — 为 AMD ROCm 平台引入 Attention Sinks（长上下文 sink token eviction 策略）以及 KV Connector 兼容的内存布局，向主流 CUDA 功能集看齐
- [#45232](https://github.com/vllm-project/vllm/pull/45232) **[FlexAttention] make custom mask mods fully cudagraphable** — 修复 FlexAttention 自定义 mask 模式无法完全被 CUDA Graph 捕获的问题，降低推理延迟
- [#44389](https://github.com/vllm-project/vllm/pull/44389) **[KVCache] Add Triton software NVFP4 KV cache support** — 基于 Triton 的软件实现 NVFP4（4-bit 浮点）KV cache 量化，扩展 KV 压缩格式支持
- [#44403](https://github.com/vllm-project/vllm/pull/44403) **Fix FlashInfer attention auto-selection on SM75 GPUs** — 修复 Turing 架构（SM75，如 T4）上 FlashInfer 注意力后端自动选择逻辑错误，避免使用不支持的 kernel
- [#43468](https://github.com/vllm-project/vllm/pull/43468) **[feature][kv_offload] Self-describing KV events for OffloadingConnector (opt-in)** — 为 KV Offloading Connector 新增自描述型 KV 事件机制，使 connector 上下游能感知 KV 传输状态

### Open Issues 值得关注

- [#45317](https://github.com/vllm-project/vllm/issues/45317) **DSA models (GLM-5.1 / DeepSeek-V3.2 family) cannot select attention backend on SM121 (GB10 / DGX Spark)** — 稀疏 MLA（use_mla=True, use_sparse=True）在 Blackwell Ultra SM121 上无法找到任何支持的注意力后端，阻塞 DSA 系列模型在新硬件上的部署
- [#45330](https://github.com/vllm-project/vllm/issues/45330) **[NIXL] Hetero TP assertion fails when tp > num_kv_heads (GQA replication)** — GQA KV-head 复制场景下异构 TP 配置触发断言失败，PR #45337 正在修复中
- [#45268](https://github.com/vllm-project/vllm/issues/45268) **EngineDeadError after first L1 sleep/wake cycle with --kv-offloading-backend native** — native KV cache offloading 后端（fp8）在首次 sleep/wake 循环后导致引擎崩溃
- [#44734](https://github.com/vllm-project/vllm/issues/44734) **CUDA device-side assert with FP8 KV + chunked_prefill + prefix_caching** — 同时启用 kv=fp8、chunked_prefill 和 prefix_caching 时触发 CUDA 侧断言，组合兼容性问题

### Commits 直推 main

（今日无相关 attention 直推 commit 记录）

---

## SGLang

### Merged / Closed PRs

- [#27908](https://github.com/sgl-project/sglang/pull/27908) **Fix EAGLE3 MLA draft with no lm_head weight (borrow target head)** — 修复 EAGLE3 猜测解码中 MLA draft 模型缺少独立 lm_head 权重时的 crash，方案是复用 target model 的 lm_head，已关闭

### Open PRs 值得关注

- [#27954](https://github.com/sgl-project/sglang/pull/27954) **[dsv4] Pad MLA decode q-heads to 64 for FlashMLA head64 kernel** — 针对 DeepSeek-V4 的 MLA decode 阶段，将 q-heads 对齐至 64（而非完整 n_heads）以适配 FlashMLA head64 kernel，修复性能回归
- [#27469](https://github.com/sgl-project/sglang/pull/27469) **dflash add sliding window attention draft layer support** — 在 dflash speculative decoding draft 层中增加 Sliding Window Attention（SWA）支持，适配 Gemma 4 等使用 SWA 的模型
- [#27737](https://github.com/sgl-project/sglang/pull/27737) **flashinfer swa kv pool fix (dflash gemma 4)** — 修复 FlashInfer SWA 场景下 KV pool 管理问题，与 #27469 配套解决 Gemma 4 的 SWA 支持
- [#22957](https://github.com/sgl-project/sglang/pull/22957) **[HiCache & Hybrid model] Support MLA + Mamba hybrid model** — HiCache 架构下支持 MLA 与 Mamba 状态空间模型的混合体，扩展 prefix cache 到非 transformer 组件
- [#21637](https://github.com/sgl-project/sglang/pull/21637) **DCP: Decode Context Parallelism with A2A and FA3 Backend Support** — 引入基于 All-to-All 通信的 decode 阶段 Context Parallelism，集成 FlashAttention-3 后端，支持超长上下文分布式 decode

### Open Issues 值得关注

- [#27574](https://github.com/sgl-project/sglang/issues/27574) **[Agentic Inference] Programmatic KV Cache for Agentic Workloads** — 高优先级 feature request：为 agent 循环工作负载提供程序化 KV cache 控制接口，避免重复计算 tool call 历史
- [#19436](https://github.com/sgl-project/sglang/issues/19436) **Helix (TP+CP) Parallelism: Decoupled Attention/FFN Parallelism** — Helix 架构规划：通过 A2A 通信实现 attention 与 FFN 的解耦并行、KV cache 分区，适配超大规模部署

---

## TensorRT-LLM

### Merged PRs

- [#14970](https://github.com/NVIDIA/TensorRT-LLM/pull/14970) **[feat] Add PyTorch reset_prefix_cache API** — 新增 PyTorch 端的 `reset_prefix_cache()` 接口，允许用户显式清除 KV prefix cache，方便多租户场景下的缓存隔离

### Open PRs 值得关注

- [#14687](https://github.com/NVIDIA/TensorRT-LLM/pull/14687) **[refactor] Refactor Skip Softmax Attention Interface** — 重构 Skip Softmax 稀疏注意力的接口层（对应 NVIDIA 博客介绍的长上下文加速技术，最高 1.4× 加速），为后续扩展铺路
- [#15272](https://github.com/NVIDIA/TensorRT-LLM/pull/15272) **[fix] pool-qualify KV cache transfer pending keys** — 修复 KV cache 跨 pool 传输中悬挂 key 的资格判定逻辑错误
- [#14047](https://github.com/NVIDIA/TensorRT-LLM/pull/14047) **Draft: KV cache manager v2 (C++)** — C++ 版 KV cache manager v2 的大规模重构草稿，仍在进行中，目标是提升多 pool 场景下的管理效率

### Open Issues 值得关注

- [#13123](https://github.com/NVIDIA/TensorRT-LLM/issues/13123) **enable_block_reuse=True crashes Gemma 3 VSWA inflight batching** — KV cache 块复用（prefix caching）在 Gemma 3 可变滑动窗口注意力（VSWA）的 inflight batching 场景下导致崩溃，已关闭但可参考兼容性注意事项

---

## Blogs & 长文

> 以下为近期重要技术长文（非当日发布，24h 外），无当日新发布博文。

- [The State of FP8 KV-Cache and Attention Quantization in vLLM (2026-04-22)](https://vllm.ai/blog/fp8-kvcache) — 系统梳理 vLLM FP8 KV cache 与 attention 量化现状：FA3 FP8 针对 head_dim=64/128 优化 tile size 以减少 register spill；query 量化 fusion 移至 torch 层以支持 torch.compile 融合
- [HiSparse: Turbocharging Sparse Attention with Hierarchical Memory — LMSYS Blog (2026-04-10)](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/) — SGLang HiSparse：将非活跃 KV cache 主动卸载至 host memory，在 256 并发请求时实现基线 3× 吞吐量提升，专为稀疏注意力长上下文场景设计
- [Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT LLM (2026-03-16)](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/) — Skip Softmax 算法将 exp(small negative) ≈ 0 的注意力块跳过，融入 Hopper/Blackwell FlashAttention kernel，最高实现 1.4× 长上下文推理加速

---

## 横向观察

今日三个框架的活动呈现两条清晰主线：

**1. MLA 的工程化深度（SGLang 最集中）**：SGLang 同日出现 MLA draft 修复（#27908）、FlashMLA head 对齐优化（#27954）以及 MLA + Mamba 混合模型支持（#22957），体现 MLA 已从"能跑"进入"稳定化"阶段。vLLM 的 DSA/sparse MLA 在 Blackwell Ultra (SM121) 上的 backend 缺失问题（#45317）则说明新硬件适配仍是短板。

**2. Disaggregated Prefill 的 KV 路由（vLLM 为主）**：vLLM 同日两个 NIXL/Mooncake 相关 PR（#45340、#45337）聚焦 CP+GQA 场景下的 KV block 计数与验证，显示 PD 分离架构工程化正在提速。TensorRT-LLM 的 `reset_prefix_cache` API 合并也指向多租户 prefix cache 管理的持续完善。
