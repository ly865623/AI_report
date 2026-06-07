# Attention Daily — 2026-06-07

## TL;DR

- **vLLM 四项合并**：DeepSeek V4 Sparse MLA 元数据与 V3.2 解耦（[#44699](https://github.com/vllm-project/vllm/pull/44699)）、ROCm 上 sparse-MLA forward 融合算子替换 torch.cat（[#42838](https://github.com/vllm-project/vllm/pull/42838)）、异步 KV 加载死锁修复（[#44560](https://github.com/vllm-project/vllm/pull/44560)）、Qwen3.5 混合 prefill+decode 批次路由优化（[#44700](https://github.com/vllm-project/vllm/pull/44700)）。
- **SGLang 两项合并**：MLA EAGLE draft CUDA-graph 中 topk>1 时 kv_indices 分配不足修复（[#27460](https://github.com/sgl-project/sglang/pull/27460)）；speculative decoding 每步 KV 预留逻辑统一（[#27458](https://github.com/sgl-project/sglang/pull/27458)）。
- **TRT-LLM Q3 路线图公开**：Issue [#15044](https://github.com/NVIDIA/TensorRT-LLM/issues/15044) 明确列出 MLA 内核、FP4 attention、Video Sparse Attention 和 Attention2D 为 Q3 2026 重点方向。
- **三框架同向**：vLLM、SGLang、TRT-LLM 均在全力推进 DeepSeek V4（GLM-5）MLA 支持；KV cache 精细化管理（水位线、块哈希、复用策略）同步在三家演进。
- **Blackwell 新前沿**：SGLang PR [#27455](https://github.com/sgl-project/sglang/pull/27455) 为 SM120 (Blackwell) 添加 FlashInfer sparse MLA decode；vLLM [#43477](https://github.com/vllm-project/vllm/pull/43477) 为 SM120 使能 DeepSeek V4 和 GLM-5.1。

---

## vLLM

### Merged PRs

- **[#44699](https://github.com/vllm-project/vllm/pull/44699)** [DSV4] Decouple DS V4 Sparse MLA Metadata from DS V3.2 — 将 DeepSeek V4 的 sparse MLA 元数据处理从 V3.2 路径中解耦，避免两代架构逻辑相互干扰。*(merged 2026-06-07)*
- **[#42838](https://github.com/vllm-project/vllm/pull/42838)** [ROCm][MLA] 用融合 concat_mla_q 替换 sparse-MLA forward_mqa 中的 torch.cat — AMD ROCm 路径下的 MLA 前向推理性能提升，减少中间张量拷贝。*(merged 2026-06-06)*
- **[#44560](https://github.com/vllm-project/vllm/pull/44560)** 修复多个异步 KV 加载并发时的死锁 — 高并发场景下异步 KV cache 传输路径存在的死锁得到修复。*(merged 2026-06-06)*
- **[#44700](https://github.com/vllm-project/vllm/pull/44700)** [PERF][Qwen3.5] 分离混合 prefill+decode 批次，将 decode 请求路由到 recurrent kernel — Qwen3.5 混合批次下 decode 性能优化，专门利用 recurrent 路径。*(merged 2026-06-06)*

### Open PRs / Issues 值得关注

- **[#44706](https://github.com/vllm-project/vllm/pull/44706)** 修复 LoRA + cache_salt 前缀缓存键冲突 — 用 domain-tag 防止不同 LoRA 适配器之间的 prefix cache 碰撞。
- **[#44594](https://github.com/vllm-project/vllm/pull/44594)** KV cache 水位线（watermark）机制 — 通过预留水位来减少调度器主动抢占请求的频次。
- **[#44389](https://github.com/vllm-project/vllm/pull/44389)** Triton 软件实现 NVFP4 KV cache — 以 Triton 内核支持 4-bit FP4 精度 KV cache，覆盖无硬件 NVFP4 指令的场景。
- **[#44584](https://github.com/vllm-project/vllm/pull/44584)** Triton 统一 attention：对 sliding-window / chunked attention 的 KV-tile 迭代做窗口对齐优化。
- **[#44740](https://github.com/vllm-project/vllm/issues/44740)** [Bug] MTP 投机解码下 CUDA graph 内存估算为负值（-35 GiB），导致 KV cache 严重过度分配并 OOM。
- **[#42545](https://github.com/vllm-project/vllm/issues/42545)** [RFC] Tensor Descriptor (TD) 在 vLLM Triton 内核中的迁移方案 — 明确将 MLA 和 GQA 内核列为迁移优先目标。

### Commits 直推 main

- [`2a983c7`](https://github.com/vllm-project/vllm/commit/2a983c79acdbe78fa62e67eaa87ed4bbb7c8257e) DSV4 Sparse MLA 元数据解耦（同 #44699，via Woosuk Kwon）
- [`bc5745a`](https://github.com/vllm-project/vllm/commit/bc5745a00f58eb55b7c53078995edcfbefc02928) ROCm sparse-MLA fused concat_mla_q（同 #42838，via AMD team）

---

## SGLang

### Merged PRs

- **[#27460](https://github.com/sgl-project/sglang/pull/27460)** 修复 MLA EAGLE draft CUDA-graph 中 topk>1 时 kv_indices 缓冲区分配不足 — 投机解码与 MLA 组合使用时的关键 bug，会导致 CUDA graph 运行时越界。*(merged 2026-06-06)*
- **[#27458](https://github.com/sgl-project/sglang/pull/27458)** [spec] 将每步 decode KV 预留逻辑统一到一个 helper — 消除了分散在多处的 KV 分配预留重复代码，降低后续维护风险。*(merged 2026-06-06)*
- **[#26588](https://github.com/sgl-project/sglang/commit/f57f8a8afd845ca5f03e229f41d891b727890fd3)** 优化 Gemma4 在 H200 上的 MoE 并扩展 attention 路径 — 结合 BBuf (Xiaoyu Zhang) 的优化，提升 H200 上 Gemma4 的 attention 吞吐。*(merged 2026-06-06)*

### Open PRs / Issues 值得关注

- **[#27455](https://github.com/sgl-project/sglang/pull/27455)** [SM120] 为 DSv4-Flash 新增 FlashInfer sparse MLA decode — Blackwell (SM120) 架构首次获得 FlashInfer sparse MLA decode 支持，涉及全新内核路径。
- **[#27382](https://github.com/sgl-project/sglang/pull/27382)** [AMD] EAGLE target-verify 的 split-KV flash-decode attention（Triton 后端）— AMD ROCm 上 speculative decoding 的 attention 性能专项优化。
- **[#27391](https://github.com/sgl-project/sglang/pull/27391)** 修复 SWA 准入预算少算 HiCache loadback 消耗 — sliding-window attention 与 HiCache 组合时的资源计算 bug。
- **[#27454](https://github.com/sgl-project/sglang/pull/27454)** [HiSparse & HiCache] 支持 mooncake store 层优先布局 — 联合稀疏 attention 与层级缓存的存储后端适配。
- **[#15025](https://github.com/sgl-project/sglang/issues/15025)** [Roadmap] DeepSeek v3.2 (GLM 5) 优化追踪 — 汇总 MLA 内核集成（FlashMLA、FP8 sparse MLA）、KV cache FP8、CP+TP attention 并行等多项进行中工作。

### Commits 直推 main

- [`5160f79`](https://github.com/sgl-project/sglang/commit/5160f7914ebf8e23e9827c7c683675ed9e8373e2) MLA EAGLE kv_indices 修复（同 #27460）
- [`8c47b76`](https://github.com/sgl-project/sglang/commit/8c47b7678a8b9100a0f36672e30bd2ed0eaf15d8) trtllm_mla 后端清理遗留的 init_mha_chunk_metadata（#27403）

---

## TensorRT-LLM

### Merged PRs

（今日无已合并的相关 PR）

### Open PRs / Issues 值得关注

- **[#15047](https://github.com/NVIDIA/TensorRT-LLM/pull/15047)** 修复 SageAttention 内核回归：改用静态调度器 — SageAttention 集成后引入的动态调度器性能倒退，通过切回静态调度器修复。
- **[#14961](https://github.com/NVIDIA/TensorRT-LLM/pull/14961)** 为 attn2d 启用 GQA 与 cross-attention — 扩展二维 attention 架构对 GQA 和 cross-attention 的支持范围。
- **[#14994](https://github.com/NVIDIA/TensorRT-LLM/pull/14994)** kv_cache_manager_v2：批量 SHA-256 哈希块键 — 加速 prefix cache 命中检测，降低哈希计算开销。
- **[#15040](https://github.com/NVIDIA/TensorRT-LLM/pull/15040)** 修正 KV cache 感知路由的代价计算 — 路由层在计算 KV cache 命中率时存在绝对块数计算错误。
- **[#15046](https://github.com/NVIDIA/TensorRT-LLM/pull/15046)** 新增 KV cache 块复用策略接口 — 为上层提供可配置的 KV cache 块淘汰与复用策略，支持优先级和时效性控制。
- **[#14898](https://github.com/NVIDIA/TensorRT-LLM/pull/14898)** Gemma 融合 QK 内核支持 interleaved mRoPE — 在 fused_qk_no_pos 内核中集成 Gemma 的 mRoPE 交错位置编码。
- **[#15044](https://github.com/NVIDIA/TensorRT-LLM/issues/15044)** [Roadmap] Q3 2026 路线图 — 明确规划：混合模型 KV cache 复用、MLA 内核、FP4 attention、Video Sparse Attention 内核、Attention2D + Ring Parallelism（NVL72 目标）。

---

## Blogs & 长文

- [vLLM Triton Attention Backend Deep Dive](https://blog.vllm.ai/2026/03/04/vllm-triton-backend-deep-dive.html)（2026-03-04）— 深度剖析 IBM/Red Hat/AMD 合作开发的 Triton attention 后端：PagedAttention Triton 实现、MLA/GQA 内核设计、跨 GPU 供应商可移植性方案。
- [DeepSeek-V4 on Day 0: From Fast Inference to Verified RL with SGLang](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)（2026-04-25）— SGLang 首日支持 DeepSeek V4，集成 FlashMLA 混合 attention 路径（SWA + extra attention 单次融合 kernel），以及 KV cache 分解推理（disaggregated prefill）。
- [5x Faster TTFT with NVIDIA TensorRT-LLM KV Cache Early Reuse](https://developer.nvidia.com/blog/5x-faster-time-to-first-token-with-nvidia-tensorrt-llm-kv-cache-early-reuse/)（NVIDIA）— 早期 KV cache 复用策略可将 TTFT 降低 5 倍；结合灵活块大小（2-64 token/块）和优先级淘汰协议，全面介绍 TRT-LLM prefix cache 架构。

---

## 横向观察

今日三框架呈现明显的 **MLA + Blackwell 双驱动**态势：

1. **MLA 全面深化**：vLLM 在 DSV4 sparse MLA 元数据解耦和 ROCm 融合算子两条线同步推进；SGLang 修复了 MLA+EAGLE 组合的 CUDA-graph bug，同时为 Blackwell (SM120) 新增 FlashInfer sparse MLA decode；TRT-LLM Q3 路线图将 MLA 内核列为核心目标。三家均在加速 DeepSeek V4 / GLM-5 的 MLA 生产就绪。

2. **KV cache 精细化管理并行演进**：vLLM 引入水位线抢占控制、NVFP4 量化存储；TRT-LLM 同步在做 SHA-256 块哈希加速、块复用策略接口；SGLang 修复 KV 分配不足 bug 并整合 HiCache 层级缓存。方向一致，各有侧重。
