# Attention Daily — 2026-06-18

## TL;DR

- **vLLM 合并 DSv4 FlashInfer 稀疏索引缓存**：通过缓存 FlashInfer 稀疏索引元数据，DeepSeek-V4 推理 TTFT 降低 2%~4%，同日还合并 FlexAttention 的 CUDA graph 兼容性修复。([#45863](https://github.com/vllm-project/vllm/pull/45863), [#45232](https://github.com/vllm-project/vllm/pull/45232))
- **vLLM 大型 MLA DCP PR 开放审查**：为 DeepSeek-V2/R1 + Kimi-K2.5 引入 MLA decode 的 query replication，直接影响分布式 MLA 推理架构。([#45964](https://github.com/vllm-project/vllm/pull/45964))
- **TensorRT-LLM DSA 自适应分块 PR 进入草案**：Dynamic Sparse Attention 针对长序列新增自适应 prefill chunk size，同期还有 skip-softmax + FP8 KV 的 paged context 支持草案。([#15459](https://github.com/NVIDIA/TensorRT-LLM/pull/15459), [#15442](https://github.com/NVIDIA/TensorRT-LLM/pull/15442))
- **SGLang MLA KV cache bf16 支持开发中**：tokenspeed_mla kernel 新增 bf16 KV cache 草案 PR，同期开放 FA3 skip-kv-cache embedding 快速路径控制选项。([#28570](https://github.com/sgl-project/sglang/pull/28570), [#28580](https://github.com/sgl-project/sglang/pull/28580))
- **TensorRT-LLM chunked-prefill 同步 bug 曝光**：chunked-prefill fallback 路径与 `llm_args.enable_chunked_prefill` 字段存在脱同步，已有对应修复 PR。([#15463](https://github.com/NVIDIA/TensorRT-LLM/issues/15463), [#15467](https://github.com/NVIDIA/TensorRT-LLM/pull/15467))

---

## vLLM

### Merged PRs

- **#45863** [[DSv4 Perf] DSv4 FlashInfer sparse index cache for metadata](https://github.com/vllm-project/vllm/pull/45863) — 在 DeepSeek-V4 推理中缓存 FlashInfer 稀疏索引元数据，避免重复计算，实测 TTFT 降低 2%~4%。
- **#45917** [[Bugfix] Pass TP group to FlashInfer all-reduce fusion](https://github.com/vllm-project/vllm/pull/45917) — 修复张量并行场景下 FlashInfer all-reduce fusion 缺少 TP group 参数的问题。
- **#45879** [Fix NixlConnector handshake block_len validation for GQA-replicated KV heads](https://github.com/vllm-project/vllm/pull/45879) — 修正 GQA 场景下 KV head 复制后 NixlConnector 握手时 block 长度校验逻辑错误。
- **#45849** [[BUG] fix hidden states nan for hybrid attention models](https://github.com/vllm-project/vllm/pull/45849) — 修复混合 attention 模型（full attention + 线性 attention 层混合）推理时出现 NaN 的数值稳定性问题。
- **#45831** [[Bugfix][PD] Fix DSV4 disaggregated serving](https://github.com/vllm-project/vllm/pull/45831) — 修复 DeepSeek-V4 在 prefill/decode 分离部署模式下的运行时错误。
- **#45720** [[Bugfix][ROCm] Fix MiniMax-M3 FP8 KV cache dtype](https://github.com/vllm-project/vllm/pull/45720) — 修正 ROCm 路径下 MiniMax-M3 FP8 KV cache 数据类型错误。
- **#45595** [[KV Connector][Offloading] Avoid blocking engine to flush offloads on idle](https://github.com/vllm-project/vllm/pull/45595) — KV offloading 在引擎空闲时不再阻塞主线程等待刷写，改为异步触发。
- **#45232** [[FlexAttention] make custom mask mods fully cudagraphable](https://github.com/vllm-project/vllm/pull/45232) — FlexAttention 自定义 mask 修改器现完全支持 CUDA graph capture，消除原有的 eager-break 限制。

### Open PRs / Issues 值得关注

- **#45964** [[Attention][MLA][DCP] Query replication for MLA decode (DeepSeek-V2/R1 + Kimi-K2.5)](https://github.com/vllm-project/vllm/pull/45964) — 为 DCP（分布式 checkpoint）场景下的 MLA decode 实现 query replication，适配 DeepSeek-V2/R1 和 Kimi-K2.5，4 个子任务已完成 3 个，关键程度高。
- **#45966** [[Kernel][DCP][MLA] Pre-reserve packed A2A decode workspace](https://github.com/vllm-project/vllm/pull/45966) *(Draft)* — 配合 #45964，提前预留 MLA decode 中 All-to-All 通信所需的打包 workspace，避免运行时动态分配开销。
- **#45947** [[Model Runner V2] Enable cross layers KV Cache](https://github.com/vllm-project/vllm/pull/45947) — 在 Model Runner V2 中启用跨层共享 KV Cache，进一步降低显存碎片化。
- **#45946** [[Kernel][XPU] Use Triton tensor descriptor for output store in lightning attention](https://github.com/vllm-project/vllm/pull/45946) — XPU 路径下用 Triton tensor descriptor 优化 lightning attention 输出写回效率。
- **#45888** [[Bug]: Kimi K2.5 garbage output with FlashInfer CUTLASS linear backend when autotune enabled](https://github.com/vllm-project/vllm/issues/45888) — 开启 FlashInfer autotune 后 CUTLASS 线性 attention backend 输出乱码，已有多用户复现。
- **#45856** [[Bug]: Hybrid SWA model crashes with 'Cannot get N free blocks from the pool'](https://github.com/vllm-project/vllm/issues/45856) — 滑窗 attention 混合模型在并发请求下触发 KV 内存池耗尽崩溃。
- **#45847** [[Bug]: Kimi-K2.6 VIT attention dispatch asserts on SM120 in flash_fwd_sm100](https://github.com/vllm-project/vllm/issues/45847) — Kimi-K2.6 视觉 attention 在 SM120（Blackwell）上触发 flash_fwd_sm100 断言失败。

### Commits 直推 main

（本周期无法枚举外部仓库 commit，以上 merged PR 为等效记录。）

---

## SGLang

### Merged PRs

- **#28568** [Use get_parallel() for parallel dimensions in the model forward path](https://github.com/sgl-project/sglang/pull/28568) — 重构并行维度访问逻辑，通过统一的 `get_parallel()` 接口管理并行拓扑状态，与 attention/decode kernel 路由相关的并行参数读取因此标准化。

### Open PRs / Issues 值得关注

- **#28580** [FA3: gate fa_skip_kv_cache embedding fast path behind --prefill-only-disable-kv-cache](https://github.com/sgl-project/sglang/pull/28580) — 为 FlashAttention-3 的 skip-kv-cache embedding 快速路径新增命令行开关，避免在 prefill 时意外跳过 KV 写入。
- **#28579** [[spec decoding] fully overlap spec decoding for hybrid linear attention backend](https://github.com/sgl-project/sglang/pull/28579) — 在混合线性 attention backend 上实现 speculative decoding 的完全计算-通信重叠，主要面向 NPU 场景。
- **#28578** [[misc] Trim dead code in trtllm_mha page-table backend; reuse eager page-table buffer](https://github.com/sgl-project/sglang/pull/28578) — 清理 TRT-LLM MHA 页表 backend 中的死代码，复用 eager 路径的页表 buffer 以减少内存分配。
- **#28570** [Support bf16 KV cache in tokenspeed_mla](https://github.com/sgl-project/sglang/pull/28570) *(Draft)* — 为 tokenspeed_mla 专用 kernel 新增 bf16 KV cache 数据类型支持，当前仅支持 fp16。
- **#22168** [[Feature] AttentionPack: Low-Rank KV Cache Compression for Memory-Efficient VLM Inference](https://github.com/sgl-project/sglang/issues/22168) — 提案将低秩矩阵分解用于 VLM KV cache 压缩，减少视觉 token 的显存占用，目前处于 open 讨论阶段。

### Commits 直推 main

（同上，以 merged PR 记录为准。）

---

## TensorRT-LLM

### Merged PRs

（今日无 attention/KV 相关 PR 合并，以下均为 open/draft 状态。）

### Open PRs / Issues 值得关注

- **#15459** [DSA: adaptive indexer prefill chunk size for long sequences](https://github.com/NVIDIA/TensorRT-LLM/pull/15459) *(Draft)* — Dynamic Sparse Attention 针对超长序列新增自适应 prefill chunk size 分配策略，避免固定分块导致的显存与计算浪费。
- **#15442** [Enable paged context for skip-softmax fp8 kv](https://github.com/NVIDIA/TensorRT-LLM/pull/15442) *(Draft)* — 在 paged context FMHA 路径下启用 skip-softmax 与 FP8 KV cache 组合，扩展长上下文低精度推理能力。
- **#15466** [Add semantic KV cache connector example](https://github.com/NVIDIA/TensorRT-LLM/pull/15466) — 新增语义 KV cache connector 示例，展示按语义相似度复用 KV cache 的接入方式。
- **#15467** [Sync llm_args.enable_chunked_prefill with chunked-prefill fallback gates](https://github.com/NVIDIA/TensorRT-LLM/pull/15467) — 修复 chunked-prefill fallback 逻辑与 `llm_args.enable_chunked_prefill` 字段之间的状态不同步问题。
- **#15462** [Reserve KV cache slots for concurrent decode in V2](https://github.com/NVIDIA/TensorRT-LLM/pull/15462) — KVCacheManagerV2 在并发 decode 场景下预留足够 slot，防止因竞争导致的调度死锁。
- **#15460** [Fix stale sparse attention kwargs](https://github.com/NVIDIA/TensorRT-LLM/pull/15460) — 修复 sparse attention 配置参数未刷新导致的过期 kwargs 传入问题。
- **#15429** [Support cross-attention with FlashInfer TRTLLM-Gen kernels on Blackwell](https://github.com/NVIDIA/TensorRT-LLM/pull/15429) — 为 Blackwell GPU 上的 TRTLLM-Gen FlashInfer kernel 添加 cross-attention 支持。
- **#15454** [Fix cross KV sparse attention config kwarg](https://github.com/NVIDIA/TensorRT-LLM/pull/15454) — 修复 cross-attention 路径下 sparse attention 配置 kwarg 传递错误。
- **#15463** [[Bug]: chunked-prefill fallback does not synchronize llm_args.enable_chunked_prefill](https://github.com/NVIDIA/TensorRT-LLM/issues/15463) — 已确认 bug，chunked-prefill 回退路径不更新全局配置字段，导致后续检查读到旧状态。
- **#15401** [[Bug]: KVCacheManagerV2: windowed pool min_slots underflow causes scheduler deadlock](https://github.com/NVIDIA/TensorRT-LLM/issues/15401) — KVCacheManagerV2 滑窗池 `min_slots` 下溢触发调度死锁，属于严重稳定性问题。
- **#15344** [[Bug]: SM121 excluded from MLA block-reuse and chunked-prefill allowlists](https://github.com/NVIDIA/TensorRT-LLM/issues/15344) — Blackwell SM121 架构未被列入 MLA block-reuse 及 chunked-prefill 白名单，导致该型号 GPU 无法使用这两项优化。

---

## Blogs & 长文

- [HiSparse: Turbocharging Sparse Attention with Hierarchical Memory](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/) — SGLang 团队介绍 HiSparse：通过分层内存管理将非活跃 KV cache 主动卸载至 CPU 内存，同时在 GPU HBM 维护热数据 buffer，从而在长上下文场景下突破 GPU 显存瓶颈，稀疏 attention 与 CPU 扩展 KV 组合实现大幅上下文窗口扩展。（4 月发布，本周期内仍是最值得关注的技术长文。）
- [Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT LLM](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/) — NVIDIA 介绍 skip softmax 稀疏 attention 算法：利用 exp(负数)≈0 的性质，在 Hopper/Blackwell FlashAttention kernel 中跳过贡献可忽略的 attention block，TTFT 与 TPOT 均获最高 1.4× 加速，无需重训练。（3 月发布，配合今日 #15442 草案 PR 阅读更佳。）

---

## 横向观察

**DSA/稀疏 attention 同时在三家推进**：vLLM 合并了 DSv4 FlashInfer sparse index cache（#45863），TensorRT-LLM 开出 DSA 自适应分块草案（#15459）及 skip-softmax + FP8 paged context 草案（#15442），SGLang 已在 v0.5.13 中落地 HiSparse。三家均在从不同角度压缩稀疏 attention 的计算和内存开销，技术路径各有侧重：vLLM 聚焦元数据缓存、TRT-LLM 聚焦 chunk 自适应与 softmax 剪枝、SGLang 聚焦 KV 分层卸载。

**MLA 进入多维扩展期**：vLLM 正在 review 的 #45964 将 MLA decode 延伸至 DCP 并行场景；SGLang 的 #28570 补全 bf16 KV cache 数据类型；TRT-LLM 则面临 SM121 MLA 兼容性缺口（#15344）。MLA 核心实现已基本稳定，当前重心在硬件覆盖广度和数据类型精细化。
