# Attention Daily — 2026-05-23

## TL;DR

- **vLLM** 将 DeepSeek V4 Sparse MLA 实现从通用 attention 后端移入独立模型目录（#43149），引入平台无关抽象基类，CUDA/ROCm 子类在 init 时一次性选定。[→](https://github.com/vllm-project/vllm/pull/43149)
- **SGLang** 合并 AMD MI355 DeepSeek V4 MLA 扩展路径 fused dispatch 优化（#25977），修正 topk 阈值和 TP>1 fallback，消除 prefill 阶段 1.5–5 GB 中间 `gathered_kv` 缓冲区及约 414 µs 额外 kernel launch。[→](https://github.com/sgl-project/sglang/pull/25977)
- **TRT-LLM** 合并 FlashInfer trtllm-gen FMHA 整体优化（#12525），attention setup 下沉至 C++/nanobind，缓存 per-layer 状态，关闭 shared paged index，默认启用 trtllm-gen 路径。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/12525)
- **vLLM** 开放 PR #43374 实验性 session KV eviction with attention sinks，新增 `AsyncLLM.evict_session_token_range()` API，为超长会话引入 KV 显式淘汰策略。[→](https://github.com/vllm-project/vllm/pull/43374)
- 三框架当日均有 **DeepSeek V4 MLA/SWA** 相关修复合并，该模型的 attention 路径（MLA + SWA 混合 + FP8 量化）仍处于密集 hardening 阶段。

---

## vLLM

### Merged PRs

- **#43149** DeepSeek V4 Sparse MLA 重构 — 将 V4 sparse-MLA forward 路径从 `v1.attention.backends` 移入 `vllm/models/deepseek_v4/attention/`，引入 `DeepseekV4SparseMLAAttentionImpl` 抽象，CUDA/ROCm 子类在 init 时选定，清晰化平台无关 forward 逻辑。[→](https://github.com/vllm-project/vllm/pull/43149)

- **#38822** FlashInfer TRTLLM 后端支持 head_dim=512 — 扩展 FlashInfer backend 支持的 head size 列表，补全 Blackwell 上 512-dim attention head 模型的支持缺口。[→](https://github.com/vllm-project/vllm/pull/38822)

- **#42650** FlashInfer/Triton metadata 构建器 num_qo_heads bug 修复 — 修复从模型 config 而非实际 Attention 层读取 `num_qo_heads` 导致的非法内存访问，解决特定模型（如 Laguna XS.2）的 KV cache group 尺寸不匹配问题。[→](https://github.com/vllm-project/vllm/pull/42650)

- **#35045** Model Runner V2 支持 KV cache 层间共享 — 在 Model Runner V2 框架下新增 KV cache 跨层共享能力，配套端到端测试覆盖。[→](https://github.com/vllm-project/vllm/pull/35045)

- **#43371** MooncakeStore KV Connector 双队列 bug 修复 — 修复外部 KV cache 命中的请求被同时入发送和接收队列，导致 double delayed-free 内存损坏。[→](https://github.com/vllm-project/vllm/pull/43371)

- **#43427** FlashInfer GDN 检测错误运行时库 — `nvidia-cutlass-dsl[cu13]` 打包冲突会静默破坏 Blackwell GDN prefill kernel，现改为显式报错。[→](https://github.com/vllm-project/vllm/pull/43427)

### Open PRs / Issues 值得关注

- **#43374** 实验性 session KV eviction with attention sinks — 新增 `AsyncLLM.evict_session_token_range()` API，为超长会话提供带 attention sink 的 KV token 逐出机制。[→](https://github.com/vllm-project/vllm/pull/43374)

- **#42175** Gemma4 统一 FlashAttention-4 + mm_prefix 支持 — 在 Hopper GPU 上为 Gemma4 默认启用 FA4，并扩展 flashattention mm_prefix 覆盖多模态场景。[→](https://github.com/vllm-project/vllm/pull/42175)

- **#38476** TRITON_MLA_SPARSE 后端（SM80/SM120/SM121）— 为 GLM-5、DeepSeek V3.2 等 DSA sparse MLA 模型在 Ampere/Blackwell 上提供 Triton kernel 支持，正积极推进。[→](https://github.com/vllm-project/vllm/pull/38476)

- **#43355** 原生 CUDA fused RoPE + KV cache write op — 为 flash_attn 提供可选的融合 RoPE 写 KV 路径，减少 kernel launch 次数。[→](https://github.com/vllm-project/vllm/pull/43355)

### Commits 直推 main

（MCP 权限仅限目标仓库，无法直接拉取 commits；以上合并 PR 已覆盖当日主要 attention 相关变更。）

---

## SGLang

### Merged PRs

- **#25977** AMD MI355 DeepSeek V4 MLA extend 路径 fused dispatch 优化 — 修复 Triton MLA dispatch 两处 bug：c128 层因 topk 阈值偏低误入慢路径（`gather_dequant + unified_sparse_decode`），TP>1 时 h_q≤64 触发产生 5 GB 中间缓冲区的 3-chunk fallback。修复后 prefill 阶段节省约 414 µs kernel launch 并消除 1.5–5 GB `gathered_kv` 临时张量。[→](https://github.com/sgl-project/sglang/pull/25977)

- **#23351** NSA piecewise CUDA graph 支持 — 修复 GLM-5/DSV3.2 使用 Native Sparse Attention（NSA）后端时 piecewise CUDA graph 失效问题，将 `_store_index_k_cache` 等 NSA 索引操作暂时排除出 graph capture。[→](https://github.com/sgl-project/sglang/pull/23351)

- **#25110** RadixLinearAttention 支持 BCG（breakable CUDA graph）— 修复 Qwen3.5、Kimi-Linear 等线性注意力混合模型在 `--enable-breakable-cuda-graph` 下 linear-attn kernel 被错误 capture 导致的静默输出错误。[→](https://github.com/sgl-project/sglang/pull/25110)

- **#25844** `/server_info` 暴露 KV-event publisher 端点 — 新增 `kv_events` 字段，KV-aware 路由器可通过 worker 自省发现发布端点，无需运维手动协调端口。[→](https://github.com/sgl-project/sglang/pull/25844)

- **#26017** trtllm_mla 跳过不必要的 chunk metadata 初始化 — 避免 TRT-LLM MLA 后端无条件调用 `init_mha_chunk_metadata`，减少冗余开销。[→](https://github.com/sgl-project/sglang/pull/26017)

### Open PRs / Issues 值得关注

- **#26088** GLM-4.7-Flash 独立 MLA 实现 + MLA NextN/MTP — 为 GLM 最新版本提供独立 MLA 路径及多步预测支持。[→](https://github.com/sgl-project/sglang/pull/26088)

- **#23292** MLA Prefill Context Parallel（1/N）— MLA 模式下 prefill 阶段 Context Parallel 支持，长上下文大规模推理基础工作。[→](https://github.com/sgl-project/sglang/pull/23292)

- **#22679** EAGLE + sliding-window attention 双后端均失效（Issue）— Gemma 2/3、EXAONE-4.5 等 SWA 模型与 EAGLE 投机解码不兼容，SWA metadata 未在 draft/verify 分支中填充，flashinfer 和 triton 后端均复现。[→](https://github.com/sgl-project/sglang/issues/22679)

- **#26092** HiCache + HiSparse 混合 PD 调度死锁（Issue）— prefill 侧 HiCache、decode 侧 HiSparse 时 prefill scheduler 挂起，HTTP 健康检查超时，路由器报 prefill 不可用。[→](https://github.com/sgl-project/sglang/issues/26092)

### Commits 直推 main

（同上，已由 PR 数据覆盖。）

---

## TensorRT-LLM

### Merged PRs

- **#12525** FlashInfer trtllm-gen FMHA 整体优化 — attention setup 从 Python 下沉至 C++/nanobind，缓存 per-layer FlashInfer 后端状态，关闭 shared paged index（与 TRT-LLM 独立 K/V block table 设计匹配），统一 KV 缓冲区计算，默认启用 trtllm-gen attention 路径。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/12525)

- **#14133** CuteDSL paged MQA decode kernel 调优 — 将 atom-split 选择策略从"最小 HBM"改为"最小调度波次、最大 SM 占用率"，覆盖 FP4/FP8 两条 DSL 路径。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/14133)

- **#14403** DeepSeek V4 MTP SWA scratch reuse rewind 修复 — 修复 sliding window attention scratch 分配回退时未正确保存 rewind 状态、未计入额外 KV tokens 的 bug，影响 MTP（multi-token prediction）路径正确性。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/14403)

- **#14433** DeepSeek V4 FP8 Q-quant 张量形状 bug — `q_pe` 由 2D `[N, H*rope_dim]` 修正为 3D `[N, H, rope_dim]`，解决 FP8 KV cache 启用时 `thop.attention` 的 TORCH_CHECK 断言失败。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/14433)

- **#14435** 前缀缓存路由器 salt-aware 修复 — `KVCacheAwareADPRouter` 兼容 KVCacheManagerV2，并正确传递 `cache_salt_id`，确保 salted 请求命中正确的 prefix cache 命名空间。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/14435)

- **#14307** KV-aware ADP router 冷启动预热 — 首批请求轮询分发到所有 rank，使各 rank 均衡预热系统提示 KV cache 后再启用 cache-affinity 打分，防止流量全打到第一个热点 rank。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/14307)

- **#12928** KV cache manager v2 + disaggregated serving 修复 — 引入 VMM-aware 内存描述符拆分，增加分布式 KV 缓存序列化，修复 Python transceiver 相关 bug。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/12928)

### Open PRs / Issues 值得关注

- **#14396** Cascade attention：比 MMHA 快 4.6x（Open PR）— 正在审查中，潜在显著 decode attention 性能提升。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/14396)

- **#13428** FlashInfer MLA attention 后端支持 — TRT-LLM 原生 MLA 后端，对接 DeepSeek 系列模型，正在推进。[→](https://github.com/NVIDIA/TensorRT-LLM/pull/13428)

- **#12542** 分布式服务 KV 缓存竞态死锁（Bug Issue）— disaggregated serving 中 async CacheSender 与 reuse tree 淘汰竞争，导致 decode 端 `std::future::get()` 永久阻塞，整条 pipeline 死锁。[→](https://github.com/NVIDIA/TensorRT-LLM/issues/12542)

### Commits 直推 main

（同上，已由 PR 数据覆盖。）

---

## Blogs & 长文

- **vLLM × Novita AI: PegaFlow 外部 KV Cache（2026-05-18）** — 介绍以独立 Rust 进程作为 vLLM 外部 KV cache 服务的实现方式，适合生产级跨请求前缀共享场景。[→](https://blog.vllm.ai/)
- **SGLang DeepSeek-V4 Day 0 支持（2026-04-25）** — 涵盖 ShadowRadix prefix cache、HiSparse CPU-extended KV 等注意力/缓存新特性，为过去 24 小时内最近一篇相关 blog。[→](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)

（过去 24 小时内三家团队均无新 blog 发布。）

---

## 横向观察

今日三框架在 **DeepSeek V4 MLA / SWA attention 路径**上同步活跃：vLLM 重构 sparse MLA 代码结构，SGLang 修复 AMD 路径的 Triton MLA dispatch 阈值，TRT-LLM 修复 SWA scratch reuse rewind 与 FP8 Q-quant 形状 bug。这一模式表明 DeepSeek V4 的 MLA + SWA 混合 attention 路径（含 FP8/FP4 量化）在三个框架中均处于 hardening 阶段——共享架构创新的同时，各框架在各自的硬件平台和量化路径上分别遇到并修复了不同的实现细节问题。
