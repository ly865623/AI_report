# Attention Daily — 2026-06-20

## TL;DR

- **vLLM 三连发 sparse MLA / DCP**：同日新开 #46189（Hopper sparse MLA 新后端，TPOT 提升 71.8%）、#46178 和 #46145（两条独立的 Decode Context Parallelism 路线，分别支持 FLASHMLA_SPARSE 和 fp8 KV），指向对 GLM-5.x / DeepSeek 超长上下文场景的集中攻坚。[[#46189]](https://github.com/vllm-project/vllm/pull/46189) [[#46178]](https://github.com/vllm-project/vllm/pull/46178) [[#46145]](https://github.com/vllm-project/vllm/pull/46145)
- **TensorRT-LLM 推进 MLA 库化**：两条 Draft PR（#15375 FP4 MLA、#15333 CuteDSL MLA）同步将 DeepSeek 风格 MLA decode 封装进 FMHA 统一接口，Blackwell 跨架构支持意图明显。[[#15375]](https://github.com/NVIDIA/TensorRT-LLM/pull/15375) [[#15333]](https://github.com/NVIDIA/TensorRT-LLM/pull/15333)
- **TRT-LLM gRPC KV 事件流**：#15493 为外部路由器暴露 `SubscribeKvEvents` 接口，实测 TTFT 在缓存命中时提升约 7×。[[#15493]](https://github.com/NVIDIA/TensorRT-LLM/pull/15493)
- **SGLang 路由器 RadixTree 分片**：#28756 将全局 RwLock 切分为 32 个独立分片，高并发下路由延迟从 288µs 降至 2µs。[[#28756]](https://github.com/sgl-project/sglang/pull/28756)
- **SGLang DSA 内存修复**：#28752 修复 HiSparseDSA 因 `host_to_device_ratio` 未缩放导致的启动 OOM 问题。[[#28752]](https://github.com/sgl-project/sglang/pull/28752)

---

## vLLM

### Merged PRs

- **#40410** [merged 2026-04-27，今日有新活动] 在 draft prefill 前跳过注意力元数据重建，减少 speculative decode 路径上不必要的 CPU 开销。[[链接]](https://github.com/vllm-project/vllm/pull/40410)

### Open PRs / Issues 值得关注

- **#46189** [open] 新增 `FLASH_ATTN_MLA_SPARSE` 后端用于 Hopper 上的稀疏 MLA — 基于 `flash_attn_varlen_func(fa_version=3)` 实现 BF16 KV decode，支持 GLM-5.1-FP8（64 头、576 压缩 KV 维、top-k 2048），TP=8 时通过头填充满足 FlashMLA 内核约束，TPOT 最高提升 71.8%。当前仅限 Hopper (SM90)，不支持 DCP 和 FP8 KV。[[链接]](https://github.com/vllm-project/vllm/pull/46189)

- **#46145** [open] 为稀疏 MLA（GLM-5.2）启用 Decode Context Parallelism，支持 bf16 和 fp8 KV — 核心算法是分布式全局 top-k：各 DCP rank 在本地 KV shard 上计算 logit 并取局部 top-K，all-gather 后合并全局最优。实测 8×H200：DCP=2 时 KV 容量 1.96×，DCP=4 时 4.78×，已在 1M 上下文生产场景验证。[[链接]](https://github.com/vllm-project/vllm/pull/46145)

- **#46178** [open] 为 FLASHMLA_SPARSE 后端实现 DCP 支持（DeepSeek Sparse Attention） — 修改 `FLASHMLA_SPARSE` 返回 decode LSE 用于 softmax 合并，添加 DCP-aware 稀疏索引元数据及跨 rank 索引重映射，目标场景为 16×H100 上运行 GLM-5.2 (758B, 1M 上下文)。[[链接]](https://github.com/vllm-project/vllm/pull/46178)

- **#46114** [open] 修复 ROCm TRITON_MLA 在上下文并行下的 chunk 对齐问题 — bugfix，防止 context parallelism 路径下 MLA chunk 边界错位。[[链接]](https://github.com/vllm-project/vllm/pull/46114)

- **#46192** [open] 在 RDNA4 (gfx1201) 上启用 AITER 统一注意力 — 将 AMD 新架构纳入 ROCm 注意力支持矩阵。[[链接]](https://github.com/vllm-project/vllm/pull/46192)

- **#46191** [open] ROCm fp8 KV paged decode 避免 fp32 中转反量化 — 性能优化，去除不必要的 fp32 round-trip，直接在 fp8 精度下完成 paged decode dequant。[[链接]](https://github.com/vllm-project/vllm/pull/46191)

- **#45363** [open] 在 `CuMemAllocator.sleep()` 取消 GPU VA 映射前排空 in-flight KV offload 传输 — bugfix，防止 KV offload 正在传输时显存地址被提前释放导致悬空指针。[[链接]](https://github.com/vllm-project/vllm/pull/45363)

- **#40638** [open] 将 FlashInfer `mm_bf16` 接入 vLLM 内核后端 — 扩展可用 GEMM 后端选择范围。[[链接]](https://github.com/vllm-project/vllm/pull/40638)

### Commits 直推 main

今日无直推 main 的 attention 相关 commit（均通过 PR 流程）。

---

## SGLang

### Merged PRs

- **#28091** [merged] 修复多适配器 LoRA 快速路径正确性并兼容 flashinfer 0.6.12 — 确保 LoRA 多适配器路径与新版 FlashInfer 接口兼容。[[链接]](https://github.com/sgl-project/sglang/pull/28091)

- **#28677** [merged] 为 prefill budget 和 MLP-sync 自动调优正确分配 eager 静态缓冲区 — 防止 static buffer 在大 prefill budget 下欠分配。[[链接]](https://github.com/sgl-project/sglang/pull/28677)

### Open PRs / Issues 值得关注

- **#28756** [open] 将 cache-aware-zmq 路由器的 RadixTree 拆分为 32 个分片以消除读写锁竞争 — 将单一全局 `RwLock` 按 chain root block hash 分为 32 个独立锁定分片；并发 16 时 TTFT 开销从 +37ms 降至 ~0ms，microbench 竞争 match 从 288µs 降至 2µs。[[链接]](https://github.com/sgl-project/sglang/pull/28756)

- **#28752** [open] 修复 HiSparseDSA token-to-kv pool 内存 budget 中 `host_to_device_ratio` 未被缩放的问题 — `_compute_cell_size` 对 indexer 项未乘以比率，导致 ratio > 1 时启动 OOM；同时修复浮点比率未转 int 导致张量分配失败。[[链接]](https://github.com/sgl-project/sglang/pull/28752)

- **#28734** [open] 修复 ROCm 上使用 Quark PTPC FP8 量化的 MLA 模型（GLM-5.2 GlmMoeDsa）加载和推理失败 — gfx95 路径融合 RMSNorm 与 FP8 量化输出为 3-tuple，五处靶向修复确保 dsa_indexer 和 fp8 utils 正确解包；MI355X GSM8K 准确率达 93.93%。[[链接]](https://github.com/sgl-project/sglang/pull/28734)

- **#28755** [open] 用 chunk cache 上限约束 SWA（Sliding Window Attention）pool 大小 — 防止 SWA 内存池在长序列场景下过度分配。[[链接]](https://github.com/sgl-project/sglang/pull/28755)

- **#28757** [open] AMD / GLM5：跳过 HIP indexer MQA logits 的冗余 -inf 预填充 — 去除不必要的初始化步骤，降低 MQA 路径 overhead。[[链接]](https://github.com/sgl-project/sglang/pull/28757)

- **#28335** [open] Apple Silicon：为 MLX backend 添加 paged attention 元数据协议 — 扩展 MLX 后端支持 vLLM 风格的 paged attention 调度接口。[[链接]](https://github.com/sgl-project/sglang/pull/28335)

### Commits 直推 main

今日无直推 main 的 attention 相关 commit。

---

## TensorRT-LLM

### Merged PRs

今日无 attention / KV-cache 相关 PR 合并。

### Open PRs / Issues 值得关注

- **#15375** [draft] 将 FP4 MLA 封装为 FMHA 统一接口 — 为 PyTorch 后端新增 FP4 MLA FMHA 实现，包含 NVFP4 KV cache、CuTile / CuTe DSL FP4 MLA decode 后端及 MTP 集成；DeepSeek V3 Lite 基准准确率 61.07%（cutile 后端）。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/15375)

- **#15333** [open] 将 CuteDSL MLA decode 封装为 FMHA 统一接口 — 与 #15375 并行，专注 CuteDSL 路径的 MLA decode FMHA 封装。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/15333)

- **#15429** [open] 在 Blackwell 上通过 FlashInfer TRTLLM-Gen 内核支持 cross-attention — 使 T5/BART 等编码器-解码器模型的 cross-attention 从 THOP fallback 迁移到 FlashInfer/TRTLLM-Gen 路径；新增 BART 和 T5 集成测试（含 fp8 KV cache）。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/15429)

- **#15493** [draft] gRPC 实现 `SubscribeKvEvents` KV 缓存事件流 — 将 TRT-LLM 异步 KV cache 事件（stored / removed）转换为 protobuf 格式流式推送给外部路由器，取代近似前缀树；H100 + TinyLlama 实测缓存命中 TTFT 提升约 7×。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/15493)

- **#15106** [open] 基于 `BaseResourceManager` 实现 KV cache 压缩管理框架 — 提供可插拔的 KV 压缩 manager 抽象层，供后续 KV 量化 / 剪枝策略复用。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/15106)

- **#15462** [open] 在 V2 调度器中为并发 decode 预留 KV cache slot — 防止高并发 decode 场景下 KV slot 分配竞争。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/15462)

- **#15422** [open] 加固 disagg cache transceiver 的 teardown 逻辑 — 修复分布式 prefill/decode 分离场景下缓存传输通道关闭时的竞态。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/15422)

### Commits 直推 main

今日无直推 main 的 attention 相关 commit。

---

## Blogs & 长文

今日（2026-06-19/20）三个团队均无新博客或长文发布。

近期值得参考的背景材料：
- [SGLang HiSparse: 层级内存稀疏注意力](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/) — SGLang 团队，2026-04-10
- [vLLM Triton Attention Backend Deep Dive](https://blog.vllm.ai/2026/03/04/vllm-triton-backend-deep-dive.html) — 2026-03-04

---

## 横向观察

**三框架同日均在推进 MLA 生态**：vLLM 新增 Hopper sparse MLA 后端并同步上线两条 DCP 路线，TRT-LLM 推进 FP4 MLA 和 CuteDSL MLA 的 FMHA 库化，SGLang 修复 ROCm 上 PTPC FP8 量化 MLA 的推理问题——背景均指向 DeepSeek / GLM 系列大模型在超长上下文场景下的实际部署需求。KV cache 管理（offloading、disagg、event-streaming、slot 预留）同样是三家当日共同的活跃方向，说明 attention 计算与 KV 调度的协同优化已成为主战场。
