# Attention Daily — 2026-06-10

## TL;DR

- **vLLM 合并 Gemma4 全层 FA4 统一支持**：#42175 将 Gemma4 所有层切换到 FlashAttention-4，并新增 `mm_prefix` 多模态前缀 attention 支持，已于今日凌晨合并。[链接](https://github.com/vllm-project/vllm/pull/42175)
- **vLLM 新开 MLA 异步元数据传输优化 PR**：#45074 通过 pin MLA chunked-context 元数据张量，使 H2D 拷贝真正异步，可降低 MLA prefill 延迟。[链接](https://github.com/vllm-project/vllm/pull/45074)
- **TensorRT-LLM 合并 Hopper XQA RoPE 部分融合**：#15110 为 Laguna（Hopper 系列）XQA kernel 增加 partial RoPE fusion，减少 attention 路径中的 kernel launch 开销。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15110)
- **TensorRT-LLM 合并 KV cache 连接器 block-hash 链路暴露**：#14806 将 KV cache 存储的 block-hash chain 暴露给外部 connector，为跨引擎 prefix 共享铺路。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14806)
- **SGLang 修复 FlashInfer SWA KV pool 问题**（Gemma4 DFlash）：#27737 针对 Gemma4 sliding window attention 在 FlashInfer 后端的 KV pool 分配 bug 提交修复，正在审查中。[链接](https://github.com/sgl-project/sglang/pull/27737)

---

## vLLM

### Merged PRs

- **#42175** [Core][Model] Gemma4 全层统一切换至 FlashAttention-4，并新增 `mm_prefix` 多模态前缀 attention 的 FA4 支持。合并时间 2026-06-10 00:45 UTC。[链接](https://github.com/vllm-project/vllm/pull/42175)
- **#44393** [Attention][CPU] 统一 CPU attention 的 KV layout 为 blocks-first 格式，规范化 CPU attention 后端数据排布。[链接](https://github.com/vllm-project/vllm/pull/44393)

### Open PRs / Issues 值得关注

- **#45074** [Perf][Attention] Pin MLA chunked-context 元数据张量，使 H2D 拷贝完全异步——针对 MLA prefill 的低开销 pipeline 优化。[链接](https://github.com/vllm-project/vllm/pull/45074)
- **#44932** FP8 KV Cache + FP8 Prefill 支持（FlashInfer 后端 + DCP）——将 FP8 量化推进到 KV cache 存储和 prefill kernel，通过 FlashInfer 后端落地。[链接](https://github.com/vllm-project/vllm/pull/44932)
- **#44544** [ROCm][MLA] 用 AITER FP8 ASM kernel 加速 MLA prefill（AMD GPU）——AMD 专属 MLA FP8 汇编 prefill 后端。[链接](https://github.com/vllm-project/vllm/pull/44544)
- **#44899** [ROCm][DeepSeek V4] Flash-decode split-K decode attention kernel——针对 AMD 上 DeepSeek V4 的 split-K 解码 attention kernel，加速 decode 阶段。[链接](https://github.com/vllm-project/vllm/pull/44899)
- **#44774** [KV Connector] Mooncake store 为 sparse attention 配置 prefix-cache 保留间隔——KV offloading 与稀疏 attention 的联动保留策略。[链接](https://github.com/vllm-project/vllm/pull/44774)
- **#40835** Triton INT4 per-token-head KV cache 量化（Prefill + Decode kernel）——Triton 实现的 INT4 per-head KV 量化，覆盖 prefill 和 decode 两个阶段，仍在 review 中。[链接](https://github.com/vllm-project/vllm/pull/40835)
- **#42406** [Model Runner V2] Mamba hybrid 模型 align prefix cache——为混合 Mamba-attention 架构对齐 prefix cache 行为。[链接](https://github.com/vllm-project/vllm/pull/42406)

### Commits 直推 main

- `766ce2b` Fix MiDashengLM TP>1 时音频编码器 attention 崩溃（#44408）。[链接](https://github.com/vllm-project/vllm/commit/766ce2bb6bb614075fa7b0998c06d257f9c49f22)

---

## SGLang

### Merged PRs

- **#25794** 修复 Gemma3 ModelOpt FP8/NVFP4 checkpoint 中 `kv_scale` 加载 KeyError——今日凌晨合并，解决了 SGLang 加载 ModelOpt 量化 Gemma3 时的 KV scale 缺失问题。[链接](https://github.com/sgl-project/sglang/pull/25794)
- **#27453** 移除 FlashInfer GB（GigaByte）transport workaround——此前的临时绕过方案已不再必要，清理后 FlashInfer 传输路径更干净。[链接](https://github.com/sgl-project/sglang/pull/27453)

### Open PRs / Issues 值得关注

- **#27737** flashinfer SWA KV pool 修复（Gemma4 DFlash 后端）——Gemma4 使用 sliding window attention 时 FlashInfer KV pool 分配错误，正在修复。[链接](https://github.com/sgl-project/sglang/pull/27737)
- **#26218** decode-radix-cache：为 SWA（sliding window attention）支持 decode 侧 RadixAttention——在解码阶段也能复用 RadixAttention 的 prefix sharing，适配滑动窗口模型。[链接](https://github.com/sgl-project/sglang/pull/26218)
- **#27380** [AMD] DeepSeek V4 unified KV attention 支持——在 AMD GPU 上为 DeepSeek V4 增加统一 KV attention 路径。[链接](https://github.com/sgl-project/sglang/pull/27380)
- **#27641** [Bug] chunked prefill 遇到 EVSEmbeddingResult 时 AttributeError——chunked prefill 与嵌入结果混合处理时的兼容性 bug。[链接](https://github.com/sgl-project/sglang/pull/27641)
- **#27633** 修复 Mistral 模型的 FA3 默认 attention 后端选择错误。[链接](https://github.com/sgl-project/sglang/pull/27633)
- **#27695** 将 `set_kv_buffer` 写目标打包进 `KVWriteLoc`（含 `loc + swa_loc`）——内部 KV 写入接口重构，同时支持 SWA 的双 location 写入。[链接](https://github.com/sgl-project/sglang/pull/27695)
- **Issue #22452** Sparse Attention for non-DSA models 关闭——此 Feature Request 已关闭，具体原因待确认。[链接](https://github.com/sgl-project/sglang/issues/22452)

### Commits 直推 main

- `a287ab8` Fix Gemma4 NVFP4 MoE 默认 attention 后端选择错误（#26791）。[链接](https://github.com/sgl-project/sglang/commit/a287ab83c0cde1bbeb3440c8037ad19387af0e26)
- `db143e5` [Intel GPU][Encoder] 为 encoder vision attention 添加 `xpu_attn` 后端（#26460）。[链接](https://github.com/sgl-project/sglang/commit/db143e5212f0b5d166b8b1625d3cc98f6ee06f52)

---

## TensorRT-LLM

### Merged PRs

- **#15110** [Hopper][XQA] 支持 Laguna kernel 的 partial RoPE fusion——将 RoPE 运算融合进 XQA attention kernel，减少 Hopper 上的额外 kernel 启动开销。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15110)
- **#14806** 将 KV cache 的 stored block-hash chain 暴露给 KV cache connector——外部 connector 可访问 block 级哈希链，便于跨实例 prefix 复用。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14806)
- **#13864** EPD（Expert Parallelism Disaggregation）改进——disaggregated prefill 相关性能提升，今日合并。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/13864)
- **#15133** 减少 disaggregated generation 中 rank-0 的 GIL 争用——PD 分离架构下 Python GIL 阻塞优化，提升 prefill worker 并发性。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15133)
- **#14202** AutoDeploy 优化 gpt-oss-120B 性能。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14202)

### Open PRs / Issues 值得关注

- **#15163** skip-softmax on SM120（Blackwell）：TMA-load + sync-MMA warp-specialized context attention kernel——将 Skip Softmax 稀疏 attention 扩展到 SM120 架构，采用 warp-specialized 设计。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15163)
- **#14687** Refactor Skip Softmax Attention Interface——Skip Softmax attention 接口重构，为更广泛的硬件支持做准备。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14687)
- **#13904** 为 MLA chunked-prefill SM dispatch 添加回归测试覆盖——补充 MLA + chunked prefill 路径的 SM 调度回归用例。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/13904)
- **#14891** [DSA] DSL atom-split：防止 MTP draft 越界——Dynamic Sparse Attention 的稳定性修复。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14891)
- **#12490** KV cache manager v1 使用 fabric memory 支持 MNNVL（Multi-Node NVLink）传输——跨节点 KV cache 传输的底层内存支持。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/12490)
- **#15162 (Issue)** Feature Request：MLA 的带宽最优张量并行分片（latent-cache 分片到 TP rank）——社区提出优化 MLA 在 TP 场景下的 KV cache 分片策略，减少 all-gather 带宽需求。[链接](https://github.com/NVIDIA/TensorRT-LLM/issues/15162)
- **#15178 (Issue)** Bug：Hybrid Mamba KV-cache 估算在 unified memory 场景下将 max_tokens 夹紧至 0。[链接](https://github.com/NVIDIA/TensorRT-LLM/issues/15178)

---

## Blogs & 长文

- **"Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT-LLM"**（NVIDIA Developer Blog，2026-03）——介绍 Skip Softmax 稀疏 attention 算法，集成进 FlashAttention kernel，通过跳过低权重 attention block 实现最高 1.4× 加速，无需重训练。[链接](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)
- **"vLLM Triton Attention Backend Deep Dive"**（vLLM Blog，2026-03）——深入解析 vLLM 全 Triton 实现的 attention 后端，可在 NVIDIA/AMD/Intel GPU 通用运行，作为 FlashAttention 不可用时的回退。[链接](https://blog.vllm.ai/2026/03/04/vllm-triton-backend-deep-dive.html)

> 今日未发现三家团队在 24 小时内发布的新 Blog 文章。

---

## 横向观察

**三框架同向：PD 分离 + KV cache 跨实例共享持续推进**。TensorRT-LLM 今日合并多个 EPD/disagg 改进 PR，并暴露 KV block-hash chain 接口；vLLM 的 MLA 异步元数据 PR 和 Mooncake KV Connector 也围绕 prefill-decode 分离展开；SGLang 持续清理 FlashInfer transport 层。三家都在为规模化 PD 分离部署打磨底层 attention 和 KV 传输路径，方向高度一致。

**MLA 多架构扩展**：vLLM（#45074 异步优化、#44544 ROCm FP8 MLA prefill）、TensorRT-LLM（#13904 MLA chunked-prefill 测试、#15162 MLA TP 分片 feature request）同日出现多个 MLA 相关动态，说明 MLA 已从"支持"阶段进入"性能调优"阶段，且 AMD/多架构适配是共同焦点。
