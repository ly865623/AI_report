# Attention Daily — 2026-05-30

> 时间窗口：2026-05-29T01:09Z — 2026-05-30T01:09Z（UTC）
> 覆盖：vllm-project/vllm · sgl-project/sglang · NVIDIA/TensorRT-LLM

---

## TL;DR

- **vLLM** 合并了 MLA + linear attention 数据损坏修复（[#43961](https://github.com/vllm-project/vllm/commit/d2889722ff3a28ab7a49acd1b5926fcff9adf029)），影响所有混合使用 MLA 与线性注意力变体的模型。
- **SGLang** 同日落地两项核心重构：统一所有注意力后端的 CUDA-graph capture/replay（[#26665](https://github.com/sgl-project/sglang/pull/26665)），以及 FlashInfer MergeState 超 CUDA 线程限制时自动回退 Triton（[#23993](https://github.com/sgl-project/sglang/pull/23993)）。
- **TensorRT-LLM** 合并 NVFP4 KV cache 量化支持（[#12544](https://github.com/NVIDIA/TensorRT-LLM/pull/12544)）并消除 FlashInfer `attention plan()` 之后的不必要 sync（[#14634](https://github.com/NVIDIA/TensorRT-LLM/commit/208ed9b5df69142e8a347189c74760097d6d5285)）。
- **vLLM 大 PR 在途**：手写 Triton kernel 替代 torch.compile 完成 MLA+量化融合（[#43772](https://github.com/vllm-project/vllm/pull/43772)）；Gemma 4 所有层默认启用 FlashAttention 4（[#42175](https://github.com/vllm-project/vllm/pull/42175)）。
- **跨框架共振**：三家今日均有 DeepSeek MLA 相关改动；SM120 Blackwell GPU 上的 MLA prefill 路由问题在 vLLM（[#32732](https://github.com/vllm-project/vllm/issues/32732)）和 SGLang（[#24633](https://github.com/sgl-project/sglang/issues/24633)）同日出现。

---

## vLLM

### Merged（直推 main 的 commits）

- **#43961** [Bugfix] Corrupted MLA + linear attention — 修复 MLA 与 linear attention 组合时 KV 数据损坏，影响混合注意力架构模型（如部分 Qwen/Kimi 变体）[[commit]](https://github.com/vllm-project/vllm/commit/d2889722ff3a28ab7a49acd1b5926fcff9adf029)
- **#43945** [ROCm] Fix AITER unified attention for encoder-decoder cross-attention — 修复 ROCm AITER 后端在 encoder-decoder 跨注意力下的 CI 问题 [[commit]](https://github.com/vllm-project/vllm/commit/ff990d0d322b0685a2e526168a99e980ef4eb856)
- **#43898** [ROCm][DSv4] Remove device pipeline stall in sparse attention — 消除 ROCm DeepSeek-V4 稀疏注意力路径中的设备 pipeline 停顿，提升 decode 吞吐 [[commit]](https://github.com/vllm-project/vllm/commit/ab7521d77cf29ccaa6116e644ef0f4c6ff2a9abb)
- **#43717** [9/n] Migrate attention and cache kernels to torch stable ABI — attention 与 cache kernel 系列迁移至 torch stable ABI 第 9 步（工程基础设施） [[commit]](https://github.com/vllm-project/vllm/commit/22a58640b4563f5945aa2052e9e61d425351588d)
- **#43565** [XPU] Support MTP of GDN attention — Intel XPU 平台支持 GDN 混合架构（Qwen3.5/3.6 GDN）多 token 预测路径中的注意力计算 [[commit]](https://github.com/vllm-project/vllm/commit/e8b51999731eab80d88a13da01f08f27400746af)

### Open PRs 值得关注

- **#43772** MLA + 量化融合手写 Triton kernel — 将 MLA 注意力与量化融合从 torch.compile 迁移到手工 Triton kernel，目标是大幅削减编译开销 [[PR]](https://github.com/vllm-project/vllm/pull/43772)
- **#42175** Gemma 4 全层统一 FA4 + mm_prefix 支持 — 在 Hopper/Blackwell 上将 FlashAttention-4 设为 Gemma 4 所有层的默认后端，同时支持多模态双向前缀注意力 [[PR]](https://github.com/vllm-project/vllm/pull/42175)
- **#43917** PCP for MLA（Q-shard + full KV）— 为 MLA 模型添加 Prefill Context Parallel 支持，采用 Q 分片 + 全 KV 的分区策略 [[PR]](https://github.com/vllm-project/vllm/pull/43917)
- **#42637** TurboQuant Gemma 4 混合精度 KV 量化 — 为 Gemma 4 混合 SWA+全注意力层添加 TurboQuant 混合精度 KV 量化支持 [[PR]](https://github.com/vllm-project/vllm/pull/42637)
- **#40676** `is_pinned` 块保留混合 SWA+全注意力的 prefix cache — 引入 pinned 块机制，防止 prefix cache 条目在 SWA block eviction 中被错误淘汰 [[PR]](https://github.com/vllm-project/vllm/pull/40676)
- **#43669** [Bugfix] FlashInfer nvfp4 KV cache 在不支持架构上快速失败 — 启动时检测 trtllm-gen FP4 FMHA kernel 是否可用，不可用则直接报错而非运行时崩溃 [[PR]](https://github.com/vllm-project/vllm/pull/43669)

### Issues 值得关注

- **#32732** v0.14.0 回归：NVFP4 DeepSeek-R1 在 Blackwell SM120（RTX Pro 6000）上找不到有效注意力后端，推理完全阻塞 [[issue]](https://github.com/vllm-project/vllm/issues/32732)
- **#42426** FA4 + MLA 在 B200 上 KV 长度 ≥ 8192 时产生 NaN，Kimi-K2.6 受影响，与 FlashAttention-4 + MLA 交互有关 [[issue]](https://github.com/vllm-project/vllm/issues/42426)

---

## SGLang

### Merged

- **#23993** FlashInfer MergeState 超 CUDA 线程限制时回退 Triton — DP attention 多头场景下 FlashInfer 触发 CUDA 线程数上限，落地回退至 Triton merge_state 防止非法内存访问 [[commit]](https://github.com/sgl-project/sglang/commit/a5e6a8887a94a87e80792effac97040ba8b83803)
- **#26665** 统一注意力后端的 CUDA-graph capture/replay 逻辑（reland）— 重构 FlashInfer、Triton、TRTLLM 等所有后端的 CUDA-graph 流程，消除后端间行为差异 [[commit]](https://github.com/sgl-project/sglang/commit/ff8ed7a302d7a3b0a0588a51db9af61c4e82ed84)
- **#25463** [ROCm] 消除 MXFP4 MLA 注意力中的冗余 contiguous copy — ROCm 路径 MLA decode 的性能优化，减少不必要的内存复制 [[commit]](https://github.com/sgl-project/sglang/commit/9062f583db1a2792f87fcaef0173c1d6f3320517)

### Open PRs 值得关注

- **#26735** init_forward_metadata 重构：3 方法 ABC 接口 + side-channel 移除 — #26665 的后续，统一注意力后端初始化合约，移除隐式 side-channel 状态 [[PR]](https://github.com/sgl-project/sglang/pull/26735)
- **#24955 / #26733** Nemotron-H DP attention 支持 — 为 Mamba2+全注意力+MoE 混合架构启用 data-parallel attention，BS=1 吞吐 105 → 127.67 TPS [[PR]](https://github.com/sgl-project/sglang/pull/24955)
- **#26133** DeepSeek-V2 MLA padded batch 正确性修复 — 修复 padded forward batch 中 MLA prefill 路径的三处 bug [[PR]](https://github.com/sgl-project/sglang/pull/26133)
- **#26753** ngram 投机解码 accept 后 seq_lens_sum 未同步 — 导致 FlashInfer KV index buffer 分配不足，触发 CUDA 非法内存访问 [[PR]](https://github.com/sgl-project/sglang/pull/26753)

### Issues 值得关注

- **#26745** VLM warmup 写入 NaN KV 污染 prefix cache — 未加载视觉编码器时 warmup 将 NaN 写入 KV pool，被 RadixAttention 缓存后静默传播到所有后续命中该 prefix 的请求 [[issue]](https://github.com/sgl-project/sglang/issues/26745)
- **#24633** SM120 RTX PRO 6000 MLA prefill 路由到不支持的 FlashInfer TllmGenFmhaRunner — 需要 Blackwell 工作站 GPU 的后端选择 guard 或 fallback [[issue]](https://github.com/sgl-project/sglang/issues/24633)

---

## TensorRT-LLM

### Merged

- **#12544** trtllm-gen 注意力路径启用 NVFP4 KV cache 量化 — 为 trtllm-gen FMHA kernel 添加 FP4 KV cache 支持，进一步降低 KV 显存占用 [[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/12544)
- **#13719** 修复 SWA window 未传递至 V2 path FMHA kernel — external 滑窗大小在 V2 KV cache 路径下未正确传递给 FMHA kernel，导致注意力计算错误 [[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/13719)
- **#14481** attention DP 模式下按 max_num_tokens 限制 per-rank 活跃请求数 — 修复 attention data-parallel 模式下资源超分配问题 [[commit]](https://github.com/NVIDIA/TensorRT-LLM/commit/29971b4c1dec40c31594768e497bbf34a89f3066)
- **#14634** 移除 FlashInfer `attention plan()` 后的不必要 sync — 延迟消减优化，去掉 plan 执行后无谓的 CUDA stream 同步 [[commit]](https://github.com/NVIDIA/TensorRT-LLM/commit/208ed9b5df69142e8a347189c74760097d6d5285)
- **#14569** 注意力 API 重构：展平 sequence kwargs + rope_* 统一命名 — 将 `rotary_embedding_*` 系列参数统一重命名为 `rope_*`，接口整洁化 [[commit]](https://github.com/NVIDIA/TensorRT-LLM/commit/0a192053d9377944605f6464ffffbcd33c0ca4c4)

### Open PRs 值得关注

- **#14751** DeepSeek-V4 模型支持 — 含 MLA 注意力和 KV cache 适配 [[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/14751)
- **#14049** MLA cache reuse fallback metadata 同步修复 [[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/14049)
- **#14578** KVCacheManagerV2 接入 PyExecutor rebalance hook — 为 single-GPU 聚合模式的 prefix cache 调度优化奠基 [[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/14578)
- **#14373** 修复 KV cache host memory 分片预算逻辑 — draft/target 模型应按比例分割 host 显存，当前存在 off-by-one 类型 bug [[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/14373)

---

## Blogs & 长文

今日未检索到三家团队在过去 24 小时内发布的新技术博客或长文。近期相关背景阅读：
- [Beyond Porting: How vLLM Orchestrates High-Performance Inference on AMD ROCm](https://blog.vllm.ai/2026/02/27/rocm-attention-backend.html)（2026-02，ROCm 注意力后端架构综述）
- [SGLang HiCache: Fast Hierarchical KV Caching](https://www.lmsys.org/blog/2025-09-10-sglang-hicache/)（2025-09，HiRadixTree 分层 KV 缓存设计）

---

## 横向观察

**SM120 Blackwell MLA 路由问题集中爆发**：vLLM（#32732）和 SGLang（#24633）今日同时出现 Blackwell 消费级 / 工作站 GPU（SM120，RTX Pro 6000 / RTX 5090）上 MLA prefill 路由到不支持 backend 的问题。根因相同：FlashInfer / trtllm-gen 的 FP4 FMHA kernel 尚不覆盖 SM12.x 架构，但后端选择逻辑未添加有效 guard，导致运行时崩溃而非优雅降级。预计两框架短期内都将补充架构检测逻辑。

**三框架同日推进 NVFP4 KV cache**：TRT-LLM 合并 trtllm-gen NVFP4 KV cache（#12544），vLLM 有两个相关 PR 在途（#41684 混合精度、#43669 快速失败防护），SGLang ROCm 侧已有 MXFP4 MLA 优化落地（#25463）。NVFP4/FP4 精度 KV cache 正成为三框架共同推进的新量化基线。
