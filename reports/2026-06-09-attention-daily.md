# Attention Daily — 2026-06-09

## TL;DR

- **SGLang #27585** Suffix Decoding V2 正式提 PR：overlap scheduling + CUDA graph 全命中，实测端到端吞吐提升 **1.5x–1.83x**。([链接](https://github.com/sgl-project/sglang/pull/27585))
- **vLLM #42175** Gemma4 切换 FlashAttention-4 为默认 attention backend，覆盖 Hopper/Blackwell，并新增多模态 `mm_prefix` FlashAttention 支持。([链接](https://github.com/vllm-project/vllm/pull/42175))
- **vLLM #44932** 新增 FP8 KV Cache + FP8 Prefill 完整链路，基于 FlashInfer backend 并覆盖 chunked-prefill 路径下的 MLA attention。([链接](https://github.com/vllm-project/vllm/pull/44932))
- **TRT-LLM #14961 / #15110** 同日提交 attn2d 的 GQA + cross-attention 支持，以及 XQA Hopper kernel 融合 partial RoPE——两项 kernel 级优化同步推进。([#14961](https://github.com/NVIDIA/TensorRT-LLM/pull/14961), [#15110](https://github.com/NVIDIA/TensorRT-LLM/pull/15110))
- **vLLM #44294** 暴露严重性能回归：OffloadingConnector 在 prefix caching 并发场景下将请求强制序列化，导致 TTFT 膨胀 **12×**，吞吐下降 40%。([链接](https://github.com/vllm-project/vllm/issues/44294))

---

## vLLM

### Merged PRs

- **#40470** 将 CPU attention backend 中的 KV-cache 更新逻辑抽取为独立模块，解耦 attention 计算与缓存写回，有助于后续 backend 扩展。([链接](https://github.com/vllm-project/vllm/commit/ba94a3b9989666f950e1f784d18f2033c63c6cad))
- **#42953** [XPU] 为 DeepSeek-V4 新增 Intel XPU attention decode 路径，补齐该平台的 MLA attention 支持。([链接](https://github.com/vllm-project/vllm/commit/eebce65756f0beb08547439728da98b5e1a7119c))

### Open PRs 值得关注

- **#42175** Gemma4 统一启用 FlashAttention-4（FA4）作为所有 layer 的默认后端，同时新增 `mm_prefix` FlashAttention 支持以处理多模态前缀 attention。([链接](https://github.com/vllm-project/vllm/pull/42175))
- **#44932** 端到端 FP8 量化链路：FP8 KV Cache + FP8 Prefill 同时开启，基于 FlashInfer backend，并支持 DCP chunked-prefill 模式下的 MLA attention，是近期量化工作的标志性 PR。([链接](https://github.com/vllm-project/vllm/pull/44932))
- **#44594** 引入 KV cache watermark 机制：为 KV cache 设置低水位阈值，触发前提前驱逐低优先级请求，减少高并发场景下的强制 preemption。([链接](https://github.com/vllm-project/vllm/pull/44594))
- **#43366** [NIXL] 为 PD-disaggregated serving 的 NIXL connector 新增 pipeline-parallel 支持，允许多个 prefill worker 并行写入 KV cache。([链接](https://github.com/vllm-project/vllm/pull/43366))
- **#42890** 修复 NVFP4 量化 KV cache 与 `sliding_window` 模式的兼容性问题，补全 padding/scaling 逻辑。([链接](https://github.com/vllm-project/vllm/pull/42890))
- **#44492** 修复在 MLA attention backend 上进行 speculative decoding 时 CUDA graph capture 失败的问题。([链接](https://github.com/vllm-project/vllm/pull/44492))

### Open Issues 值得关注

- **#44294** [性能回归] OffloadingConnector 的 `_blocks_being_loaded` 锁将共享 prefix block 的并发请求串行化，在 0.17.1→0.19.1 升级后 TTFT 膨胀 12×、吞吐下降 40%，已有多用户复现。([链接](https://github.com/vllm-project/vllm/issues/44294))
- **#44939** [Bug] 同名 LoRA adapter 重新加载时，multimodal encoder prefix cache 未失效，导致视觉 embedding 复用旧 adapter 的缓存结果，影响多模态 prefix caching 正确性。([链接](https://github.com/vllm-project/vllm/issues/44939))

---

## SGLang

### Merged PRs

- **#25195** [BCG] 为 DeepSeek V4 的 DP attention 路径支持可中断 CUDA graph（Breakable CUDA Graph），避免长 graph 阻塞调度。([链接](https://github.com/sgl-project/sglang/commit/ca66e6fb5e5dbe5d15bd26d6fe6e7674feb4c8f1))
- **#21131** 修复 FA3 backend 在 Piecewise CUDA Graph warmup 阶段 KV cache 索引未初始化导致的非法内存访问。([链接](https://github.com/sgl-project/sglang/pull/21131))
- **#25077** 修复 FA3 backend 在 top-k > 1 且 page_size > 1 时 speculative decoding 的 crash 问题。([链接](https://github.com/sgl-project/sglang/pull/25077))

### Open PRs 值得关注

- **#27585** Suffix Decoding V2：重写 overlap scheduling，decode CUDA graph 命中率达 100%，实测总 token 吞吐比 V1 提升 1.5x–1.83x，是近期 speculative decoding 最具代表性的性能突破。([链接](https://github.com/sgl-project/sglang/pull/27585))
- **#27617** [SWA] 在所有 attention backend（FlashAttention、Triton、FlashInfer、trtllm-gen、aiter）中缓存每次 forward 的 full→SWA `out_cache_loc` 索引，消除 SWA 每层重复 GPU gather 开销。([链接](https://github.com/sgl-project/sglang/pull/27617))
- **#27506** 为 chunked-prefill 新增大规模测试套件（89 个脚本化测试类 + 11 个 e2e 文件），覆盖 KV canary fixture 和 per-step 引擎状态断言。([链接](https://github.com/sgl-project/sglang/pull/27506))
- **#25094** [AMD] 在单节点 AMD GPU 上通过 XGMI 直连实现 prefill/decode disaggregation，无需 RDMA 硬件即可完成 GPU-to-GPU KV cache 传输。([链接](https://github.com/sgl-project/sglang/pull/25094))

### Open Issues 值得关注

- **#27574** [RFC] 面向 agentic workload 的可编程 KV cache 提案，探讨在 agent 多轮推理场景下复用和操控 prefix cache 的接口设计。([链接](https://github.com/sgl-project/sglang/issues/27574))
- **#27497** DeepSeek-V4-Pro 多节点服务时 MoE kernel 触发错误，涉及 MLA + chunked prefill 路径，多节点场景下的稳定性问题。([链接](https://github.com/sgl-project/sglang/issues/27497))

---

## TensorRT-LLM

### Open PRs 值得关注

- **#14961** 为 attn2d 启用 GQA（Grouped-Query Attention）与 cross-attention 支持，扩展 2D attention 格式的适用模型范围。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14961))
- **#15110** 在 Hopper XQA kernel 中融合 partial RoPE，减少 attention 前置计算的 kernel launch 开销。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15110))
- **#14200** 为 Eagle3 speculative decoding 启用 sliding window attention 支持，扩大 Eagle3 适配的模型范围。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14200))
- **#12636** 为 prompt cache 命中率、speculative decoding 接受率等指标新增 Prometheus 监控接口，提升生产可观测性。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/12636))
- **#14970** 新增 PyTorch `reset_prefix_cache` API 及对应 HTTP endpoint，方便 benchmark 时精确控制 prefix cache 状态。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14970))
- **#14876** 在 disaggregated serving 路径下支持 beam search，通过更新 KV 传输元数据协调多 beam 的 cache 管理。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14876))
- **#12958** 为 Blackwell（SM100f）新增 custom mask FMHA kernel 支持，解锁灵活 mask pattern 在新硬件上的高效执行。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/12958))

### Open Issues 值得关注

- **#15022** [Bug] EAGLE-3 + guided decoding（xgrammar）组合使用时，当 draft length schedule 降至 0，CUDA graph capture 阶段触发 bitmask batch size 不匹配崩溃。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/15022))

---

## Blogs & 长文

- **Run High-Performance LLM Inference Kernels from NVIDIA Using FlashInfer**（NVIDIA 开发者博客，2025-06）— NVIDIA 将 TensorRT-LLM 内部高性能 attention kernel 以 FlashInfer 形式开放，可直接集成到 vLLM、SGLang 等框架，重点覆盖 MLA、GQA、FP8 KV 等场景。([链接](https://developer.nvidia.com/blog/run-high-performance-llm-inference-kernels-from-nvidia-using-flashinfer/))
- **How to Reduce KV Cache Bottlenecks with NVIDIA Dynamo**（NVIDIA 开发者博客，2025-10）— 介绍 Dynamo KV Cache Manager 如何跨节点调度 KV cache，支持 TensorRT-LLM、vLLM、SGLang 多后端，SGLang 支持尚在推进中。([链接](https://developer.nvidia.com/blog/how-to-reduce-kv-cache-bottlenecks-with-nvidia-dynamo/))

---

## 横向观察

今日三家框架在 **speculative decoding × attention** 交叉点上同步发力：vLLM 修复 MLA backend 的 CUDA graph capture（#44492），SGLang 推出 Suffix Decoding V2 实现大幅吞吐提升（#27585），TRT-LLM 为 Eagle3 启用 sliding window attention（#14200）。方向高度一致，说明 speculative decoding 在长上下文、稀疏 attention 模型（DeepSeek 系列）上的落地已是三家当前共同优先级。此外，disaggregated prefill 的 KV cache 传输层（vLLM NIXL pipeline parallel、SGLang AMD XGMI、TRT-LLM 基础 disagg）也在同一天密集更新，PD 分离架构正进入多后端并行冲刺阶段。
