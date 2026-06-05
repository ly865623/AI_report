# Attention Daily — 2026-06-05

## TL;DR

- **SGLang 今日合并 3 个 attention PR**：FlashInfer MLA 初始化崩溃修复（[#27316](https://github.com/sgl-project/sglang/pull/27316)）、attention backend 初始化重构（[#27193](https://github.com/sgl-project/sglang/pull/27193)）、Eagle v2 draft TRT-LLM MHA CUDA graph 支持（[#25002](https://github.com/sgl-project/sglang/pull/25002)）
- **vLLM KV-cache 布局标准化进行中**：RFC [#42082](https://github.com/vllm-project/vllm/issues/42082) 的第 2、3 子 PR（[#44455](https://github.com/vllm-project/vllm/pull/44455)、[#44456](https://github.com/vllm-project/vllm/pull/44456)）已开放，推动跨所有 backend 统一 K/V 张量布局
- **vLLM 新增 NVFP4 KV cache 量化**（[#44389](https://github.com/vllm-project/vllm/pull/44389)）：Triton 实现 E2M1 + E4M3 block scale 的软件 FP4 KV cache，Qwen3 显存可提升约 3×
- **TensorRT-LLM 将 FlashInferTrtllmGenAttention 设为 Blackwell+ 默认 decode backend**（[#14618](https://github.com/NVIDIA/TensorRT-LLM/pull/14618)）
- **MLA 支持成三框架共同焦点**：vLLM #44583（混合 MLA/GQA 的 NIXL KV 传输）、vLLM #44544（ROCm FP8 MLA prefill）、SGLang #27316（FlashInfer MLA chunked prefill 修复）均在同步推进

---

## vLLM

### Merged PRs
（今日无已合并的 attention 相关 PR）

### Open PRs 值得关注

- **[#44389](https://github.com/vllm-project/vllm/pull/44389) [KVCache] Add Triton software NVFP4 KV cache support** — 通过 Triton kernel 实现 NVFP4（E2M1 数据 + E4M3 block scale）KV cache dtype，无需硬件 FP4 指令，Qwen3 系列约 3× KV 容量提升

- **[#44584](https://github.com/vllm-project/vllm/pull/44584) [Kernel][Perf] Triton unified attention: window-align KV-tile iteration** — 优化 Triton unified attention 的 sliding-window/chunked KV-tile 循环边界，消除每个 Q-block 一次多余的 KV load + MMA + softmax merge，对应 issue [#44575](https://github.com/vllm-project/vllm/issues/44575)

- **[#44583](https://github.com/vllm-project/vllm/pull/44583) [NIXL] Per-region KV transfer for mixed GQA + MLA groups** — 为 NIXL connector 引入 per-region KV 传输类，在 tp_ratio != 1 时正确处理同一 KV group 内的混合 GQA（SPLIT）和 MLA（REPLICATE）层

- **[#44573](https://github.com/vllm-project/vllm/pull/44573) Add DeepSeek-V4 DCP decode support** — 为 DeepSeek-V4 Flash 添加 Decode Context Parallel（DCP）支持，含 DCP-aware FlashMLA decode merge、压缩 KV cache 写入和稀疏 decode KV/index 映射

- **[#44544](https://github.com/vllm-project/vllm/pull/44544) [ROCm][MLA] AITER FP8 ASM prefill backend** — 为 ROCm gfx950（MI350）新增 AITER ASM kernel 作为 FP8 MLA prefill backend，补全现有 decode 路径

- **[#44455](https://github.com/vllm-project/vllm/pull/44455) / [#44456](https://github.com/vllm-project/vllm/pull/44456) [KV-Cache Layout Refactor] 2/N & 3/N** — KV-cache 标准化 RFC（[#42082](https://github.com/vllm-project/vllm/issues/42082)）推进中：第 2 PR 统一所有 attention backend 的 K/V content 维度打包方式，第 3 PR 标准化 Mamba cache 并移除 get_transfer_cache_regions 抽象

- **[#44560](https://github.com/vllm-project/vllm/pull/44560) [BugFix] Resolve multiple async KV load deadlock** — 修复 KV connector 异步 KV 加载路径在多并发请求时的死锁问题

- **[#44592](https://github.com/vllm-project/vllm/pull/44592) [Bugfix] OffloadingConnector: respect skip_reading_prefix_cache** — 修复 CPU offloading connector 忽略 `skip_reading_prefix_cache` 标志的 bug，对 prompt_logprobs 请求影响明显

### Open Issues 值得关注

- **[#44578](https://github.com/vllm-project/vllm/issues/44578) [RFC] KVarN: 4-bit K + 2-bit V KV cache 量化** — 提议引入 KVarN（arXiv:2606.03458）量化方案（Hadamard 旋转 + Sinkhorn 方差归一化 + 非对称 RTN），目标 3–5× KV 容量、约 1.3× 吞吐，以 block_size=128 为粒度

- **[#42948](https://github.com/vllm-project/vllm/issues/42948) DeepSeek-V4-Flash prefix cache 0% hit** — 5 组 hybrid KV coordinator 中，共享的 chat-template 首 block hash 在物理 block 重分配时被销毁，导致复用率持续为 0%

- **[#42082](https://github.com/vllm-project/vllm/issues/42082) [RFC] KV-cache 标准化布局** — 提议统一逻辑 KV-cache shape \[layer\_slots, blocks, heads, states, content\]，支持 GQA/MLA/Mamba2 的不同 stride 顺序，多个子 PR 正在推进

---

## SGLang

### Merged PRs

- **[#27316](https://github.com/sgl-project/sglang/pull/27316) fix(attn): delegate init_mha_chunk_metadata in HybridLinearAttnBackend**（merged 2026-06-05 00:44）— 修复混合线性 attention + MLA 模型（如 Ring-2.5、Kimi-Linear）在 FlashInfer MLA backend 下 chunked prefill 时崩溃的问题，通过委托给内层 MHA backend 完成初始化

- **[#27193](https://github.com/sgl-project/sglang/pull/27193) Replace skip_attn_backend_init with batch-carried attention plan marker**（merged 2026-06-05 00:13）— 重构 attention backend 初始化机制，用 batch 级 attention plan marker 替换穿透 6 层调用栈的布尔标志，新增基于 staleness 的 re-planning 机制

- **[#25002](https://github.com/sgl-project/sglang/pull/25002) [spec_v2] Enable trtllm_mha draft-extend CUDA graph with v2 semantics**（merged 2026-06-05 00:50）— 将 TRT-LLM MHA attention backend 纳入 Eagle v2 draft-extend CUDA graph 白名单，解锁图重放加速

### Open PRs 值得关注

- **[#27175](https://github.com/sgl-project/sglang/pull/27175) Fix Gemma4 unified attention backend default** — 修复 Gemma4 在 SM10x GPU 上误选缺少 FlashInfer trtllm-gen kernel 的 trtllm\_mha backend，改为 Triton 路径

- **[#26976](https://github.com/sgl-project/sglang/pull/26976) [Observability] Per-tier prefix cache hit breakdown** — 在 prefill 日志中按 device/host/storage 三层拆解 HiCache prefix cache 命中 token 数，提升可观测性

- **[#23000](https://github.com/sgl-project/sglang/pull/23000) [Feature] Spec V2 DFlash Support** — 为 speculative decoding v2 添加 DFlash（分布式 FlashAttention）支持，使用 trtllm\_mha 作为 target attention、fa4 作为 draft attention，B200 上较 V1 约提升 34% 吞吐

- **[#25195](https://github.com/sgl-project/sglang/pull/25195) [BCG] DeepSeek V4 DP attention breakable CUDA graph** — 为 DeepSeek V4 DP attention 实现可中断分段式 CUDA graph，支持 mixed/extend batch 下的图捕获与重放

- **[#21419](https://github.com/sgl-project/sglang/pull/21419) TurboQuant KV cache compression (ICLR 2026)** — 集成 Google TurboQuant 3–4 bit KV cache 压缩方案，声称约 4.92× 内存缩减、精度损失接近零

### Open Issues 值得关注

- **[#27252](https://github.com/sgl-project/sglang/issues/27252) [Roadmap] Prefill Context Parallel Refactor** — 规划 CP prefill 重构，覆盖 FlashAttention、MLA/GQA kernel 适配、ring attention 和 KV cache CP 间重分布

- **[#22607](https://github.com/sgl-project/sglang/issues/22607) [PP + HiCache] HiCache 一致性修复计划** — 针对三级 KV cache（L1 GPU → L2 CPU → L3 存储）在 disaggregated prefill + prefix reuse 场景下的一致性问题制定修复路线图

---

## TensorRT-LLM

### Merged PRs

- **[#13852](https://github.com/NVIDIA/TensorRT-LLM/pull/13852) Fix KvCacheConfig in TestQwen3VL**（merged 2026-06-04 23:04）— 为 TestQwen3VL 设置 `free_gpu_memory_fraction=0.6`，避免 48GB L40S 上 attention workspace 导致 OOM

### Open PRs 值得关注

- **[#14618](https://github.com/NVIDIA/TensorRT-LLM/pull/14618) Default on FlashInferTrtllmGenAttention** — 将 FlashInferTrtllmGenAttention 设为 Blackwell+ GPU 上的默认 decode attention backend，取代原有 TrtllmGenAttention

- **[#14706](https://github.com/NVIDIA/TensorRT-LLM/pull/14706) Fix FA4 install in devel docker** — 将 flash-attn-4（v4.0.0b11）加入开发容器构建流程，支持可选镜像配置

- **[#14979](https://github.com/NVIDIA/TensorRT-LLM/pull/14979) Fix dataTransceiver KV transfer lifetime bug** — 修复 disaggregated KV cache 传输层的 use-after-free/broken-promise 竞争条件，此前 #14768 未完全覆盖

- **[#14876](https://github.com/NVIDIA/TensorRT-LLM/pull/14876) Beam search in disaggregated serving** — 通过扩展 KV cache manager v1/v2 适配器，为 disaggregated serving 添加 beam search 支持，返回多 beam 的 block ID

- **[#13919](https://github.com/NVIDIA/TensorRT-LLM/pull/13919) T5 encoder-decoder support in PyTorch backend** — 新增 T5/BART 的 cross-attention KV cache 管理（双池：self-attn + cross-attn），支持完整 encoder-decoder 推理路径

### Open Issues 值得关注

- **[#13318](https://github.com/NVIDIA/TensorRT-LLM/issues/13318) Scheduler deadlock under KV offload + chunked prefill** — KV offload + `enable_partial_reuse=true` + chunked prefill 高 QPS 下，`_prepare_tp_inputs` 断言失败导致 event loop 死亡、服务永久 hang。修复 PR #12806 已合入 feat/bench\_y 但未推进到 main

- **[#14942](https://github.com/NVIDIA/TensorRT-LLM/issues/14942) Gemma 3/4 FlashInfer unsupported architecture on L4** — TRT-LLM 1.3.0rc17 中 Gemma4 自动选中 FlashInfer 但 SM89 不支持，Gemma3 则出现 `TrtllmAttentionMetadata.kv_layout` 属性缺失，多个架构组合失败

---

## Blogs & 长文

- **[HiSparse: Turbocharging Sparse Attention with Hierarchical Memory](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/)** — LMSYS/SGLang 团队介绍 HiSparse，结合层次化内存与稀疏 attention，256 并发下吞吐较 dense baseline 提升 3×+（2026-04-10，近 24h 无新文）

- **[Accelerating Long-Context Inference with Skip Softmax in TensorRT-LLM](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)** — NVIDIA 介绍 Skip Softmax 稀疏 attention 算法：利用 exp(small) ≈ 0 跳过微小 attention block 的计算与内存访问，Hopper/Blackwell 上 TTFT 和 TPOT 最高提升 1.4×（2026-03-16）

---

## 横向观察

**MLA 支持正在成为三框架的共同硬需求。** 今日 vLLM 新增 ROCm FP8 MLA prefill backend（#44544）、NIXL 混合 MLA/GQA KV 传输（#44583）、DeepSeek-V4 DCP FlashMLA decode（#44573）；SGLang 修复 FlashInfer MLA 的 chunked prefill 崩溃（#27316）；TensorRT-LLM 则在推进 FlashInferTrtllmGenAttention 默认化（#14618）。三家均在 Blackwell（SM120/SM100）上适配 MLA 路径，硬件迭代正在倒逼推理框架同步升级。

**KV cache 量化从 FP8 向更低 bit 演进。** vLLM 同日出现 NVFP4 KV cache（#44389）和 KVarN 4-bit K + 2-bit V RFC（#44578），SGLang 有 TurboQuant 3–4 bit PR（#21419）仍在开放，三框架都在探索 KV cache 容量墙的突破口。
