# Attention Daily — 2026-06-26

## TL;DR

- **vLLM** 过去 24 小时合并 4 个注意力相关 PR：修复 FLASHINFER_MLA_SPARSE 在 Blackwell SM120 上的 GLM-5 NVFP4 兼容性（[#46506](https://github.com/vllm-project/vllm/pull/46506)）、ROCm TRITON_MLA 上下文并行分块对齐 bug（[#46114](https://github.com/vllm-project/vllm/pull/46114)）、MiniMax-M3 稀疏注意力 ROCm 性能优化（[#46546](https://github.com/vllm-project/vllm/pull/46546)）、CPU 后端 Qwen3.5 开启 chunked prefill + prefix caching（[#46202](https://github.com/vllm-project/vllm/pull/46202)）。
- **SGLang** 合并 P/D 分离优化：在发送已缓存 prefix KV 的同时重叠执行未缓存部分的 prefill forward，降低 TTFT（[#29316](https://github.com/sgl-project/sglang/pull/29316)）。
- **TensorRT-LLM** 合并 KV 缓存压缩管理器基础框架（基于 BaseResourceManager），为后续可插拔 KV 压缩策略铺路（[#15106](https://github.com/NVIDIA/TensorRT-LLM/pull/15106)）。
- 三个框架当前均有大量 MLA / 稀疏注意力 PR 在活跃推进：vLLM 的 TRITON_MLA_SPARSE 多平台后端（[#38476](https://github.com/vllm-project/vllm/pull/38476)）、SGLang 的 NVFP4 KV 缓存 SM120 支持（[#29304](https://github.com/sgl-project/sglang/pull/29304)）、TRT-LLM 的 DSv4 稀疏 MLA 后端（[#15409](https://github.com/NVIDIA/TensorRT-LLM/pull/15409)）。
- TRT-LLM Q3 2026 路线图（[#15044](https://github.com/NVIDIA/TensorRT-LLM/issues/15044)）明确列出：默认切换到 KV Cache Manager V2、MLA / FP4 注意力新 kernel、视频稀疏注意力（VSA）kernel。

---

## vLLM

### Merged PRs

- [#46506](https://github.com/vllm-project/vllm/pull/46506) **FLASHINFER_MLA_SPARSE_SM120 与 GLM-5 NVFP4 兼容修复** — 修复 FlashInfer 稀疏 MLA 后端在 Blackwell SM120（RTX 6000 Pro 等）上跑 GLM-5 NVFP4 时的兼容性问题，于 2026-06-25T16:12 UTC+8 合并。

- [#46114](https://github.com/vllm-project/vllm/pull/46114) **[ROCm] TRITON_MLA 上下文并行分块对齐 bugfix** — 在 ROCm 上使用 `--decode-context-parallel-size>1` 且后端为 TRITON_MLA 时，分块边界未对齐导致 KV 写入错位；此 PR 修复了该对齐逻辑，于 2026-06-25T04:07 UTC 合并。

- [#46546](https://github.com/vllm-project/vllm/pull/46546) **[ROCm][Perf] MiniMax-M3 稀疏注意力 Triton kernel 优化** — 针对 MiniMax-M3 模型的 ROCm 稀疏注意力 Triton kernel 做性能改进，替代了之前已关闭的 #46035，于 2026-06-25T08:56 UTC 合并。

- [#46202](https://github.com/vllm-project/vllm/pull/46202) **[CPU] Qwen3.5 启用 chunked prefill 与 prefix caching** — CPU 推理后端现在对 Qwen3.5 家族正式开启分块预填充与前缀缓存，于 2026-06-25T03:49 UTC 合并。

### Open PRs 值得关注

- [#46728](https://github.com/vllm-project/vllm/pull/46728) **[Bugfix] 避免 MLA decode 共享内存越界（OOR）** — Triton MLA decode kernel 在大 tile 时共享内存超出 GPU 限制导致 OOM；该 PR 对 `num_stages` 做保守 fallback。

- [#44455](https://github.com/vllm-project/vllm/pull/44455) **[2/N] KV Cache 布局重构：K/V 合并到 content 维度** — 4 个 PR 系列的第 2 个，将 KV 张量在所有注意力后端统一打包到内容维度（RFC #42082），对后续 FlashAttention 内核适配影响较大。

- [#38476](https://github.com/vllm-project/vllm/pull/38476) **[Feature] TRITON_MLA_SPARSE 后端支持 SM80/SM110/SM120** — 为 SM80（A100）、SM110、SM120 不支持 FlashMLA-Sparse / FlashInfer-MLA-Sparse 的 GPU 提供基于 Triton 的稀疏 MLA 后端，适用于 GLM-5 / DeepSeek-V3.2。

- [#46514](https://github.com/vllm-project/vllm/pull/46514) **[MLA] FlashMLA sparse 在 fp8_ds_mla 混合 batch 路径上支持 DCP** — 为 FLASHMLA_SPARSE 后端的 FP8 KV 路径添加 Decode Context Parallelism，新增 `--dcp-sparse-indexer-mode {exact,union}` 参数。

- [#46695](https://github.com/vllm-project/vllm/pull/46695) **Fix FlashAttnMLA FP8 KV cache 支持** — 为 `FLASH_ATTN_MLA` 后端启用标准 fp8/fp8_e4m3 KV 缓存 dtype，同时禁用 decode 阶段 FP8 量化（FlashAttention MLA 在 decode 时不支持）。

- [#46570](https://github.com/vllm-project/vllm/pull/46570) **[Draft] MRV2 虚拟批次 PCP for MLA** — 添加 `PCPManager`，实现 MRV2 virtual-batch prefill context parallelism，将每个 InputBatch 重写为可执行虚拟行，针对 GLM 5.2 MLA 的 Prefix Cache Parallelism 优化。

### Commits 直推 main

上述 4 个 merged PR 均通过 GitHub merge-commit 直接落到 main 分支（见 Merged PRs 部分），无额外直推裸 commit。

---

## SGLang

### Merged PRs

- [#29316](https://github.com/sgl-project/sglang/pull/29316) **[PD 分离] 已缓存 prefix KV 的早发送与未缓存 prefill 计算重叠** — 在 P/D 分离场景中，对于命中 prefix cache 的 KV 块，提前发送给 decode 节点，与未命中部分的 prefill forward 并行执行，从而降低 TTFT；于 2026-06-25T20:31 UTC 合并。

### Open PRs 值得关注

- [#29297](https://github.com/sgl-project/sglang/pull/29297) **[GLM-4 MoE] 无训练稀疏注意力 decode 索引器** — 为 GLM-4 MoE 架构实现 training-free 稀疏注意力索引，整合 FlashAttention + GQA 支持。

- [#29304](https://github.com/sgl-project/sglang/pull/29304) **[Feature] NVFP4 KV cache：SM120/SM121 + Gemma-4 VO-split + prefix cache 正确性** — 为 Blackwell SM120/SM121 GPU 添加 NVFP4 KV 缓存支持，同时修复 FP4 prefix cache 正确性问题。

- [#23515](https://github.com/sgl-project/sglang/pull/23515) **[Disagg] 层流水线 KV 传输：RDMA 与 GPU 计算重叠** — P/D 分离中按 transformer 层粒度流水线传输 KV，将 RDMA 网络传输与 GPU 计算重叠，降低 prefill 端到 decode 端的 KV 传输开销。

- [#29168](https://github.com/sgl-project/sglang/pull/29168) **[AMD] 在 ROCm 上为 DeepSeek-V4 启用 unified-KV HiSparse** — 将 HiSparse 稀疏注意力的 unified KV pool 路径移植到 AMD ROCm / MI300 系列，支持 chunked prefill。

- [#29349](https://github.com/sgl-project/sglang/pull/29349) **修复 unified radix cache 中 SWA 与 Mamba 一致性 bug** — 修复滑动窗口注意力（SWA）和 Mamba 混合模型在使用 unified radix cache（prefix-cache）时的状态不一致问题。

- [#28713](https://github.com/sgl-project/sglang/pull/28713) **[MiniMax-M3 2/4] mem-cache / HiCache / sparse KV pool** — MiniMax-M3 稀疏注意力的 HiCache 层级化 KV 缓存和 sparse KV pool 支持，是 4 个 PR 系列的第 2 个。

### Commits 直推 main

- [`dbe9e3b`](https://github.com/sgl-project/sglang/commit/dbe9e3b7062df3120b3252c83fb6e3c48ac07c2c) 对应 PR #29316，同上（早发 prefix KV / 重叠 prefill 计算）。

---

## TensorRT-LLM

### Merged PRs

- [#15106](https://github.com/NVIDIA/TensorRT-LLM/pull/15106) **[feat] 基于 BaseResourceManager 的 KV 缓存压缩管理器框架** — 引入可插拔 KV 缓存压缩管理器抽象（BaseResourceManager-based），为 RocketKV 等 KV 压缩策略提供统一接入点；于 2026-06-25T02:54 UTC 合并。

### Open PRs 值得关注

- [#15409](https://github.com/NVIDIA/TensorRT-LLM/pull/15409) **[feat] DSv4 稀疏 MLA 注意力后端** — 为 DeepSeek V4 专门添加稀疏 MLA 注意力后端，是 DSv4 推理支持的核心 PR 之一。

- [#14396](https://github.com/NVIDIA/TensorRT-LLM/pull/14396) **[perf] Cascade Attention 实现：比 MMHA 快 4.6x** — 实现三阶段 cascade shared-prefix 注意力（参考 FlashInfer cascade inference），在 beam-search decode 场景下实测比 MMHA 快 4.6 倍。

- [#15519](https://github.com/NVIDIA/TensorRT-LLM/pull/15519) **[feat] Python Cache Transceiver 支持分块 KV 缓存传输** — 在 Python 侧 KV 传输收发器中加入 chunked KVCache transfer，用于 P/D 分离服务。

- [#15588](https://github.com/NVIDIA/TensorRT-LLM/pull/15588) **[fix] SWA 槽位预留避免单请求死锁** — 修复滑动窗口注意力（SWA）KV 槽位在最坏情况下未预留足够 block 导致的死锁。

- [#15633](https://github.com/NVIDIA/TensorRT-LLM/pull/15633) **[feat] DeepSeek V4 Cache Manager 更新回合并** — 将 DSv4 sparse cache manager、KVCacheManagerV2 及 disaggregated KV 传输/复用逻辑合并回主分支。

- [#15639](https://github.com/NVIDIA/TensorRT-LLM/issues/15639)（Issue）**DSv4 异步 CUDA 非法内存访问（MLA + chunked-prefill + CUDA 图）** — 高并发下 DeepSeek-V4-Flash（稀疏 MLA + MTP）在 exact-size CUDA graph 模式下出现 `CUDA_ERROR_ILLEGAL_ADDRESS`，根因是 MTP sampler / sparse-MLA / KV-v2 跨流张量生命周期竞争。

### Commits 直推 main

- [`ca81b2a`](https://github.com/NVIDIA/TensorRT-LLM/commit/ca81b2a5eaa9f199002e12c2dd2a76dcc479d8f0) 对应 PR #15106，即 KV 缓存压缩管理器框架（同上）。

---

## Blogs & 长文

- [The State of FP8 KV-Cache and Attention Quantization in vLLM](https://vllm.ai/blog/2026-04-22-fp8-kvcache)（vLLM Blog，2026-04-22）— FP8 KV 缓存量化几乎使 decode 阶段每 token 延迟斜率减半，FlashAttention-3 支持 per-head FP8 scale，break-even 点从 BF16 下降到约 7k token。（本月无新文章，此为近期最相关参考。）

- [HiSparse: Turbocharging Sparse Attention with Hierarchical Memory](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/)（LMSYS Blog，2026-04-10）— SGLang HiSparse 用层级内存（GPU HBM → CPU DRAM → NVMe）管理 sparse attention 的 KV 缓存，实现超长上下文稀疏注意力推理。

- [DeepSeek-V4 on Day 0: Fast Inference to Verified RL with SGLang](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)（LMSYS Blog，2026-04-25）— 详述 SGLang 对 DSv4 混合稀疏注意力（SWA + sparse MLA top-k）的全面支持，包括 ShadowRadix prefix cache、HiSparse CPU 扩展 KV、MTP 推测解码等。

---

## 横向观察

**MLA + 稀疏注意力已成三框架当日最高热度共同方向。** vLLM 同一天合并两个 MLA 相关 bugfix（FLASHINFER_MLA_SPARSE_SM120、TRITON_MLA DCP 对齐），同时有 7 个以上 MLA/稀疏 MLA PR 在 review；SGLang 有 GLM-4 MoE 稀疏注意力索引、HiSparse AMD 移植等在推进；TRT-LLM 已将 DSv4 稀疏 MLA 后端（#15409）列为核心 feature，Q3 路线图明确计划 MLA 专用 kernel。三家在 **Blackwell SM120 适配** 上也高度一致：vLLM 当日合并 SM120 MLA 兼容修复，TRT-LLM 有 SM121 MLA 白名单 PR（#15434）在等合并，SGLang NVFP4 KV cache 也瞄准 SM120/SM121。
