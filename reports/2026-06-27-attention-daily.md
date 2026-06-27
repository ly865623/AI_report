# Attention Daily — 2026-06-27

## TL;DR

- **vLLM ROCm MLA crash 已修复**：AITER v0.1.16.post2 更改了 `mla_reduce_v1` 函数签名，导致 DeepSeek-R1-0528、Kimi-K2.6 等 MLA 模型在 gfx950 prefill 阶段崩溃，PR [#46760](https://github.com/vllm-project/vllm/pull/46760) 紧急修复已合并。
- **vLLM KV Cache 布局重构第 2 步**：[#44455](https://github.com/vllm-project/vllm/pull/44455) 提议将 K/V 合并到 content 维度，统一多种 attention 后端的内存布局，是 RFC #42082 的核心落地 PR。
- **SGLang HiCache 移除大内存约束**：[#28614](https://github.com/sgl-project/sglang/pull/28614) 已合并，HiCache 分级 KV 缓存不再强制要求大 host 内存，降低了部署门槛。
- **TensorRT-LLM DeepSeek-V4 稀疏 MLA 后端上线**：[#15409](https://github.com/NVIDIA/TensorRT-LLM/pull/15409) 为 DSv4 引入稀疏 MLA attention 后端，配套 MLA 模块独立化 [#15648](https://github.com/NVIDIA/TensorRT-LLM/pull/15648) 同步推进。
- **三框架集中攻坚 DSA / 稀疏 MLA**：vLLM 推进 FLASHINFER_MLA_SPARSE 的 DCP 支持 [#46076](https://github.com/vllm-project/vllm/pull/46076)、SGLang 落地 `flash_mla_sparse_fwd` [#25418](https://github.com/sgl-project/sglang/pull/25418)、TRT-LLM 上线 DSv4 稀疏 MLA 后端，三家在同一方向同频共振。

---

## vLLM

### Merged PRs

- [**#46760**](https://github.com/vllm-project/vllm/pull/46760) **[ROCm][Bugfix] Pass num_kv_splits to aiter mla_reduce_v1** — AITER 库新版本为 `mla_reduce_v1` 增加了必选参数 `num_kv_splits`，导致所有 MLA 模型（DeepSeek-R1-0528、Kimi-K2.6）在 gfx950 prefill 崩溃；传入 `0` 恢复旧行为。
- [**#36701**](https://github.com/vllm-project/vllm/pull/36701) **[Core] Remove FlashAttention block size restriction for hybrid models** — 移除 `FlashAttentionBackend.get_supported_kernel_block_sizes()` 中对 Mamba+attention hybrid 模型只允许 block size [16,32,64] 的限制，解锁更大 block size。
- [**#46753**](https://github.com/vllm-project/vllm/pull/46753) **[ModelRunner V2] Fix cross-attention block table sizing** — 修复 Nemotron-Parse 等 encoder-decoder 模型在 ModelRunner V2 下因 cross-attention block table 尺寸计算错误导致的 OOB crash。

### Open PRs / Issues 值得关注

- [**#46076**](https://github.com/vllm-project/vllm/pull/46076) **[Attention][DSA] support dcp for FLASHINFER_MLA_SPARSE** — 为 GLM-5.2 的 `FLASHINFER_MLA_SPARSE` 后端添加 DCP（disaggregated prefill）支持，已测 FP8 KV cache 路径。
- [**#46883**](https://github.com/vllm-project/vllm/pull/46883) **[Core] Use FlashInfer workspace sizing helper** — 让 vLLM 调用 FlashInfer 的 caller-owned workspace 计算接口，按 attention planning 实际需求预留 workspace，而非使用固定默认值。
- [**#44455**](https://github.com/vllm-project/vllm/pull/44455) **[2/N][KV-Cache Layout Refactor] Pack K/V into content dim** — KV Cache 布局重构系列第 2 步（RFC #42082），将 K、V 打包进 content 维度，统一多个 attention 后端的内存视图。
- [**#44544**](https://github.com/vllm-project/vllm/pull/44544) **[ROCm][MLA] AITER FP8 ASM prefill backend** — 为 gfx950 添加基于 AITER 持久化 ASM kernel 的 MLA prefill 后端，仅支持 FP8，现为 gfx950 默认后端。
- [**#46570**](https://github.com/vllm-project/vllm/pull/46570) **[Draft] Add MRV2 virtual-batch PCP for MLA** — MRV2 虚拟批次 prefill 上下文并行（PCP）草案，面向 MLA 和 sparse MLA，引入有状态 `PCPManager` 重写 `InputBatch`。
- [**#46104**](https://github.com/vllm-project/vllm/pull/46104) **[Spec Decode] Support SWA + DFlash for MiMo** — 推测解码 verifier 支持 sliding-window attention（SWA）与 DFlash 的各种因果/非因果组合，为 MiMo 打开路径。
- [**#34744**](https://github.com/vllm-project/vllm/pull/34744) **[WIP][Attention] Enable masked MHA for topk sparse attention using FA4** — 在特定序列长度甜点区，masked MHA 比 sparse MQA 更快；基于 FlashAttention 4 实现，参考 DeepSeek V3.2 论文。
- [**#45829**](https://github.com/vllm-project/vllm/pull/45829) **TRITON_ATTN FP8 KV cache on sm75–sm89** — 在 Turing（SM75）和 Ampere（SM80/86）上通过 `TRITON_ATTN` 后端支持 `--kv-cache-dtype fp8`。
- [**#46841**](https://github.com/vllm-project/vllm/pull/46841) **[Bugfix] Fix request-bound KV cache sizing** — 修复 Mamba 等 hybrid 模型在混合 token-proportional attention KV 与 request-bound KV 组时的 startup sizing 计算错误。
- [**Issue #46856**](https://github.com/vllm-project/vllm/issues/46856) — `ROCM_AITER_MLA_SPARSE` 在 ISL > ~76K 时输出 corruption（gfx942），v0.23.0 编译模式和 eager 模式均复现，待修。

---

## SGLang

### Merged PRs

- [**#28614**](https://github.com/sgl-project/sglang/pull/28614) **[HiCache] Remove large host mem constraint** — HiCache 分级 KV 缓存不再要求大 host 内存，减少部署限制，降低 L2 缓存层门槛。
- [**#29423**](https://github.com/sgl-project/sglang/pull/29423) **Avoid dynamic Q quantization in trtllm_mha** — 去除 `trtllm_mha` 路径中不必要的动态 Q 量化，提升 attention 路径推理效率。
- [**#25418**](https://github.com/sgl-project/sglang/pull/25418) **Integrate flash_mla_sparse_fwd** — 集成 FlashMLA 稀疏前向传播 kernel，为 DeepSeek 系列模型提供更高效的稀疏 MLA prefill。

### Open PRs / Issues 值得关注

- [**#29460**](https://github.com/sgl-project/sglang/pull/29460) **Fix SWA cache loc slicing for all attention backends** — 修复 sliding-window attention 在所有后端 cache location slicing 的 bug。
- [**#29350**](https://github.com/sgl-project/sglang/pull/29350) **[optimize] Fix SWA eviction boundary for unfinished inserts** — 修复 SWA 在 insert 未完成时的 eviction 边界错误。
- [**#27705**](https://github.com/sgl-project/sglang/pull/27705) **Fuse DSA (V3.2, GLM-5.x) indexer Q/K paths** — 将 DeepSeek Sparse Attention 的 indexer Q/K 计算路径融合为单一 kernel，减少显存读写。
- [**#25751**](https://github.com/sgl-project/sglang/pull/25751) **[Kernel] SM90 Q8KV8 FP8 Sparse MLA Prefill JIT Kernel** — 为 SM90（H100/H200）添加 FP8 稀疏 MLA prefill JIT kernel，含测试与 benchmark。
- [**#29413**](https://github.com/sgl-project/sglang/pull/29413) **[DSA] Enable draft-extend CUDA graph for DeepSeek Sparse Attention** — 为 DSA 启用 draft-extend CUDA 图捕获，提升推测解码效率。
- [**#29451**](https://github.com/sgl-project/sglang/pull/29451) **[GDN] Integrate FlashInfer for MTP cache mode** — 在 GDN（Gated-Delta-Net）最终恢复阶段集成 FlashInfer MTP cache 模式。
- [**#29168**](https://github.com/sgl-project/sglang/pull/29168) **[AMD] Enable unified-KV HiSparse on ROCm for DeepSeek-V4** — 在 ROCm 上为 DeepSeek-V4 启用 unified-KV HiSparse 稀疏 attention，对齐 CUDA 侧功能。
- [**#29304**](https://github.com/sgl-project/sglang/pull/29304) **[Feature] NVFP4 KV cache: SM120+SM121, Gemma-4 VO-split, FP4 prefix-cache** — 将 NVFP4 KV cache 扩展到 SM120/SM121 架构，同时修复 FP4 prefix-cache 正确性。
- [**#29368**](https://github.com/sgl-project/sglang/pull/29368) **[Mamba] Fix long-prefill accuracy drop in radix prefix-cache** — 修复 Mamba 模型在 radix prefix-cache 状态恢复时长 prefill 精度下降问题。
- [**Issue #29144**](https://github.com/sgl-project/sglang/issues/29144) — EAGLE 推测解码 + DP attention 在 draft 子通信器首次使用时集体死锁（DeepSeek-V4-Flash），待修。

---

## TensorRT-LLM

### Merged PRs

- [**#15546**](https://github.com/NVIDIA/TensorRT-LLM/pull/15546) **[fix] Stage KV block offsets through a fresh host buffer** — 修复批处理中 KV cache block offset 的数据竞争条件，提升正确性。
- [**#11685**](https://github.com/NVIDIA/TensorRT-LLM/pull/11685) **[fix] Evict empty KV cache blocks first** — KV cache 驱逐策略优化：优先驱逐空块，提升显存利用率。
- [**#14962**](https://github.com/NVIDIA/TensorRT-LLM/pull/14962) **[feat] Add MXFP8 weight format + CUTLASS W8A8 Linear and MoE** — 添加 OCP 标准 MXFP8（e4m3 + per-32-element UE8M0 block scale）权重量化，通过 CUTLASS 执行 MXfp8×MXfp8 W8A8 GEMM。

### Open PRs / Issues 值得关注

- [**#15409**](https://github.com/NVIDIA/TensorRT-LLM/pull/15409) **[feat] DSv4: sparse MLA attention backend** — 为 DeepSeek-V4 引入稀疏 MLA attention 后端，包含新的 attention routing 逻辑。
- [**#15648**](https://github.com/NVIDIA/TensorRT-LLM/pull/15648) **[chore] Move MLA module to separate file** — 将 MLA attention 模块从大文件中剥离，显式支持 dense 和 sparse 两条执行路径，为后续扩展铺路。
- [**#14396**](https://github.com/NVIDIA/TensorRT-LLM/pull/14396) **[perf] Cascade attention impl 4.6x faster than MMHA** — 实验性 cascade attention 实现，在 decode 阶段比 MMHA 快 4.6 倍（待合并）。
- [**#15519**](https://github.com/NVIDIA/TensorRT-LLM/pull/15519) **[feat] Chunked KVCache transfer for disaggregated serving** — Python Cache Transceiver 路径支持分块 KV cache 传输，改善长上下文分散式服务的传输效率。
- [**#15526**](https://github.com/NVIDIA/TensorRT-LLM/pull/15526) **[feat] Add prefix-aware scheduling config flag** — 添加 `enable_prefix_aware_scheduling` 配置开关，允许用户在需要时关闭 prefix 感知调度。
- [**#15569**](https://github.com/NVIDIA/TensorRT-LLM/pull/15569) **[fix] DSv4: bound indexer MQA-logits transient via query tiling** — DeepSeek-V4 DSA 稀疏 MLA indexer 在 disaggregated prefill 长上下文时可能死锁，通过 query tiling 解决。
- [**#15661**](https://github.com/NVIDIA/TensorRT-LLM/pull/15661) **[fix] Fix RoPE support in flashinfer trtllm-gen backend** — 修复 flashinfer trtllm-gen 后端的 RoPE（mRoPE position delta）支持缺失。
- [**#15655**](https://github.com/NVIDIA/TensorRT-LLM/pull/15655) **[fix] Enable disagg partial reuse store for PP>1** — 修复流水线并行度 > 1 时 disaggregated gen-first cache 复用报告错误。

---

## Blogs & 长文

- 无过去 24 小时内新发布的 attention 相关博客长文（最近相关长文：vLLM FP8 KV-Cache 状态报告 2026-04-22；LMSYS HiSparse 博客 2026-04-10）。

---

## 横向观察

**三框架同日集中推进稀疏 MLA / DSA**：vLLM 为 `FLASHINFER_MLA_SPARSE` 添加 DCP 支持（[#46076](https://github.com/vllm-project/vllm/pull/46076)），SGLang 落地 `flash_mla_sparse_fwd` 集成（[#25418](https://github.com/sgl-project/sglang/pull/25418) 已 merge），TRT-LLM 推出 DSv4 稀疏 MLA attention 后端（[#15409](https://github.com/NVIDIA/TensorRT-LLM/pull/15409)）。三家均将 DeepSeek 系列模型的稀疏 MLA 作为当前攻坚重点，kernel 层面（FlashMLA、FLASHINFER_MLA_SPARSE、CUTLASS DSA）各有侧重但目标一致。

**NVFP4 / FP8 KV cache 量化同步推进**：SGLang 扩展 NVFP4 KV cache 到 SM120/SM121（[#29304](https://github.com/sgl-project/sglang/pull/29304)），vLLM 为 SM75–SM89 补齐 FP8 KV cache 支持（[#45829](https://github.com/vllm-project/vllm/pull/45829)），TRT-LLM 新增 MXFP8 W8A8（[#14962](https://github.com/NVIDIA/TensorRT-LLM/pull/14962) 已 merge），三者方向趋同，量化覆盖从 Turing 到 Blackwell 全线铺开。
