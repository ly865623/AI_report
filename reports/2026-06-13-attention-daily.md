# Attention Daily — 2026-06-13

## TL;DR

- **SGLang 一日合并 5 个 PR**，集中修复 EAGLE spec-decode 中的 KV 布局整合与 FlashInfer DP attention NaN 问题，并为 AMD 平台启用 Fused KV Materialization（[#27945](https://github.com/sgl-project/sglang/pull/27945)、[#27854](https://github.com/sgl-project/sglang/pull/27854)）
- **vLLM #45426** 正在为 FlashMLA sparse 路径启用 decode-context parallelism（DCP），覆盖 DeepSeek-V3.2 / GLM-5.x FP8 混合 batch（[链接](https://github.com/vllm-project/vllm/pull/45426)）
- **vLLM KV Cache 布局重构 RFC #42082** Part 2/3 同步推进，目标是将 K/V 打包进统一 content 维度并标准化 Mamba cache 存储（[#44455](https://github.com/vllm-project/vllm/pull/44455)、[#44456](https://github.com/vllm-project/vllm/pull/44456)）
- **TensorRT-LLM** 今日合并 disaggregated serving 的 beam search 支持（[#14876](https://github.com/NVIDIA/TensorRT-LLM/pull/14876)）和 KV transfer 状态共识机制（[#15139](https://github.com/NVIDIA/TensorRT-LLM/pull/15139)）
- **三家框架同日均有** GLM-5.1 / DeepSeek-V3.2（DSA 稀疏注意力）相关修复，显示该系列正进入各框架的全面适配阶段

---

## vLLM

### Merged PRs

- **#45322** [Use native DSA indexer decode path for next_n > 2 on SM100](https://github.com/vllm-project/vllm/pull/45322) — 移除 Blackwell SM100 上 DeepGEMM paged MQA logits 在 next_n > 2 时的 flatten 回退路径，启用原生 FP4 多 token decode，减少不必要的中间转换开销

### Open PRs 值得关注

- **#45426** [[Attention][MLA] FlashMLA sparse: enable DCP on fp8 mixed-batch path](https://github.com/vllm-project/vllm/pull/45426) — 为 DeepSeek-V3.2 / GLM-5.x 的 FP8 稀疏 MLA 路径启用 `--decode-context-parallel-size > 1`，修复跨 rank 的 LSE merge 和 DCP 感知的 KV pool 索引

- **#44455** [[2/N][KV-Cache Layout Refactor] Pack K/V into content dim](https://github.com/vllm-project/vllm/pull/44455) — RFC #42082 第 2 步：将所有注意力后端的 KV cache shape 从 `(num_blocks, 2, block_size, num_kv_heads, head_size)` 重构为 `(num_blocks, num_kv_heads, block_size, 2*head_size)`

- **#45470** [Hardware-agnostic model definition for DeepSeek V4](https://github.com/vllm-project/vllm/pull/45470) — RFC 草稿：提出统一的硬件无关 DeepSeek V4 模型定义，消除 NVIDIA/AMD 各平台间 MLA 代码的分叉

- **#45450** [Triton 3D flash-decoding 支持 MTP/EAGLE 和 sliding-window 层（B300）](https://github.com/vllm-project/vllm/pull/45450) — 将 Triton unified-attention 3D split-KV flash-decode 路径扩展至 query_len > 1 的 spec-decode verify step 及 sliding-window attention 层

- **#45477** [[Bugfix] 混合 Mamba/attention 模型的 prefix-cache 污染修复](https://github.com/vllm-project/vllm/pull/45477) — 修复 `--enable-prefix-caching` 与 spec-decode 并用时，chunked-prefill 中间块未对齐 mamba block 边界导致的 prefix cache 失效

- **#39420** [[Attention] HPC attention backend for SM90](https://github.com/vllm-project/vllm/pull/39420) — 引入腾讯 hpc-ops CUDA kernel 作为新的 `HPC_ATTN` v1 后端，针对 SM90 提供独立的 decode 和 prefill 两条路径

### Issues 值得关注

- **#45475** [KV offloading 与 DeepSeek-V4-Flash 并发时触发 CUDA launch failure](https://github.com/vllm-project/vllm/issues/45475) — 启用 native CPU KV offloading 时，prefill 密集请求并发触发 `cudaErrorLaunchFailure`，失败率随 kv-cache dtype 变化
- **#45474** [混合 KV cache 模型的 KV connector 加载失败时引擎崩溃](https://github.com/vllm-project/vllm/issues/45474) — `_update_requests_with_invalid_blocks` 假设单一 KV cache group，在 CSA+HCA+sliding-window 等混合架构（如 DeepSeek-V4-Flash）上崩溃
- **#45330** [NIXL GQA 复制模式断言失败（TP > num_kv_heads）](https://github.com/vllm-project/vllm/issues/45330) — NIXL connector 在 TP 度大于 num_kv_heads 时因缺少 GQA head 复制逻辑而报 assertion error

---

## SGLang

### Merged PRs

- **#27854** [[AMD][DFlash] Enable Fused KV Materialization](https://github.com/sgl-project/sglang/pull/27854) — 在 AMD ROCm 的 DFlash attention kernel 路径中启用融合 KV Materialization，提升 KV cache 写入效率

- **#27945** [Fix FlashInfer A2A NaN propagation with DP attention](https://github.com/sgl-project/sglang/pull/27945) — `--moe-a2a-backend flashinfer` 与 `--enable-dp-attention` 组合时，`global_num_tokens` 坍缩产生静默 NaN/inf logits；修复了 `moe_dense_tp_size` 中的 NaN 传播

- **#28081** [FrozenKVMTPCudaGraphRunner 迁移至共享 DecodeCudaGraphRunner 基类](https://github.com/sgl-project/sglang/pull/28081) — spec-decode 中 frozen-KV MTP CUDA graph runner 从独立实现迁移至共享基类，统一 KV-layout 逻辑

- **#28093** [EAGLE draft-extend 准备逻辑移至 EagleDraftWorkerBase](https://github.com/sgl-project/sglang/pull/28093) — 将 draft-extend forward-batch 准备（含 KV-layout 逻辑）从 `SpecInput` 迁移至 `EagleDraftWorkerBase`

- **#28105** [prepare_for_draft 移至 EagleDraftWorkerBase](https://github.com/sgl-project/sglang/pull/28105) — 将 `prepare_for_draft` 及其 `duplicate_prefix_tail_to_draft_branches` KV-layout 辅助函数从 Mixin 移至 worker 基类

### Open PRs / Issues 值得关注

- **#27954** [DeepSeek-V4 MLA decode q-heads 补齐到 64 强制使用 FlashMLA head64 kernel](https://github.com/sgl-project/sglang/pull/27954) — TP 场景下 per-rank q-heads 触发了 FlashMLA 的慢速 head128 路径，补齐为 64 后切换到快速 head64 kernel

- **#28110** [DSA indexer LoRA 支持 GLM-5.1 / DeepSeek-V3.2](https://github.com/sgl-project/sglang/pull/28110) — GLM-5.1 / DeepSeek-V3.2 使用 DSA（Dynamic Sparse Attention），新增对 `wq_b`、`wk`、`weights_ptr` 等稀疏注意力路由投影的 LoRA 支持

- **#28102** [修复 Nemotron 的 DP attention + EP 模式](https://github.com/sgl-project/sglang/pull/28102) — Profiling 发现 `--enable-dp-attention --ep-size 8` 下 all-reduce+reduce-scatter 顺序错误，修复为仅在 experts 后执行 RS

- **#27574** [RFC: Agentic 工作负载的可编程 KV Cache 接口](https://github.com/sgl-project/sglang/issues/27574) — 提案：允许外部编排器通过 router 传递 KV cache 操作意图（pin/evict/prefetch），优化多轮 agentic 工作负载的缓存命中率

---

## TensorRT-LLM

### Merged PRs

- **#14876** [Disaggregated serving 支持 beam search](https://github.com/NVIDIA/TensorRT-LLM/pull/14876) — 在 disaggregated KV 传输路径中加入 beam-width-aware KV block 元数据，支持跨 context/generation server 的 beam search

- **#15139** [Disagg transfer 状态共识机制](https://github.com/NVIDIA/TensorRT-LLM/pull/15139) — 通过 `CacheTransceiver` 增加 disaggregated KV 传输终态共识步骤，确保 in-flight 请求取消时 KV cache 传输状态安全

### Open PRs 值得关注

- **#15106** [KV-cache compression manager 框架](https://github.com/NVIDIA/TensorRT-LLM/pull/15106) — 新增基于 `BaseResourceManager` 的 KV cache 压缩框架（支持 token eviction / KV compaction），默认不激活，需用户提供压缩策略

- **#15313** [reset_prefix_cache Python API](https://github.com/NVIDIA/TensorRT-LLM/pull/15313) — 添加 `reset_prefix_cache` Python API 和 HTTP 端点（对标 vLLM/SGLang），用于 benchmark 轮次间刷新 prefix cache 状态

- **#15287** [AutoDeploy: 为 Super V3 MTP 启用 chunked prefill](https://github.com/NVIDIA/TensorRT-LLM/pull/15287) — 移除 CUDA graph capture 时触发 host sync 的 overlap scheduler，为 SuperV3 + MTP 启用 chunked prefill

- **#15251** [刷新 draft KV cache 的 FlashMLA 元数据](https://github.com/NVIDIA/TensorRT-LLM/pull/15251) — 修复 spec-decode KV cache 切换期间 FlashMLA 元数据状态管理错误

### Issues 值得关注

- **#15295** [GLM-5.1-FP8 在 H200 上 tool-use 时输出乱码（deepseek_v3.2 FP8 + DSA 路径）](https://github.com/NVIDIA/TensorRT-LLM/issues/15295) — FP8 数值在 DSA 稀疏注意力路径下（大上下文 > 2048 token 时进入稀疏区间）logits 崩塌，同权重在 SGLang/vLLM 下表现正常，定位为 TRT-LLM 端 FP8 数值问题

---

## Blogs & 长文

（今日三个团队均无检测到新发布的技术博文）

---

## 横向观察

**GLM-5.1 / DeepSeek-V3.2 的 DSA 是今日三家共同的压力测试点**：vLLM 正在为 FlashMLA sparse + DCP 做适配（#45426），TensorRT-LLM 收到了 FP8 DSA 路径 logits 崩塌的 bug report（#15295），SGLang 在推进 DSA indexer 的 LoRA 支持（#28110）。三家在 DSA 支持的完整度上仍有差距，TRT-LLM 端的 FP8 数值问题尤其值得关注。

**Spec-decode 的 KV 布局管理是 SGLang 今日最活跃的整合方向**：5 个合并 PR 中有 3 个（#28081、#28093、#28105）都在将 draft KV-layout 逻辑从分散的 Mixin/dataclass 收敛到统一的 `EagleDraftWorkerBase`，这属于有计划的大规模 spec-decode 架构整理。
