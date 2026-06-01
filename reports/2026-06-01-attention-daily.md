# Attention Daily — 2026-06-01

## TL;DR

- **TensorRT-LLM #14618**：将 `FlashInferTrtllmGenAttention` 升为 Blackwell+ GPU 的**默认** decode 注意力后端，取代原有 `TrtllmGenAttention`——decode 路径重大默认切换。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14618)
- **SGLang 直推 main**：合入滑动窗口注意力（sliding-window attention）KV canary 差异报告工具（#26820），以及 DP attention 路由专家设备缓冲区溢出修复（#26123）。[#26820](https://github.com/sgl-project/sglang/commit/7dd19ae3d8aa2abd2e4aa71281abf08c22b56bb6) / [#26123](https://github.com/sgl-project/sglang/commit/376635c1e3aa2abd2e4aa71281abf08c22b56bb6)
- **TensorRT-LLM #14751**：新增 DeepSeek-V4 全流程支持，引入 sparse-MLA kernel、稀疏 KV cache 管理及 QK-norm 融合算子，是本周期最大新架构落地。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14751)
- **SGLang #26796（Bug）**：`MambaRadixCache.sanity_check()` 在每个调度 tick 均执行 O(N) 树遍历，高并发多流场景下导致服务器卡死，需关注是否有修复跟进。[链接](https://github.com/sgl-project/sglang/issues/26796)
- **vLLM #43827**：将 TRT-LLM 的 generation attention kernel 集成进 vLLM 用于 DeepSeek-V4 MLA decode，三框架在 DeepSeek-V4 MLA 路径上走向交汇。[链接](https://github.com/vllm-project/vllm/pull/43827)

---

## vLLM

### Merged PRs

- **#44118** docs: fix MLA attention docstring examples — 修正 `mla_attention.py` 模块级 docstring 中未定义变量 `q`（应为 `q_nope`）以及错误的 `@ self.num_heads` 表达式，并澄清 chunked prefill 下 `Sq/Skv` 比值描述。[链接](https://github.com/vllm-project/vllm/pull/44118)

### Open PRs 值得关注

- **#43827** [DSv4] Adding TRTLLM gen attention kernel — 将 TensorRT-LLM 的 generation attention kernel 引入 vLLM，为 DeepSeek-V4 MLA decode 路径提供备选，同时增加 `FlashInferMLASparseMetadata` 每步缓存与稀疏注意力 indexer 支持。[链接](https://github.com/vllm-project/vllm/pull/43827)
- **#44065** [FlashAttention] Sync FA with upstream — 同步 vLLM 内部维护的 FlashAttention 分支至上游 `vllm-project/flash-attention` 最新变更（PR #141）。[链接](https://github.com/vllm-project/vllm/pull/44065)
- **#39168** [ROCm] Expanded sparse MLA support — 将 ROCm 平台的 sparse MLA 支持扩展到 block size 16，修复 KV cache kernel 对非 16 倍数 block stride 的越界写入，并新增对应 Triton kernel。[链接](https://github.com/vllm-project/vllm/pull/39168)
- **#39192** [ROCm] Fix shuffled KV-cache writes for hybrid attention layouts — 修复 ROCm shuffled KV-cache writer 对非连续 KV cache view 的布局假设错误，解决混合 attention+mamba 模型 decode 时的数据污染问题。[链接](https://github.com/vllm-project/vllm/pull/39192)
- **#44136** fix(qwen): implement `use_logn_attn` — 为 Qwen1 长上下文模型实现此前被忽略的 `use_logn_attn` 标志，对超过训练上下文长度的序列按 `log(pos)/log(seqlen)` 缩放 query，稳定注意力熵。[链接](https://github.com/vllm-project/vllm/pull/44136)
- **#44144** [DSV4][XPU] Add MHC fused_post_pre support — 在 Intel XPU 上为 DeepSeek-V4 实现 `MHCFusedPostPreOp`（多头压缩 fused post+pre attention 算子），与 AMD/CUDA 行为对齐。[链接](https://github.com/vllm-project/vllm/pull/44144)
- **#39745** [v1] Expose num_prompt_tokens in CommonAttentionMetadata — 在 attention metadata 中暴露每请求的完整 prompt 长度，修正 chunked prefill 下 RoPE 缩放等依赖序列位置的计算错误。[链接](https://github.com/vllm-project/vllm/pull/39745)
- **#44130** [Bugfix] Fix `sequence_parallel_chunk_impl` custom op aliasing — 修复 FlashInfer 序列并行分块算子在序列长度已被 `tp_size` 整除时返回输入别名视图，引发 in-place 写入错误的问题。[链接](https://github.com/vllm-project/vllm/pull/44130)

### Issues 值得关注

- **#38887** Gemma 4 E4B 因 attention head 维度异构（256 vs 512）被强制回退 Triton attention kernel，推理吞吐下降约 10 倍（RTX 4090 上 ~9 tok/s vs 预期 ~100+ tok/s）。[链接](https://github.com/vllm-project/vllm/issues/38887)
- **#42084** prefix caching + ≥10 speculative tokens 组合触发 GDN attention `mamba_get_block_table_tensor` 中 `torch.gather` 越界，DGX Spark sm_121a 上复现。[链接](https://github.com/vllm-project/vllm/issues/42084)
- **#43755** `_check_enough_kv_cache_memory` 未考虑 TP/PP 分片，多卡部署启用 KV offloading 时误报内存不足而启动失败。[链接](https://github.com/vllm-project/vllm/issues/43755)
- **#44096** [LMCache] `update_state_after_alloc` 传入错误 `cache_salt` 导致多租户场景下 KV cache 读锁泄漏至 TTL 过期。[链接](https://github.com/vllm-project/vllm/issues/44096)

### Commits 直推 main

- `8b8546d` docs: fix MLA attention docstring examples（对应 PR #44118，2026-05-31 合入）— 本日唯一 attention 相关直推提交。[链接](https://github.com/vllm-project/vllm/commit/8b8546da1c3ba65097357523bc24199e36eddf65)

---

## SGLang

### Merged PRs / Commits 直推 main

- **#26820** Add a sliding-window-attention divergence reporter for the KV-canary — 为 KV 正确性探针（canary）新增滑动窗口注意力偏差检测报告器，便于在 SWA 模型上自动发现 KV cache 计算分歧。[链接](https://github.com/sgl-project/sglang/commit/7dd19ae3d8aa2abd2e4aa71281abf08c22b56bb6)
- **#26123** Fix routed-experts device buffer overflow under DP attention — 修复 DP（数据并行）attention 路径中路由专家设备缓冲区在大批量时的溢出问题。[链接](https://github.com/sgl-project/sglang/commit/376635c1e3aa2abd2e4aa71281abf08c22b56bb6)

### Open PRs 值得关注

- **#26203** Fix MLA scaling when YARN scaling is disabled — 修复 MLA 在 `apply_yarn_scaling=False`（如 Mistral/Pixtral 配置）时错误地二次应用 YARN mscale，导致 B200 NVFP4 上精度下降。[链接](https://github.com/sgl-project/sglang/pull/26203)
- **#26854** Bump FlashInfer to 0.6.12 and cutedsl to 4.5.2 — FlashInfer 依赖升级，跟进上游 kernel 优化与 bug 修复。[链接](https://github.com/sgl-project/sglang/pull/26854)
- **#26830** Support FlashInfer SM100 GDN MTP verify — 在 SM100/B200 GPU 上为 GDN 投机解码启用 FlashInfer BF16-state MTP verify kernel。[链接](https://github.com/sgl-project/sglang/pull/26830)
- **#26643** Fix FlashInfer dispatcher workspace sizing with chunked prefill — 将 FlashInfer MoE dispatcher 的 workspace 大小上限改为 `chunked_prefill_size`，防止大批量 prefill 时欠分配；同时修复 CUDA graph capture 时 DP attention 的 `global_num_tokens` 传递错误。[链接](https://github.com/sgl-project/sglang/pull/26643)
- **#26865** Lazy Mamba extra-buffer allocation for radix cache — 对 Mamba 模型仅在 radix cache 实际需要边界跟踪时才分配第二个 ping-pong buffer slot，减少内存开销。[链接](https://github.com/sgl-project/sglang/pull/26865)
- **#26588** Optimize Gemma4 H200 extend attention — 针对 Gemma4 prefill-heavy 场景（Lq=129-256）调优 Hopper extend attention block size，并新增 MoE/QKV-RMSNorm 融合 Triton kernel。[链接](https://github.com/sgl-project/sglang/pull/26588)
- **#26824** Make spec_v2 `seq_lens_cpu` optional in trtllm_mla backend — 修复 TRT-LLM MLA 注意力后端在投机解码 v2 路径中因 `seq_lens_cpu` 未设为可选导致的兼容性问题。[链接](https://github.com/sgl-project/sglang/pull/26824)

### Issues 值得关注

- **#26796** `MambaRadixCache.sanity_check()` O(N) 堆遍历在每个调度 tick 触发，高并发多流场景下导致所有 TP rank 卡在 99% CPU 并挂起服务器。[链接](https://github.com/sgl-project/sglang/issues/26796)
- **#26575** [Feature] 为 Kimi Delta Attention（KDA）模型启用 `MambaRadixCache`（prefix caching）—— 当前 `support_mamba_cache=False` 阻止 KimiLinearForCausalLM 使用 SSM 状态级 prefix caching。[链接](https://github.com/sgl-project/sglang/issues/26575)
- **#25371** [RFC] KV cache 内存池/分配器重构提案：将 `mem_cache/` 拆分为 MHA、MLA、GQA、NSA、Mamba、DeepSeek V4 各族独立模块，消除交叉污染。[链接](https://github.com/sgl-project/sglang/issues/25371)

---

## TensorRT-LLM

### Merged PRs / Commits 直推 main

（今日无通过 commit 搜索可见的 attention 相关直推提交）

### Open PRs 值得关注

- **#14618** Default on `FlashInferTrtllmGenAttention` — 将 FlashInfer 的 TRT-LLM 生成注意力实现升为 Blackwell+ GPU 的**默认** decode 后端，取代原有 `TrtllmGenAttention`，是解码路径的重大默认切换。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14618)
- **#14751** [feat] Support DeepSeek-V4 model — 端到端引入 DeepSeek-V4，新增 sparse-MLA kernel、稀疏 KV cache 管理（spare KV cache block 索引）、QK-norm fused 算子及 MoE routing，是框架迄今最完整的 sparse-MLA 实现之一。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14751)
- **#14678** [fix] Fix hang issue in chunked prefill — 直接修复 chunked prefill 执行路径上的挂起（hang）bug。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14678)
- **#13645** [feat] Enable FlashInfer GDN decoding kernel for Qwen3.5 — 为 Qwen3.5 开启 FlashInfer-based GDN decode kernel 的可选支持。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/13645)
- **#13944** VisualGen: Attention2D + RingAttention + Ulysses — 为 VisualGen 模块新增 `RingAttention` 实现，并支持 `Attention2D` 与 Ulysses head 并行组合，实现带环形通信重叠的多 GPU 分布式注意力。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/13944)
- **#14049** [fix] Synchronize MLA cache reuse fallback metadata — 修复关闭 KV cache block reuse 时 MLA fallback 路径遗留过期 attention runtime 元数据、导致配置状态不一致的正确性问题。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14049)
- **#14795** [fix] AutoDeploy: skip explicit shape-prop after MLIR elementwise fusion — 修复 `fuse_rope_into_trtllm_attention` 与 `mlir_elementwise_fusion` 同阶段运行时，fused-QKV attention tensor 的 shape 传播错误，导致后续 reshape 崩溃。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14795)

---

## Blogs & 长文

（今日未检索到三家团队发布的新 blog 或长文中与 attention 相关的内容；releases API 访问受限，无法确认是否有新版本发布。）

---

## 横向观察

**三框架正在 MLA + FlashInfer 方向明显趋同：**

- **DeepSeek-V4 sparse-MLA** 同时出现在 vLLM（#43827 集成 TRT-LLM gen attention kernel）、SGLang（#26203 修复 MLA+YARN 缩放，#26824 修复 trtllm_mla 后端）和 TensorRT-LLM（#14751 正式引入 sparse-MLA），三框架首次在同一日内均有 MLA 相关活跃进展。
- **FlashInfer 被推为默认 decode 后端**：TensorRT-LLM 正在将 `FlashInferTrtllmGenAttention` 设为 Blackwell 默认（#14618），SGLang 同日 bump FlashInfer 至 0.6.12（#26854）并推进 SM100 MTP verify（#26830），vLLM 则同步 FA 上游（#44065）并在 sequence_parallel 路径修复 FlashInfer 集成 bug（#44130）。这标志着 FlashInfer 已成为主流框架 decode 阶段的事实标准 attention backend。
