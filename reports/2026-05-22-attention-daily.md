# Attention Daily — 2026-05-22

## TL;DR

- **SGLang** 将 HybridLinearKVPool chunked prefix cache 支持合并主分支（[#25753](https://github.com/sgl-project/sglang/commit/7cf193fe1faf681f76eaa68f01a13a524c7e8b27)），同步修复 nixl MLA key 及 FlashInfer A2A token cap 两个线上 bug
- **SGLang** FP8 Q8KV8 Sparse MLA Prefill JIT Kernel（SM90）待合并（[#25751](https://github.com/sgl-project/sglang/pull/25751)），长上下文 shape 下较 BF16 FlashMLA 基线快 1.15–1.31x；`flash_mla_sparse_fwd` 集成 PR（[#25418](https://github.com/sgl-project/sglang/pull/25418)）内核加速 1.35x 正在 review
- **TensorRT-LLM** 提出 cascade attention（[#14396](https://github.com/NVIDIA/TensorRT-LLM/pull/14396)），实验性 4.6× 超越当前 MMHA；同时废弃 StreamingLLM `sink_token_length`（[#14275](https://github.com/NVIDIA/TensorRT-LLM/pull/14275)）
- **vLLM** 新增实验性 attention sink 会话驱逐 API（[#43374](https://github.com/vllm-project/vllm/pull/43374)），StreamingLLM 风格保留前缀 sink token 同时驱逐中段——与 TRT-LLM 废弃方向形成对比
- 三框架同步推进 **Blackwell SM100+/SM120 + FlashInfer** 适配：vLLM 升 FlashInfer v0.6.11.post3（[#43251](https://github.com/vllm-project/vllm/pull/43251)）、SGLang SM100+ prefill（[#22921](https://github.com/sgl-project/sglang/pull/22921)）、TRT-LLM FlashInfer GDN for Qwen3.5（[#13644](https://github.com/NVIDIA/TensorRT-LLM/pull/13644)/[#13645](https://github.com/NVIDIA/TensorRT-LLM/pull/13645)）

---

## vLLM

### Merged PRs / Commits 直推 main

- [c68c55d](https://github.com/vllm-project/vllm/commit/c68c55d43e504745dbfc2d46b552e80acb74d4b9) — RISC-V RVV attention 内核扩展 VLEN=256 支持（[#42943](https://github.com/vllm-project/vllm/pull/42943)）
- [edafea3](https://github.com/vllm-project/vllm/commit/edafea35550fab0b185b885711ec048dfd2e1a4d) — 修复 FlashInfer TRTLLM NvFP4 整体式 MoE 路由错误（[#43223](https://github.com/vllm-project/vllm/pull/43223)）

### Open PRs / Issues 值得关注

**MLA / DeepSeek V4**

- [#43325](https://github.com/vllm-project/vllm/pull/43325) — 新增插件式 OOT MLA prefill backend 注册机制，允许第三方接入自定义 MLA 加速实现
- [#43058](https://github.com/vllm-project/vllm/pull/43058) — 修复 DeepSeek V4 MLA 融合内核在 `torch.compile` 下 `auto_functionalized` 未被消除的错误
- [#43306](https://github.com/vllm-project/vllm/pull/43306) — ROCm 手写 HIP sparse MLA 解码内核（gfx950 MFMA），非 gfx950 回退 Triton
- [#38476](https://github.com/vllm-project/vllm/pull/38476) — `TRITON_MLA_SPARSE` 后端，覆盖 SM8x/SM12x 上 FlashMLA-Sparse/FlashInfer-MLA-Sparse 不支持的 GLM-5、DeepSeek-V3.2

**KV Cache**

- [#43374](https://github.com/vllm-project/vllm/pull/43374) — 实验性 attention sink 会话驱逐 API：保留头部 sink token，驱逐中段 token，StreamingLLM 风格长上下文管理
- [#43251](https://github.com/vllm-project/vllm/pull/43251) — FlashInfer 升级至 v0.6.11.post3，含 SM120 W4A16 MoE 内核更新
- [#42524](https://github.com/vllm-project/vllm/pull/42524) / [#43258](https://github.com/vllm-project/vllm/pull/43258) — 修复 PD 分离 + 混合 Mamba 模型 Decode 侧 prefix cache 命中率为 0% 的 bug

**Issue**

- [#43308](https://github.com/vllm-project/vllm/issues/43308) — 报告 Gemma 4 在 v0.21.0 下 KV Cache 容量提升约 10x（性能正向反馈）
- [#40018](https://github.com/vllm-project/vllm/issues/40018) — `ROCM_AITER_MLA_SPARSE` prefill 在 gfx950 上提示长度 >20K token 时输出乱码，仍未修复

---

## SGLang

### Commits 直推 main

- [7cf193fe](https://github.com/sgl-project/sglang/commit/7cf193fe1faf681f76eaa68f01a13a524c7e8b27) — 支持 HybridLinearKVPool 的 chunked prefix cache（[#25753](https://github.com/sgl-project/sglang/pull/25753)），修复混合线性注意力模型的 prefix cache 断言失败
- [c3f9bc98](https://github.com/sgl-project/sglang/commit/c3f9bc9818c935975995baa6fb1bbc26ffaffacf) — 修复 nixl MLA key 及 backup skipping 逻辑（[#24376](https://github.com/sgl-project/sglang/pull/24376)）
- [8fa56a0a](https://github.com/sgl-project/sglang/commit/8fa56a0ab145a9e3626cd90bbcb554dc03a6cdb0) — 修复 FlashInfer A2A token cap sizing 错误（[#25907](https://github.com/sgl-project/sglang/pull/25907)）

### Open PRs 值得关注

**MLA / FlashMLA**

- [#25418](https://github.com/sgl-project/sglang/pull/25418) — 集成 `flash_mla_sparse_fwd`，内核速度 1.35x，总 CUDA 耗时提升 1.1x；长序列（>8192 token）强制走稀疏路径以绕开已知 chunked-prefill bug
- [#25751](https://github.com/sgl-project/sglang/pull/25751) — SM90 Q8KV8 FP8 Sparse MLA Prefill JIT Kernel，长上下文 shape 下超过 BF16 基线 1.15–1.31x
- [#23292](https://github.com/sgl-project/sglang/pull/23292) — [系列 1/N] MLA prefill 上下文并行（CP）首 PR，支持多 GPU 序列分割
- [#24737](https://github.com/sgl-project/sglang/pull/24737) — 接入 FlashInfer Cute-DSL MLA attention 内核，追踪上游 FlashInfer PR #2805+

**Blackwell 支持**

- [#22921](https://github.com/sgl-project/sglang/pull/22921) — FlashInfer GDN prefill/extend 扩展至 SM100+（B200），补全此前仅 decode 端的覆盖
- [#24692](https://github.com/sgl-project/sglang/pull/24692) — SM120（RTX 5090/DGX Spark）DeepSeek-V4/V3 完整支持，含 7 个 Triton fallback 内核（覆盖 desktop Blackwell 无 TMEM 的 MoE 和 attention 路径）

**KV Cache / Disagg**

- [#23515](https://github.com/sgl-project/sglang/pull/23515) — PD 分离层级流水线 KV 传输：RDMA 与 GPU 计算重叠，降低长提示 TTFT
- [#25846](https://github.com/sgl-project/sglang/pull/25846) — Context Parallel 模式下的动态 KV cache resharding

**Attention API**

- [#26019](https://github.com/sgl-project/sglang/pull/26019) — 将 `AttentionBackend` eager/CUDA graph/replay 三接口统一为 `init_forward_data` 单一 API
- [#25957](https://github.com/sgl-project/sglang/pull/25957) — `ContextParallelStrategy` 抽象层，统一 zigzag/interleave CP 策略并精简 CLI 参数

**Issue**

- [#25863](https://github.com/sgl-project/sglang/issues/25863) — Qwen3.5-397B-A17B-FP8 在 B300 TP4 上使用 `trtllm_mha + flashinfer_trtllm` MoE 时 GSM8K 准确率接近 0%，尚未定位根因

---

## TensorRT-LLM

### Commits 直推 main

- [075933ac](https://github.com/NVIDIA/TensorRT-LLM/commit/075933ac6684612aeb6d0f56d66dcc7925449e1f) — 新增 KV cache reuse probe 功能（[#14333](https://github.com/NVIDIA/TensorRT-LLM/pull/14333)）
- [66988254](https://github.com/NVIDIA/TensorRT-LLM/commit/66988254ed3f84aa4684c6423c63f81ddd134da3) — 修复 AutoDeploy attention DP world size 按 GPU 数量划分的错误（[#14148](https://github.com/NVIDIA/TensorRT-LLM/pull/14148)）

### Open PRs 值得关注

**Attention 性能**

- [#14396](https://github.com/NVIDIA/TensorRT-LLM/pull/14396) — 实验性 cascade attention，声称相比 MMHA 提升 4.6x，通过 `TRTLLM_ENABLE_CASCADE_MMHA` 开关控制
- [#14133](https://github.com/NVIDIA/TensorRT-LLM/pull/14133) — CuTe DSL 分页 MQA decode 内核：波形感知 SM 利用率策略替代旧的 HBM-minimize atom-split，提升低 batch decode 吞吐
- [#13721](https://github.com/NVIDIA/TensorRT-LLM/pull/13721) — 视觉生成新增 CUTEDSL attention 后端，支持 SAGE 量化（`QK16PV8`/`SAGE` 模式）

**KV Cache**

- [#13745](https://github.com/NVIDIA/TensorRT-LLM/pull/13745) — Gemma4 混合 head_dim KV cache 池（SWA 层 256 + 全局层 512），修复跨池 prefix reuse 和 disagg 传输此前静默错误
- [#14412](https://github.com/NVIDIA/TensorRT-LLM/pull/14412) — KV cache v2 SWA scratch reuse rewind：防止 speculative decoding 回滚污染共享 draft/target KV slot
- [#14275](https://github.com/NVIDIA/TensorRT-LLM/pull/14275) — 从 PyTorch attention 接口移除 StreamingLLM `sink_token_length`，废弃 `KvCacheConfig.sink_token_length`（此前静默产生错误结果）

**FlashInfer / MLA**

- [#13644](https://github.com/NVIDIA/TensorRT-LLM/pull/13644) / [#13645](https://github.com/NVIDIA/TensorRT-LLM/pull/13645) — FlashInfer GDN prefill + decoding kernel 用于 Qwen3.5，环境变量控制回退
- [#14426](https://github.com/NVIDIA/TensorRT-LLM/pull/14426) — SM120 NVFP4 W4A16 量化 + FlashInfer b12x 内核支持
- [#14254](https://github.com/NVIDIA/TensorRT-LLM/pull/14254) — DeepSeek V4 `o_a_proj` MLA 在 SM100 上默认开启融合 inv-RoPE + FP8 BMM
- [#13227](https://github.com/NVIDIA/TensorRT-LLM/pull/13227) — 修复 FlashMLA MTP 推测解码时 `block_ids_per_seq` 与 `kv_lens_cuda` 未同步重排导致的 CUDA 非法内存访问

**Disaggregated Serving**

- [#14057](https://github.com/NVIDIA/TensorRT-LLM/pull/14057) — AutoDeploy 新增基础 disagg 支持，覆盖 MHA 和 MLA 模型
- [#14020](https://github.com/NVIDIA/TensorRT-LLM/pull/14020) — 修复 disagg TP≥2 context executor 死锁（各 rank 进入 allgather 不一致导致永久挂起）
- [#13719](https://github.com/NVIDIA/TensorRT-LLM/pull/13719) — 修复 V2 KV cache + chunked prefill + SWA 场景下 FMHA 未收到窗口大小导致的崩溃

---

## Blogs & 长文

- 今日（5 月 21–22 日）无新发布的博文或技术长文。最近相关文章：vLLM 博客 5 月 18 日"PegaFlow for Production-Grade External KV Cache"（[link](https://blog.vllm.ai/)）；LMSYS 4 月 25 日"DeepSeek-V4 on Day 0 with SGLang"（[link](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)）。
- arXiv 近期（5 月 14 日）GQLA 论文（[2605.15250](https://arxiv.org/abs/2605.15250)）：提出兼容 MLA 权重的硬件自适应推理路径，同一组权重可在 H100 走 MQA 吸收路径、在 H20 走 GQA 路径，无需重训练。
- FlashInfer MLSys 2026 竞赛获奖内核今日（5 月 22 日）公开演示（[mlsys26.flashinfer.ai](https://mlsys26.flashinfer.ai/)），当前稳定版 FlashInfer 0.6.11。

---

## 横向观察

**MLA Sparse + Blackwell 三框架共振**：今日 vLLM、SGLang、TensorRT-LLM 均有大量 DeepSeek V4 MLA sparse attention 和 SM100+/SM120 覆盖工作并进。侧重点有分化：vLLM 聚焦 ROCm gfx950 HIP 内核与 torch.compile 兼容；SGLang 在做 FP8 稀疏 MLA JIT kernel 和 Context Parallel API 统一；TRT-LLM 推进 CuTe DSL 内核调优与 cascade attention 实验。三家都在跑同一赛道但技术路径各有侧重。

**Attention Sink 分歧**：TensorRT-LLM 正废弃 StreamingLLM `sink_token_length`（#14275），理由是"静默产生错误结果"；vLLM 同日新增实验性 attention sink 驱逐 API（#43374）。一废一立，值得关注各自的后续测试数据。
