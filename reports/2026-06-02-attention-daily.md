# Attention Daily — 2026-06-02

## TL;DR

- **TensorRT-LLM** 于 6 月 1 日 merge 两个关键 PR：废弃旧版 Triton attention backend（[#14194](https://github.com/NVIDIA/TensorRT-LLM/pull/14194)），以及修复 DeepSeek accuracy 回归（[#14774](https://github.com/NVIDIA/TensorRT-LLM/pull/14774)）
- **TensorRT-LLM** PR [#14751](https://github.com/NVIDIA/TensorRT-LLM/pull/14751) 开放审查：首次引入 DeepSeek-V4 sparse-MLA 支持，含 sparse KV cache 管理和 compressor/indexer kernel
- **vLLM** 新开 PR [#44253](https://github.com/vllm-project/vllm/pull/44253)：修复 DSV4/FlashMLA speculative decoding 输出乱码（warmup 与 CUDA graph capture 共享同一份 attention 元数据导致 speculator prefill 计算结果损坏）
- **SGLang** 两条 commit 直推 main：HiCache radix tree 节点分裂时 KV 数据丢失修复（[#16946](https://github.com/sgl-project/sglang/commit/dff45411daec045cc0afd0336ce98428aef9b530)）；trtllm_mla backend spec_v2 接口兼容性改善（[#26824](https://github.com/sgl-project/sglang/commit/118465f5b5e3b2283d9256103fc187689a702c39)）
- 近期重要发布：**FlashInfer v0.6.12**（FP8 MLA paged attention、SM120 Blackwell kernel）与 **vLLM v0.22.0**（MLA 算子融合、多层 KV offloading 框架）均于 5 月 29 日发布

---

## vLLM

### Merged PRs
（今日无确认 merged 的 attention 相关 PR）

### Open PRs 值得关注

- **#44264** 修复 Qwen3-Omni VIT attention 崩溃：`cu_seqlens` 在传入 FlashAttention-3 前未移至 GPU，引擎初始化失败 [link](https://github.com/vllm-project/vllm/pull/44264)
- **#44263** 将 DeepSeek-V4 多个 attention 子类统一为单一 `DeepseekV4Attention`，消除 MLA 代码冗余 [link](https://github.com/vllm-project/vllm/pull/44263)
- **#44253** 修复 DSV4/FlashMLA spec decode 输出乱码：warmup 与 CUDA graph capture 复用同一份 attention 元数据，speculator prefill 计算被污染 [link](https://github.com/vllm-project/vllm/pull/44253)
- **#44236** 修复 DeepSeek-V4 sparse attention CUTLASS DSL kernel 中 `cute.arch.fmin` 在 CUDA 12.x 下不兼容问题 [link](https://github.com/vllm-project/vllm/pull/44236)
- **#44082** 修复 SlidingWindowManager 在 EAGLE/MTP spec decode 激活时将所有 block 错误标记为不可缓存（cache-hit 对齐超出 SWA window 时触发）[link](https://github.com/vllm-project/vllm/pull/44082)
- **#42971** 修复 DFlash prefix cache 数据污染：prefix-hit 新请求未分配 lookahead block，drafter 写入共享 prefix block 损坏其他请求 KV [link](https://github.com/vllm-project/vllm/pull/42971)

### Open Issues 值得关注

- **#44223** [RFC] Semantic KV Cache Reuse Interface：提议在 exact prefix cache 之上增加语义相似性 KV 复用机制，面向长上下文工作负载 [link](https://github.com/vllm-project/vllm/issues/44223)
- **#44238** MooncakeConnector disaggregated prefill 并发传输场景下 KV cache buffer 存在竞争和数据损坏 [link](https://github.com/vllm-project/vllm/issues/44238)
- **#44250** LMCache 外部 KV cache key 未包含 LoRA adapter 身份，可能导致跨 adapter KV 命中污染 [link](https://github.com/vllm-project/vllm/issues/44250)

### Commits 直推 main
（今日无直推 main 的 attention 相关 commit）

---

## SGLang

### Merged PRs

- **#16946** [HiCache] 修复 radix tree 节点 split 时 KV cache 数据丢失：被分裂节点的 KV 内容未正确继承至新节点 [commit](https://github.com/sgl-project/sglang/commit/dff45411daec045cc0afd0336ce98428aef9b530)
- **#26824** [attn backend] trtllm_mla backend 中 spec_v2 的 `seq_lens_cpu` 改为可选参数，提升接口兼容性 [commit](https://github.com/sgl-project/sglang/commit/118465f5b5e3b2283d9256103fc187689a702c39)

### Open PRs 值得关注

- **#26982** 修复 `MLATokenToKVPool.move_kv_cache` 崩溃，解锁被 revert 的 spec-v2 tree drafting（eagle topk>1，page_size==1）[link](https://github.com/sgl-project/sglang/pull/26982)
- **#26988** 对 SWA KV pool free 路径四个 CUDA kernel（gather/mask/scatter/free）批处理融合，减少 kernel launch 开销 [link](https://github.com/sgl-project/sglang/pull/26988)
- **#26966** 修复 Gemma 4 MTP 与 trtllm_mha backend 结合时的 crash 问题 [link](https://github.com/sgl-project/sglang/pull/26966)
- **#26791** 修复 Gemma-4-26B-A4B-NVFP4 在 SM10X（Blackwell）上默认 attention backend 选择错误：错误 backend 导致 MMLU 从 0.622 暴跌至 0.037 [link](https://github.com/sgl-project/sglang/pull/26791)
- **#25418** 集成 `flash_mla_sparse_fwd` kernel（sparse FlashMLA 前向传播）至 SGLang MLA attention 后端 [link](https://github.com/sgl-project/sglang/pull/25418)
- **#26931** [AMD] 为 DeepSeek V4 在 AMD GPU（gfx942）上添加 SWA local KV cache 支持 [link](https://github.com/sgl-project/sglang/pull/26931)

### Open Issues 值得关注

- **#26957** trtllm_mha + FROZEN_KV MTP（NEXTN）在混合 SWA 模型（Gemma-4）上触发 CUDA 非法内存访问（sm_100）[link](https://github.com/sgl-project/sglang/issues/26957)
- **#26596** Gemma4 优化路线图，包含 DP Attention 计划 [link](https://github.com/sgl-project/sglang/issues/26596)
- **#20415** [Roadmap] 统一 Hybrid Radix Cache 重构：合并多个发散的 RadixCache 实现（SWA、Mamba 等）[link](https://github.com/sgl-project/sglang/issues/20415)

---

## TensorRT-LLM

### Merged PRs

- **#14194** AutoDeploy 废弃旧版 Triton attention backend，统一迁移至新实现（`triton_paged` 重命名为 `triton`，清理旧测试）[link](https://github.com/NVIDIA/TensorRT-LLM/pull/14194)
- **#14774** 修复 AutoDeploy DeepSeek accuracy 回归（改善 rotary embedding 验证逻辑）[link](https://github.com/NVIDIA/TensorRT-LLM/pull/14774)

### Open PRs 值得关注

- **#14751** 首次引入 DeepSeek-V4 支持：sparse-MLA attention、sparse KV cache 管理、compressor/indexer kernel、QK-norm fused op，含完整单元测试 [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14751)
- **#14793** 修复 AutoDeploy DeepSeek-R1 accuracy drop（MLA/RoPE 正确性问题）[link](https://github.com/NVIDIA/TensorRT-LLM/pull/14793)
- **#14805** FlashInfer 依赖升级至正式版 0.6.12（从 rc2）[link](https://github.com/NVIDIA/TensorRT-LLM/pull/14805)
- **#14800** 修复多模态输入 KV cache block key 哈希冲突：BLAKE3 序列化遗漏语义结构，导致不同图像映射到同一 cache key、错误 KV 复用 [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14800)
- **#14578** 激活 KVCacheManagerV2 自动调节器：PyExecutor 中挂接 between-iteration hook，首个生产调用方 [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14578)
- **#14280** 在 VisualGen pipeline 中启用 Variable/Sparse Attention（VSA）[link](https://github.com/NVIDIA/TensorRT-LLM/pull/14280)
- **#14057** AutoDeploy 基础 Disaggregated prefill 支持：PyExecutor 引入 KvCacheTransceiver [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14057)

### Open Issues 值得关注

- **#14828** AutoDeploy trtllm attention 不支持多 KV cache memory pool，导致混合 SWA 模型（sliding window + full attention 层）无法运行 [link](https://github.com/NVIDIA/TensorRT-LLM/issues/14828)
- **#14834** AutoDeploy pattern-matcher 重写后丢失 `layer_type` sharding hint（含 MLA 层），导致 hint-driven TP sharding 决策错误 [link](https://github.com/NVIDIA/TensorRT-LLM/issues/14834)

---

## Blogs & 长文

- **FlashInfer v0.6.12**（May 29）— FP8 output 的 CUTLASS MLA paged attention、SM120 Blackwell fmha_v2 kernel、动态 tokens-per-page TRTLLM-GEN GQA kernel；TRT-LLM PR #14805 同步跟进更新依赖 [link](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.6.12)

- **vLLM v0.22.0**（May 29）— 多层 KV 卸载框架（CPU + SSD via Mooncake）；MLA fused kernel（RoPE+KVCache+q_concat 三合一）；TRITON_MLA decode 全图 CUDA graph 捕获；FlashInfer Blackwell GDN prefill；FP8 在 SM12.1 [link](https://github.com/vllm-project/vllm/releases/tag/v0.22.0)

- **SGLang v0.5.12.post1**（May 26）— 修复 B200/B300 MLA deep_gemm scale packing 导致 decode 乱码；修复 sliding-window KV page 映射过期在约 2000 请求后导致 disagg 崩溃；HiSparse GSM8K 精度从 0.825 恢复至 0.960 [link](https://github.com/sgl-project/sglang/releases/tag/v0.5.12.post1)

- **TensorRT-LLM v1.3.0rc16**（May 26）— 集成 FlashInfer MLA attention backend；引入 SkipSoftmax sparse attention（视觉生成方向）；Ring Attention 与统一上下文并行 [link](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.3.0rc16)

- **FlashAttention-4 beta15**（May 27）— 新增 SM110 架构支持，vectorized mask_mod 适配 CuTe/Flex/SM100，Blackwell 全系（SM100/SM110/SM120）gating 完善 [link](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta15)

---

## 横向观察

今日三个框架在两条主线上高度趋同：

**MLA 生产化**：TensorRT-LLM 正式推进 DeepSeek-V4 sparse-MLA PR（#14751），同时修复旧 DeepSeek MLA/RoPE 精度问题（#14774/#14793）；vLLM 重构 MLA 代码架构（#44263 统一 attention 类）并修复 FlashMLA spec decode 元数据 bug（#44253）；SGLang 修复 MLA KV pool move 崩溃（#26982），并在集成 sparse FlashMLA kernel（#25418）。三家都在从"能跑"迈向"稳定+高效"。

**Blackwell（SM100/SM120）适配**：SGLang 修复 Gemma4-NVFP4 在 SM10X 上 attention backend 选择错误（精度崩溃级 bug，#26791）；vLLM 0.22.0 新增 FlashInfer Blackwell GDN prefill；FlashInfer 0.6.12 补全 SM120 kernel。Blackwell 平台下的 MLA 路径仍是高频 bug 来源，各框架都处于快速稳定化阶段。
