# Attention Daily — 2026-06-04

## TL;DR

- **SGLang 合并 `flash_mla_sparse_fwd`**（[#25418](https://github.com/sgl-project/sglang/pull/25418)）：将 MLA prefill 内核替换为稀疏前向版本，实测 1.35x 加速，并修复 >8192 token 时 chunked prefill 的正确性问题。
- **vLLM 合并 Gemma4 MTP 投机解码**（[#43241](https://github.com/vllm-project/vllm/pull/43241)）：MRv2 路径下草稿层复用目标模型最终层 KV cache，支持 Q-only 草稿步骤，不再写入新 KV。
- **vLLM 推进 KV cache 布局大重构**（[#44455](https://github.com/vllm-project/vllm/pull/44455)）：提议将所有 attention 后端的 K/V 打包进 content 维，统一跨后端布局；配套 [#44458](https://github.com/vllm-project/vllm/pull/44458) 移除遗留形状 API。
- **vLLM 引入 DSv4 TRTLLM-GEN 稀疏 MLA 解码内核**（[#43827](https://github.com/vllm-project/vllm/pull/43827)）：FlashInfer MLA + 稀疏 C128 混合批次解码，单步只运行一次索引构建而非每层一次。
- **TensorRT-LLM 新增 Video Sparse Attention（VSA）**（[#14280](https://github.com/NVIDIA/TensorRT-LLM/pull/14280)）：专为 Blackwell GPU 上的视觉生成模型设计，可配置门控张量控制稀疏度。

---

## vLLM

### Merged PRs

- **#43241** [Model Runner V2] Gemma4 MTP 投机解码支持 — 在 MRv2 执行路径下完整接入 Gemma4 Multi-Token Prediction：草稿层绑定到目标模型同一 attention 组的末层 KV cache（KV 共享），Q-only 草稿步骤不写新 KV 条目；将 EagleSpeculator 重构为 BaseSpeculator 继承体系（MTPSpeculator / Gemma4Speculator 等）。Llama3+Eagle、Qwen3+Eagle3、DSv3.2+MTP 均与 MRv1 持平或更优。[[link]](https://github.com/vllm-project/vllm/pull/43241)

- **#43982** [Bugfix] Gemma4 MTP + FlashAttention 并发批量尺寸不匹配 — 修复高并发时 `per_group_block_tables` 的 padding 行未被裁剪，导致 FlashAttention 报 `batch_size must be equal to batch_size_k`。[[link]](https://github.com/vllm-project/vllm/pull/43982)

- **#44253** [Bugfix] MRv2 FlashMLA 后端 warmup/capture 共享 attention 元数据导致输出乱码 — FlashMLA 懒初始化元数据，warmup 触发初始化但 capture 跳过，导致图中未录制 init kernel；改为每个阶段独立分配元数据对象。[[link]](https://github.com/vllm-project/vllm/pull/44253)

### Open PRs 值得关注

- **#44455** [Attention] 跨 attention 后端统一 K/V 布局 — 将所有后端（flash_attn、FlashInfer、Triton）的 KV cache 从 `(blocks, 2, block_size, heads, head_size)` 改为 `(blocks, heads, block_size, 2×head_size)`，K/V 打包进 content 维度，消除大多数代码路径中的 `get_kv_cache_stride_order()`。[[link]](https://github.com/vllm-project/vllm/pull/44455)

- **#43827** [DSv4] 集成 TRTLLM-GEN 稀疏 MLA 解码内核 — DeepSeek V4 C128A 层复用 TRTLLM-GEN：缓存 `FlashInferMLASparseMetadata` 使稀疏索引 Triton 内核每步只构建一次；支持 FP8 标量/张量两种 scale；CuTeDSL compressor 写入 BF16/per-tensor FP8 cache 并内嵌 RoPE 编码。[[link]](https://github.com/vllm-project/vllm/pull/43827)

- **#43232** XQA 解码内核 — 在 Hopper（SM90）上启用 FlashInfer TRTLLM/XQA 解码路径，decode 走 `trtllm_batch_decode_with_kv_cache`，prefill 保持原 FlashInfer 路径；独立追踪 BF16/FP16 query + FP8 KV cache 的 dtype。[[link]](https://github.com/vllm-project/vllm/pull/43232)

- **#44357** [Refactor] 解耦 `find_longest_cache_hit()` — 将 FullAttention、SlidingWindow、ChunkedLocal、Mamba、CrossAttention 各子类中重复的 prefix cache 命中逻辑提取到基类统一流水线，净减 62 行。[[link]](https://github.com/vllm-project/vllm/pull/44357)

- **#42749** [AMD] Qwen3-30B QK Norm + RoPE + KV Cache 运行时融合 — 在 `ROCM_AITER_FA` 和 `ROCM_AITER_UNIFIED_ATTN` 后端上，通过 inductor 替换融合为单一 HIP kernel（`fused_qk_norm_rope_cache_pts_quant_shuffle`），覆盖所有 decoder attention 层。[[link]](https://github.com/vllm-project/vllm/pull/42749)

- **#44230** 优化 DSv4 稀疏 attention C128 CuTeDSL compressor 内核 — 针对真实 vLLM KV layout（head_size=512、compress_ratio=128、block_size=8）专用化内核，在 NVIDIA B300 上 1K–16K token 实测 1.08–1.69x 加速。[[link]](https://github.com/vllm-project/vllm/pull/44230)

- **#44409** [Bugfix] 跨 attention 组 prefix cache 命中两阶段 KV 分配 — 修复 Gemma-4 等混合模型中跨组 prefix hit + 外部 KV 分配竞态，导致同一物理 KV 块被两个组重复分配。[[link]](https://github.com/vllm-project/vllm/pull/44409)

---

## SGLang

### Merged PRs

- **#25418** 集成 `flash_mla_sparse_fwd` — 将 MLA prefill 路径从 `flash_mla_with_kvcache` 切换至稀疏前向版本，内核层面 1.35x 加速，并修复 chunked prefill 在 >8192 token 时的正确性 bug。[[link]](https://github.com/sgl-project/sglang/pull/25418)

- **#27091** 统一 full→SWA KV 索引翻译到 `init_forward_metadata` — 原实现中 SWA 索引翻译散布在写路径（懒缓存）和读路径（按需 memoize），在 cuda-graph runner 和 spec draft runner 中各有副本；统一后每个 forward pass 只翻译一次，移除 `invalidate_loc_cache()` 调用。[[link]](https://github.com/sgl-project/sglang/pull/27091)

- **#26894** [AMD] DSv4 MLA 压缩器 norm+rope+hadamard Triton 融合内核 — 在 AMD MI355X 上将 RMSNorm + RoPE + Walsh-Hadamard 变换融合进单一 Triton kernel，消除两个 back-to-back kernel 之间的 HBM 往返，降低 C-type 层 decode 延迟。[[link]](https://github.com/sgl-project/sglang/pull/26894)

- **#27188** [AMD] 修复 TP2 DeepSeek-R1 nhead=64 MLA decode crash — AITER 持久 MLA decode kernel 的 head-count 门控只覆盖 nhead=32/128，TP2 下 nhead=64 产生错误的非持久元数据；将 64 加入门控。[[link]](https://github.com/sgl-project/sglang/pull/27188)

- **#27153** [diffusion] 移除 FlashAttentionImpl 冗余的 forward context 查找 — attention metadata 已直接传入时跳过全局 context re-read，消除扩散模型 FlashAttention forward 中不必要开销。[[link]](https://github.com/sgl-project/sglang/pull/27153)

### Open PRs 值得关注

- **#27183** Gemma4 YOCO fast-prefill — 对 `num_kv_shared_layers > 0` 的 KV 共享解码层，在 prefill 时跳过除每请求最后一个 token 以外的所有 per-token 计算（Q 侧 norm/proj/RoPE/attention/MLP 全部跳过）。新增 `--kv-sharing-fast-prefill` 开关。[[link]](https://github.com/sgl-project/sglang/pull/27183)

- **#26218** 解码侧 radix cache 支持 SWA 混合模型 — PD 分离部署下的 decode radix cache 现可处理 sliding-window 混合模型（如 gpt-oss）：full-attention 层复用 radix 前缀；SWA 层仅重用至 SWA 边界。[[link]](https://github.com/sgl-project/sglang/pull/26218)

- **#27177** TRTLLM MHA 完全 CPU/GPU 重叠 — 在 `TRTLLMHAAttnBackend` 上设 `needs_cpu_seq_lens=False`，使 MHA 后端加入全重叠执行路径，在缺少 `seq_lens_cpu` 时回退到 GPU `.max()`。[[link]](https://github.com/sgl-project/sglang/pull/27177)

---

## TensorRT-LLM

### Merged PRs

- **#14326** 编码器 CUDA graph 支持（`llm.encode()`）— 将 MHA + FlashInfer attention 后端的编码器 forward 纳入 CUDA graph 捕获与回放，支持 `return_raw_logits`。[[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14326)

### Open PRs 值得关注

- **#14280** 视频稀疏 Attention（VSA）for VisualGen — 为 Wan 视觉生成流水线新增 Video Sparse Attention 算法，专为 Blackwell GPU 优化；引入 `VideoSparseAttentionConfig`，通过门控张量控制稀疏度。[[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14280)

- **#13919** T5 encoder-decoder PyTorch 后端支持 — 实现 cross-attention 元数据处理、自注意力 + 交叉注意力双 KV cache 池、TRTLLM attention 后端接入 cross-attention；支持 beam_width > 1。[[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/13919)

- **#14876** 分离式服务支持 beam search — 将 disaggregated serving 的 KV cache 传输扩展至 beam_width > 1：KV 元数据改为二维（beam 维），C++ `CacheFormatter` 移除 `beamWidth==1` 守卫，支持 sliding-window 和 prefix cache 块裁剪。[[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14876)

- **#11943** Qwen2.5/3/3.5-VL 视觉 attention 性能优化 — 取消对 HF RoPE 的运行时依赖，增加每 tile GPU RoPE 频率 L2 缓存，修正 mRoPE 和视觉块 RoPE 的正确性问题，启用 LLM prefill 的 piecewise CUDA graph 及 vision rope_position_ids 的异步 H2D 传输。[[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/11943)

- **#14759** StepFun Step-3.7-Flash AutoDeploy 支持 — 198B 稀疏 MoE 模型，含 mixed full/SWA attention（64Q 全局头 + 96 滑窗头，8 KV 头）+ sigmoid 每头注意力门控 + llama3 风格 partial RoPE。[[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14759)

- **#14906/#14905/#14907** KV pool 滑窗尺寸截断三连修 — 修复 `sliding_window >= max_seq_len` 时 KV cache pool 分组出错（`KV resources not uniform`）的三个同类 bug，分别影响 AutoDeploy 层和 KVCacheManager 层；以 Gemma-3-1b-it 和 Ministral-8B 为复现案例。[[#14906]](https://github.com/NVIDIA/TensorRT-LLM/pull/14906) [[#14905]](https://github.com/NVIDIA/TensorRT-LLM/pull/14905) [[#14907]](https://github.com/NVIDIA/TensorRT-LLM/pull/14907)

- **#14687** Skip Softmax Attention 接口重构 — 将 Skip Softmax 稀疏 attention 的配置解耦为 LLM 和视觉生成两条路径；提取 `SkipSoftmaxKernelParams`，改为公式驱动阈值校准（`numexpr` 公式 + `config.json`），将 `AttentionSparseArgs` 重命名以区分 RocketKV/DSA 预测与 Skip Softmax。[[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14687)

- **#14891** DSA atom-split 路径 MTP draft next_n=1 guard — Dynamic Sparse Attention DSL FP4/FP8 atom-split reshape 假设 `next_n == factor*atom`，MTPEagle 在 step 0 之后将 next_n 收缩为 1 导致 crash；新增显式守卫退回标准路径。[[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14891)

- **#14057** AutoDeploy 基础 disagg 支持 — 在 AutoDeploy 后端为 MHA 和 MLA 模型接入 disaggregated serving（prefill/decode 分离）；要求所有 KV cache 由 KvCacheManager 管理，含 chunked prefill 交互和 overlap 调度验证。[[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14057)

---

## Blogs & 长文

今日（2026-06-03/04）三家官方博客无新文章发布。以下为近期最相关参考：

- **GTA: Grouped-head latenT Attention**（arXiv 2506.17286）— 将 GQA 的分组头共享与 MLA 的潜变量压缩结合，理论上同时降低 KV cache 大小和计算量；目标框架包括 vLLM 和 SGLang。[[link]](https://arxiv.org/abs/2506.17286)

---

## 横向观察

三个框架今日均在 **MLA / DeepSeek V4 attention** 上密集推进：vLLM 同时有稀疏 MLA 解码内核（#43827）、C128 compressor 优化（#44230）和 FlashMLA 元数据 bug fix（#44253）处于活跃状态；SGLang 合并了 `flash_mla_sparse_fwd`（#25418）和 AMD 侧的 MLA 融合内核（#26894）；TRT-LLM 则通过 StepFun Step-3.7 onboarding 和 T5 cross-attention 支持不断扩展 attention 类型覆盖。此外，SGLang 和 vLLM 都出现了 **Gemma4 KV 共享 + 投机解码** 的同类 PR，暗示社区正在摸索 KV sharing 在 spec decode 中的标准化接入模式。
