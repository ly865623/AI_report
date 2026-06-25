# Attention Daily — 2026-06-25

## TL;DR

- **vLLM** 一日之内合并三项 KV/Attention 重磅特性：Hopper 平台 `FLASH_ATTN_MLA_SPARSE` sparse MLA 后端 ([#46189](https://github.com/vllm-project/vllm/commit/dc0d318177e1086d483bff12ad71f1d3b5b980e7))、MLA 解码路径 FP8 KV cache + DCP ([#44044](https://github.com/vllm-project/vllm/commit/49f2104c53c910033aae05524af120e7c39c5c48))、Triton INT4 per-token-head KV cache 量化 ([#40835](https://github.com/vllm-project/vllm/commit/70749fdcca7da31be7206101e6f6fc77de9e6839))，单日 KV 压缩密度前所未有。
- **SGLang** 在 AMD gfx950（MI300X）合并 FP8 sparse-MLA 预填充 Triton kernel ([#28975](https://github.com/sgl-project/sglang/commit/7454735be980eb5050195c795972330c88e7f000))，并修复 Intel XPU Triton MLA attention ([#28646](https://github.com/sgl-project/sglang/commit/5338e4448300c5bf131f77a9308b0d0757e8ce84))；多硬件 sparse-MLA 覆盖加速。
- **TensorRT-LLM** 打通 Blackwell 平台 FlashInfer TRTLLM-Gen cross-attention ([#15429](https://github.com/NVIDIA/TensorRT-LLM/commit/660aede9c4cc2bb88c69d6150dd687b863341275))，并在多模态编码器路径中新增 FlashInfer 无 KV cache 管理器 attention 的 CUDA graph 支持 ([#14829](https://github.com/NVIDIA/TensorRT-LLM/commit/1d4648c661bb51151c39eab383ac94f5ac2ff3bc))。
- **TensorRT-LLM** 同日有三条高价值 PR 处于活跃 review：DSv4 sparse MLA 后端 ([#15409](https://github.com/NVIDIA/TensorRT-LLM/pull/15409))、CuteDSL FP8/FP16 MLA decode 后端 ([#15138](https://github.com/NVIDIA/TensorRT-LLM/pull/15138))、GLM-5.2 cross-layer DSA indexer sharing ([#15574](https://github.com/NVIDIA/TensorRT-LLM/pull/15574))。
- **vLLM** 新 RFC 提案 KVarN ([#46613](https://github.com/vllm-project/vllm/issues/46613)) 主张免标定 sub-8-bit KV 量化；**三框架**均在 sparse MLA 多硬件（NVIDIA Hopper/Blackwell、AMD MI300X、Intel XPU）同步推进，形成罕见趋同。

---

## vLLM

### Merged PRs（2026-06-24 直推 main）

- **#46189** 新增 `FLASH_ATTN_MLA_SPARSE` 后端：为 Hopper（SM90）新增基于 FlashAttention 的 sparse MLA attention 后端，将稀疏 MLA 提升为生产级 backend。[[commit]](https://github.com/vllm-project/vllm/commit/dc0d318177e1086d483bff12ad71f1d3b5b980e7)

- **#44044** MLA 解码路径支持 FP8 KV cache + DCP：在 MLA decode 阶段集成 FP8 KV cache 量化与 Distributed Checkpoint (DCP)，两项特性此前无法并用。[[commit]](https://github.com/vllm-project/vllm/commit/49f2104c53c910033aae05524af120e7c39c5c48)

- **#40835** Triton INT4 per-token-head KV cache 量化：通过 Triton kernel 实现 INT4 细粒度 per-token-head KV 量化，在不依赖 FlashInfer 量化扩展的情况下约 4× 压缩 KV 内存。[[commit]](https://github.com/vllm-project/vllm/commit/70749fdcca7da31be7206101e6f6fc77de9e6839)

- **#46252** HMA KV cache cross-layer 门控修复：修正 Heterogeneous Memory Architecture packed KV cache 在 cross-layer 配置下错误触发的逻辑，防止 KV Offload 场景下内存访问越界。[[commit]](https://github.com/vllm-project/vllm/commit/e7df23228895c32982856051aeb50a89acb5d8c8)

- **#46412** Mooncake KV cache 范围优化：优化外部 KV cache 后端 Mooncake 的范围检查逻辑，避免冗余写入，减少 KV 传输开销。[[commit]](https://github.com/vllm-project/vllm/commit/d20dbf921b9074c68cd36181cbd961fb46c62caf)

### Open PRs 值得关注

- **#46178** `FLASHMLA_SPARSE` 后端全面支持 DCP（已在 16×H100 1M 上下文验证），含 per-rank 稀疏 indexer 元数据重映射。[[PR]](https://github.com/vllm-project/vllm/pull/46178)
- **#45426** FlashMLA sparse FP8 混合批次 + MTP 完整 cudagraph 支持，针对 DeepSeek-V3.2/GLM-5.x。[[PR]](https://github.com/vllm-project/vllm/pull/45426)
- **#46570** [Draft] MRV2 虚拟批次 PCP（Prefill Context Parallelism）for MLA，简化 PCP+DCP 组合路径。[[PR]](https://github.com/vllm-project/vllm/pull/46570)
- **#43232** FlashInfer TRTLLM/XQA paged-decode 在 Hopper（SM90）生效：decode 使用 XQA kernel，prefill 保持原 FlashInfer 路径。[[PR]](https://github.com/vllm-project/vllm/pull/43232)

### Issues 值得关注

- **#46613** [RFC] KVarN：免标定、方差归一化的 sub-8-bit KV cache 量化方案（今日新开），声称内存更省且无需离线校准。[[issue]](https://github.com/vllm-project/vllm/issues/46613)
- **#46581** [Bug] `test_mla_rope_kvcache_cat_fusion` 在 FlashAttnMLA + FP8 KV cache 组合下抛出 `NotImplementedError`，MLA+FP8 路径存在缺口。[[issue]](https://github.com/vllm-project/vllm/issues/46581)
- **#37754** [Bug] FlashInfer + MTP 在 DGX Spark（SM121）GQA=16 模型上崩溃（非法内存访问），SM121 支持仍有缺口。[[issue]](https://github.com/vllm-project/vllm/issues/37754)

---

## SGLang

### Commits 直推 main（2026-06-24）

- **#28975** [AMD] FP8 sparse-MLA 预填充 kernel（gfx950）：为 AMD MI300X 新增可选 Triton FP8 Q8KV8 sparse-MLA prefill kernel，用于 GLM-5 类模型；在窗口边缘合并（UTC 01:04:07，窗口起点 01:04:34，差 27 秒）。[[commit]](https://github.com/sgl-project/sglang/commit/7454735be980eb5050195c795972330c88e7f000)

- **#28144** 修复 TRTLLM MHA FP8 KV cache scale 处理：修复 TRTLLM MHA 后端 FP8 KV cache scale 参数传递错误。[[commit]](https://github.com/sgl-project/sglang/commit/4992f7a108b3d6f38b43be139ff54f590f260b32)

- **#28646** [Intel XPU] 修复 Triton MLA attention：通过将 `max_kv_splits` 限制为 8（默认值）解决 Intel XPU 上 MLA attention 的 Triton kernel 错误。[[commit]](https://github.com/sgl-project/sglang/commit/5338e4448300c5bf131f77a9308b0d0757e8ce84)

- **#29077** [性能] 简化 TRT-LLM MLA backend draft extend 的 CUDA graph 元数据：减少 speculative decoding 扩展路径中 `_apply_cuda_graph_metadata` 的冗余逻辑，降低延迟。[[commit]](https://github.com/sgl-project/sglang/commit/e26bceb81e0744060434a6986d68b727aa8aa237)

### Open PRs 值得关注

- **#29218** DFlash 支持 cuteDSL/trtllm_mla verify on Kimi-K2.5-NVFP4（8×B200），修复 HybridAttnBackend AttributeError 和 draft KV pool 解耦问题。[[PR]](https://github.com/sgl-project/sglang/pull/29218)
- **#29209** [AMD] MLA FP8 latent-cache write 融合（aiter）：在 ROCm 上将三个 MLA FP8 KV-cache 写 kernel 融合为一次 aiter 调用，降低 decode 路径 kernel 启动开销。[[PR]](https://github.com/sgl-project/sglang/pull/29209)
- **#29161** 修复 DSA MLA CP KV gather（fp8 + trtllm prefill + PD mode）：修复上下文并行 + FP8 KV cache + TRT-LLM prefill 组合在 PD 分离模式下的 shape mismatch 崩溃。[[PR]](https://github.com/sgl-project/sglang/pull/29161)
- **#27455** [SM120] FlashInfer sparse MLA decode for DSv4-Flash：在 RTX PRO 6000（SM120）上集成 FlashInfer SM120 稀疏 MLA decode kernel，TPOT 提升 2.2–3.7×。[[PR]](https://github.com/sgl-project/sglang/pull/27455)

### Issues 值得关注

- **#29073** [已关闭] FlashInfer AllReduce Fusion 在 B200 8×GPU 上 hangs：SM10X 架构自动启用的 FlashInfer AllReduce Fusion 导致 `symmetric_memory.rendezvous` 死锁，已修复关闭。[[issue]](https://github.com/sgl-project/sglang/issues/29073)
- **#28771** EAGLE accept_length 随时间劣化（HiCache + Mooncake RDMA + DSA）：GLM-5.1-FP8 在 EAGLE + 分层 KV cache 场景下 accept_length 无错误静默下降，疑为 KV 状态污染。[[issue]](https://github.com/sgl-project/sglang/issues/28771)
- **#29039** [AMD] EP8 + DP attention + FP8 KV cache CUDA graph capture 崩溃：组合配置下 NCCL all_gather 遇到 `Unsupported dtype torch.float8_e4m3fn`。[[issue]](https://github.com/sgl-project/sglang/issues/29039)

---

## TensorRT-LLM

### Commits 直推 main（2026-06-24）

- **#15429** [Blackwell] FlashInfer TRTLLM-Gen cross-attention：为 Blackwell 平台的 FlashInfer TRTLLM-Gen kernel 新增 cross-attention 支持，补全多模态（视觉编码器 → 解码器）attention 路径。[[commit]](https://github.com/NVIDIA/TensorRT-LLM/commit/660aede9c4cc2bb88c69d6150dd687b863341275)

- **#14829** 多模态编码器 CUDA graph + FlashInfer KV-cache-less attention：为多模态编码器引入 CUDA graph 支持，并为 FlashInfer backend 新增无 KV cache 管理器的 attention CUDA graph 路径，减少视觉密集型请求延迟。[[commit]](https://github.com/NVIDIA/TensorRT-LLM/commit/1d4648c661bb51151c39eab383ac94f5ac2ff3bc)

### Open PRs 值得关注

- **#15409** DSv4 sparse MLA attention 后端（draft）：DeepSeek-V4 sparse MLA 后端实现，含后端类、包导出及 sparse-attention 重构，分 PR 系列第 N 个。[[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/15409)
- **#15138** CuteDSL FP8/FP16 MLA decode 后端（draft）：在 SM100/103 上路由 MLA decode-only 批次至 Blackwell CuTe DSL kernel，其他路径回退 TrtllmAttention。[[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/15138)
- **#15574** DSA cross-layer indexer top-k sharing（GLM-5.2）：让 `shared` 层复用上层 `full` 层的 top-k indices，支持 GLM-5.2 无 indexer 权重层的 sparse attention。[[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/15574)
- **#15588** 修复 SWA KV cache 分配死锁：在滑动窗口 attention KV 分配时预留最坏情况 slot 数，防止单请求死锁。[[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/15588)
- **#15578** 修复 `enable_chunked_prefill` 运行时同步：FLASHINFER_STAR_ATTENTION 或 MLA 不支持 SM 的 fallback 路径禁用 chunked prefill 后，`llm_args.enable_chunked_prefill` 未同步更新，导致 `max_num_tokens` guard 被绕过。[[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/15578)
- **#15536** 新增 PyTorch attention 后端测试套件（311 cases）：覆盖 GQA/MHA/MQA、MLA、sliding-window、RoPE 变体、FP8 KV、CUDA graph，在 H200 和 B200 上验证。[[PR]](https://github.com/NVIDIA/TensorRT-LLM/pull/15536)

### Issues 值得关注

- **#15565** [Open] AutoDeploy SSM replay kernel 在 Blackwell CUDA graph capture 崩溃：Nemotron-Super MTP 使用的 FlashInfer SSM replay kernel（`flashinfer_cached_ssm`）在 bf16/nvfp4 下 CUDA graph capture 时非法内存访问，已临时关闭 `ssm_replay` 优化作为 workaround。[[issue]](https://github.com/NVIDIA/TensorRT-LLM/issues/15565)
- **#14575** [Open] sm_121a/GB10 MTP 路径三重故障：GB10 Grace-Blackwell 上开启 MTP + chunked prefill 时顺序触发 CUTLASS GEMM 初始化失败 → SMEM 不足 → Triton PTX `.rs` 特性 PTXAS 拒绝，MTP 在该硬件完全不可用。[[issue]](https://github.com/NVIDIA/TensorRT-LLM/issues/14575)

---

## Blogs & 长文

过去 24 小时内三个团队均无新发技术长文或博客。最近相关文章为：
- [vLLM Triton Attention Backend Deep Dive](https://blog.vllm.ai/2026/03/04/vllm-triton-backend-deep-dive.html)（2026-03-04，vLLM 团队 + IBM Research + Red Hat + AMD 合著，Triton attention 后端详解）
- [Tuning Flash Attention for Peak Performance in NVIDIA CUDA Tile](https://developer.nvidia.com/blog/tuning-flash-attention-for-peak-performance-in-nvidia-cuda-tile/)（2026-03，NVIDIA，FlashAttention Blackwell 调优）

---

## 横向观察

今日三框架在 **sparse MLA 多硬件化** 上趋同程度罕见：vLLM 合并 Hopper `FLASH_ATTN_MLA_SPARSE` backend，SGLang 合并 AMD gfx950 FP8 sparse-MLA kernel，TensorRT-LLM 有 DSv4 sparse MLA backend PR 活跃 review；同日 SGLang 还修复了 Intel XPU 的 MLA attention。这意味着 sparse MLA 正从「DeepSeek 专供 + 单 GPU 厂商」走向「跨框架 × 跨硬件」生产化。

**KV cache 量化**是另一个共振方向：vLLM 同日合并 FP8（MLA decode）和 INT4（per-token-head Triton）两条量化路径，并有 KVarN（sub-8-bit，免标定）RFC 新开；SGLang 修复了 TRTLLM MHA FP8 KV scale bug；TensorRT-LLM 则有 KV block offset data-race fix (#15546/15607) 和 SWA KV 死锁修复 (#15588) 同步进行。KV 压缩正在从「能用」向「稳定 + 精细」演进。
