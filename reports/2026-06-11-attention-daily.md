# Attention Daily — 2026-06-11

## TL;DR
- vLLM 合并 MLA chunked-prefill 关键性能修复：`ChunkedContextMetadata` 张量从 pageable 改为 pinned memory，H2D 拷贝现真正非阻塞，每调度步 MLA 开销显著降低 [#45074](https://github.com/vllm-project/vllm/pull/45074)
- vLLM 发现 CUDA-graph 内存估算器严重低估 KV cache 可用空间（B200/NVFP4 场景下从 769K token 压至 245K，3.1× 缺口），已有 PR 默认禁用该估算器 [#45197](https://github.com/vllm-project/vllm/pull/45197)
- SGLang 修复 AMD MI350 上 MLA 对应的 piecewise CUDA graph 支持，DeepSeek R1 MXFP4 在 ROCm 上恢复正常运行 [#27811](https://github.com/sgl-project/sglang/pull/27811)
- TensorRT-LLM 全面推进 DeepSeek-V4 sparse-MLA 技术栈：AutoDeploy Flash 路径、KV-cache 压缩管理器框架、disagg KV 传输 bug 修复同日并行活跃 [#15019](https://github.com/NVIDIA/TensorRT-LLM/pull/15019) / [#15106](https://github.com/NVIDIA/TensorRT-LLM/pull/15106)
- TensorRT-LLM 正式关闭陈年 Bug #12502（SM90/H100 上 MLA chunked-prefill 输出结果错误），新合并的回归测试 PR 完成覆盖 [#13904](https://github.com/NVIDIA/TensorRT-LLM/pull/13904)

---

## vLLM

### Merged PRs
- **#45074** [[Perf][Attention] MLA chunked-prefill H2D 真正异步化](https://github.com/vllm-project/vllm/pull/45074) — `MLACommonMetadataBuilder.build()` 中 `chunk_starts`、`token_to_seq_tensor_cpu` 两个张量原来分配在 pageable 内存，使 `non_blocking=True` H2D 拷贝实为同步阻塞；改为 pinned memory 后每调度步 MLA prefill 元数据传输可与 GPU 计算流真正重叠。
- **#42978** [[ROCm][MLA] FP8 prefill workspace 须在 lock 前预申请](https://github.com/vllm-project/vllm/pull/42978) — 修复 ROCm AITER dense-MLA FP8 prefill crash：`mla_prefill_ps_asm_fwd` 的 per-call scratch workspace 在 `lock_workspace()` 运行后才首次请求导致竞争；修复：在元数据 buffer 初始化时即预申请最大 FP8 scratch shape。

### Open PRs / Issues 值得关注
- **#45189** [[MLA] FlashInfer MLA backend 启用 Decode Context Parallelism](https://github.com/vllm-project/vllm/pull/45189) — 返回 decode softmax LSE，使 `FLASHINFER_MLA` backend 支持 DCP；在 GB200（SM100）上完成 DeepSeek-V2-Lite 与 DeepSeek-R1 NVFP4 验证。
- **#45197** [[Bugfix] 默认禁用 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS](https://github.com/vllm-project/vllm/pull/45197) — CUDA-graph 内存估算器的线性外推假设每个 graph 独立占用内存（无视 mempool 复用），在 B200/Minimax M2.5 NVFP4 配置下将 KV cache 从 769,888 token 压缩至 245,840 token（3.1× 损失），默认关闭可彻底规避。
- **#45181** [[Spec Decode] DFlash 支持混合 KV page size](https://github.com/vllm-project/vllm/pull/45181) — target 与 draft 模型 KV page size 不同时，为 DFlash spec-decode 补齐 padding fallback 及 FlashAttention 风格 layout 的 reshape 处理。
- **#44698** [[Spec][PP] MTP spec-decode 支持 PP>1](https://github.com/vllm-project/vllm/pull/44698) — 修复 MTP speculative decoding 在 PP>1 下 token 计数不跨 rank 传播导致的崩溃，FP8 KV cache 下验证 MiMo 和 Qwen3.5-27B 达到 1.68–1.89× 加速。
- **#44774** [[KV Connector] Mooncake store prefix-cache 保留精确化](https://github.com/vllm-project/vllm/pull/44774) — 重构 Mooncake KV store 的 `store_mask`，精确写入本地 prefix cache 可命中的 block，正确处理 sparse-attention 分组（此前依赖 dummy-hash 近似）。
- **#45198** [[Bug] `_zero_kv_blocks_kernel` Triton JIT 在 TP=2 下卡死](https://github.com/vllm-project/vllm/issues/45198) — KV block 清零 kernel JIT 编译阶段 TP=2 时卡死，暂无修复 PR，值得关注。

### Commits 直推 main
- `af65e08` [多层 KV cache 卸载异步批量 lookup (#44193)](https://github.com/vllm-project/vllm/commit/af65e08fc5e42a909e66be34ff9f35e5307fc6ab) — 为多层 KV cache 卸载增加异步批量 lookup 接口，减少 CPU-GPU 同步点。

---

## SGLang

### Merged PRs
- **#27811** [[AMD] 恢复 AMD MI350 piecewise CUDA graph 对 MLA 的支持](https://github.com/sgl-project/sglang/pull/27811) — #23906 重构 CUDA-graph runner 时丢失 AMD 特定 PCG 变更；此 PR 恢复 MLA attention 层的 `_pcg_mha_companion`（修正 `v_head_dim` vs `kv_lora_rank` 混用）及 AMD `unified_attention_with_output` 的 zero-padding，DeepSeek R1 MXFP4 在 MI350 恢复正常。
- **#27108** [[HiCache] 修复 UnifiedRadixCache write-back/eviction crash](https://github.com/sgl-project/sglang/pull/27108) — 修复两个 HiCache 崩溃路径：host page 分配失败后 eviction 仍继续推进；以及 write-back 路径中的竞争条件。
- **#26670** [[HiCache] L3 文件存储后端新增 LRU eviction](https://github.com/sgl-project/sglang/pull/26670) — `--hicache-storage-backend file` 模式下 KV 页无限累积于磁盘；新增 size-bounded LRU eviction，支持磁盘用量上限或保留空闲空间，避免共享文件系统爆满。
- **#27312** [[CP] prefill context parallel 参数规范化（第 1/N 步）](https://github.com/sgl-project/sglang/pull/27312) — 新增 `--enable-prefill-cp` / `--cp-strategy {zigzag,interleave}` 规范 flag，废弃旧散落参数，为 context-parallel 多 PR 重构路线图奠基（tracker: [#27252](https://github.com/sgl-project/sglang/issues/27252)）。

### Open PRs / Issues 值得关注
- **#27705** [融合 DSA（V3.2 / GLM-5.x）MLA Q/K 路径为单 kernel](https://github.com/sgl-project/sglang/pull/27705) — 将 DeepSeek-A MLA 的 key 投影 + head-gate 合并为一个 matmul，Q 路径（RoPE / Hadamard / FP8 量化 / head-gate scaling）合并为一个 kernel，减少 decode 步 kernel 启动数。
- **#27770** [[P/D disagg] SWA hybrid 模型的 decode 侧 radix cache](https://github.com/sgl-project/sglang/pull/27770) — 在 P/D 分离场景下为滑动窗口注意力（SWA）hybrid 模型（如 gpt-oss）增加 decode 侧 prefix cache，复用全注意力 KV 并只从 prefill 节点拉取增量，受 `SGLANG_ENABLE_UNIFIED_RADIX_TREE` 环境变量控制。
- **#27737** [FlashInfer SWA KV pool 修复（DFlash + Gemma 4）](https://github.com/sgl-project/sglang/pull/27737) — 修复 FlashInfer SWA KV index 翻译逻辑：allocator-type 判断可能漏判 `BaseSWAKVPool` 实例，在 Gemma 4 + DFlash 场景导致 KV 索引错误、accept length 持续下降。
- **#27652** [[RFC] ParisKV2 sparse attention 集成提案](https://github.com/sgl-project/sglang/issues/27652) — 外部团队提议将 ParisKV2（CPU pinned offload + 高召回稀疏检索注意力）集成 SGLang，声称单 GPU 支持 130K+ decode 上下文。

### Commits 直推 main
- `8c6bbe0` [[deepseek] 启用 DP attention + TBO + shared experts fusion (#27510)](https://github.com/sgl-project/sglang/commit/8c6bbe065878ffbd39327bc407df3ccb42e961cb) — 将数据并行 attention、tensor-parallel broadcast overlap 与 shared expert fusion 三路合并为单次前向。
- `f2bcdb0` [[AMD] DeepSeek-V4 统一 KV attention 后端 (#27380)](https://github.com/sgl-project/sglang/commit/f2bcdb05086a9e982fc4891e7eeb333da1967f70) — 为 DeepSeek-V4 在 AMD ROCm 上增加 unified KV attention backend。

---

## TensorRT-LLM

### Merged PRs
- **#13904** [MLA chunked-prefill SM dispatch 回归测试（关闭 Bug #12502）](https://github.com/NVIDIA/TensorRT-LLM/pull/13904) — 补充回归测试：SM90 确认走 cached-KV MLA fallback，SM≥100 gate 正常，正式关闭已有一年的 SM90 MLA chunked-prefill 结果错误 Bug [#12502](https://github.com/NVIDIA/TensorRT-LLM/issues/12502)。
- **#14794** [修复 attention backend `torch.compile` 引发的 inductor 线程泄漏](https://github.com/NVIDIA/TensorRT-LLM/pull/14794) — TRT-LLM attention backend `_concat_qkv` 无条件触发 `@torch.compile` 导致 inductor 子进程泄漏；修复：在清理路径调用 `shutdown_compile_workers()`。
- **#15065** [修复 paged KV-cache MAX_UTILIZATION token budget 计算](https://github.com/NVIDIA/TensorRT-LLM/pull/15065) — 调度器在计算 MAX_UTILIZATION token budget 时未统计所有可复用 block，导致 token 分配不足；此 PR 补全计数逻辑。

### Open PRs / Issues 值得关注
- **#15204** [FMHA 后端多库支持重构](https://github.com/NVIDIA/TensorRT-LLM/pull/15204) — 引入 `Fmha` 接口抽象与 `PhasedFmha` helper，将 PyTorch attention FMHA 重构为可插拔多库架构，为后续并存多个 FMHA 实现奠基。
- **#14751** [DeepSeek-V4 完整支持（sparse-MLA 全栈）](https://github.com/NVIDIA/TensorRT-LLM/pull/14751) — PyTorch backend 全栈支持 DeepSeek-V4：sparse-MLA attention kernel、compressor/indexer kernel、sparse KV-cache 管理、QK-norm fused op，大型 PR 仍在 review 中。
- **#15106** [KV-cache 压缩管理器框架](https://github.com/NVIDIA/TensorRT-LLM/pull/15106) — 新增独立 `BaseResourceManager`-based KV-cache 压缩层，稀疏注意力和 KV 存储方法通过小 hook 面接入，无需改动 PyExecutor 核心。
- **#14970** [新增 PyTorch reset_prefix_cache API](https://github.com/NVIDIA/TensorRT-LLM/pull/14970) — 增加 `reset_prefix_cache` Python API + HTTP endpoint（对齐 vLLM/SGLang 接口语义），便于基准测试时清空 KV cache 状态。
- **#15181** [修复 disagg KV 传输状态轮询可能永久阻塞](https://github.com/NVIDIA/TensorRT-LLM/pull/15181) — 关键 Bug：PyExecutor 循环可能卡在 C++ transceiver 等待 KV transfer future，导致已超时请求永远无法被标记为超时、推理进程挂起。
- **#14947** [实验性：DSv4 sparse MLA epilogue 融合 RopeQuant（WIP）](https://github.com/NVIDIA/TensorRT-LLM/pull/14947) — 将 DSv4 sparse MLA attention epilogue 与逆 RoPE + FP8 量化融合为单 kernel，消除独立 RopeQuant 算子，标注 Do Not Merge。

### Commits 直推 main
- `3b46728` [修复 run_mla_generation workspace 潜在非法内存访问 (#15173)](https://github.com/NVIDIA/TensorRT-LLM/commit/3b4672876fb3ad0174b0617135de03358e043739) — MLA 生成阶段 workspace 未清零，导致潜在非法内存访问。
- `03ed843` [KV cache 事件管道中保留 cache_salt (#13051)](https://github.com/NVIDIA/TensorRT-LLM/commit/03ed843cd76420985329d5689deef5fb6c928b1d) — 修复 `cache_salt` 字符串在 KV cache 事件流中被丢弃的问题。

---

## Blogs & 长文
- [SGLang + Miles Day-0 支持 NVIDIA Nemotron 3 Ultra](https://www.lmsys.org/blog/2026-06-04-nvidia-run-nemotron-3-ultra/)（2026-06-04）— 为 Nemotron 3 Ultra 混合注意力架构提供 day-0 支持，聚焦长上下文 agentic 推理场景。
- [The State of FP8 KV-Cache and Attention Quantization in vLLM](https://vllm.ai/blog/2026-04-22-fp8-kvcache)（2026-04-22）— vLLM 团队总结 FP8 KV cache 量化现状，涵盖 FlashAttention online softmax rescaling 与精度权衡。
- [Accelerating Long-Context Inference with Skip Softmax in TensorRT-LLM](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)（2026-03-16）— TRT-LLM Skip Softmax 稀疏注意力 kernel 在长上下文下实现最高 1.4× TTFT/TPOT 提升，无需重新训练。

---

## 横向观察
今日三个框架在 **MLA / DeepSeek 系列** 方向高度协同：vLLM 修复 MLA H2D 异步性能并推进 FlashInfer MLA 的 Decode Context Parallelism；SGLang 修复 AMD MLA CUDA graph 支持并融合 DSA MLA kernel；TensorRT-LLM 则在全面建设 DeepSeek-V4 sparse-MLA 全栈（含 kernel epilogue 融合 WIP）。三家也同步推进 **KV cache 卸载 / 压缩基础设施**：vLLM 的多层异步 lookup、SGLang 的 HiCache LRU eviction、TRT-LLM 的压缩管理器框架，方向一致但各自独立演进。值得特别关注的是，`reset_prefix_cache` 这一运维接口正在三个框架中趋于统一（TRT-LLM #14970 对齐 vLLM/SGLang 语义），有望成为跨框架基准测试的标准 API。
