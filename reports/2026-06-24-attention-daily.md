# Attention Daily — 2026-06-24

## TL;DR

- **[SGLang]** AMD 今日连 merge 三个重要 PR：Triton FP8 sparse-MLA prefill kernel 落地 MI350X（gfx950），TTFT ↓13-14%；DeepSeek-V4 FP8 KV dtype 修复（gfx942 e4m3fnuz）；Qwen3.5 decode context parallel 正式上线。([#28975](https://github.com/sgl-project/sglang/pull/28975), [#28455](https://github.com/sgl-project/sglang/pull/28455), [#25090](https://github.com/sgl-project/sglang/pull/25090))
- **[vLLM]** KV cache 布局重构 PR（#44455）已进入 ready 状态：将 K/V 从 `(num_blocks, 2, block_size, heads, head_size)` 重排为 `(num_blocks, heads, block_size, 2*head_size)`，FlashInfer/FlashAttention/Triton/ROCm/Intel 所有后端同步更新。([#44455](https://github.com/vllm-project/vllm/pull/44455))
- **[vLLM]** 新增 UCCL P2P RDMA KV connector 用于分离式 prefill，旁路 NIXL 抽象层，经 H200 + ConnectX-7 验证延迟更低。([#46498](https://github.com/vllm-project/vllm/pull/46498))
- **[TRT-LLM]** DSA 稀疏注意力 IndexCache 跨层复用 Top-K 索引（#15513）+ 分块 KV 传输 with early block release（#15519）两个重要 feature PR 开放审查。
- **[TRT-LLM]** 新增 FlashInfer TRTLLM-Gen cross-attention kernel 支持 Blackwell（SM100），取代原有 THOP fallback。([#15429](https://github.com/NVIDIA/TensorRT-LLM/pull/15429))

---

## vLLM

### Merged PRs

（今日窗口内无 attention 相关 PR 合并；最近一次大 merge 为昨日 #42235 FlashInfer CuteDSL NVFP4 GEMM backend，已记录于昨日报告。）

### Open PRs 值得关注

- **#44455** [2/N][KV-Cache Layout Refactor] 将 KV cache 内存布局从 2-split 格式重排为 `(num_blocks, num_kv_heads, block_size, 2*head_size)` 的 packed 格式，同步更新 FlashInfer、FlashAttention、Triton、ROCm 和 Intel GPU 五大后端，是近期最大规模结构性改动。([链接](https://github.com/vllm-project/vllm/pull/44455))
- **#46498** [KVConnector] 新增 UcclP2pConnector，通过 UCCL P2P RDMA 直连传输 KV cache，适用于 prefill/decode 分离（P/D disaggregation）场景，旁路 NIXL 降低开销，已在 H200 上验证。([链接](https://github.com/vllm-project/vllm/pull/46498))
- **#43232** [XQA decode kernels] 在 vLLM V1 的 FlashInfer 路径中启用 Hopper（SM90）XQA decode kernel（`trtllm_batch_decode_with_kv_cache`），要求 BF16/FP16 query + FP8 KV cache，prefill 继续走标准 FlashInfer 路径。([链接](https://github.com/vllm-project/vllm/pull/43232))
- **#46076** [Attention][DSA] 为 FLASHINFER_MLA_SPARSE 后端添加分布式 Context Parallel（DCP）支持，使 GLM 5.2 可同时启用 FP8 KV cache 与张量/解码上下文并行。([链接](https://github.com/vllm-project/vllm/pull/46076))
- **#46546** [ROCm] MiniMax-M3 稀疏注意力性能优化扩展至 gfx950（MI350X），精度与吞吐双验证。([链接](https://github.com/vllm-project/vllm/pull/46546))
- **#40835** [Feature] 基于 Triton 实现 INT4_PER_TOKEN_HEAD KV cache 量化，以每 token 每 head 粒度压缩 KV 显存，支持 FlashInfer/FlashAttention/Triton 三个后端。([链接](https://github.com/vllm-project/vllm/pull/40835))
- **#45829** TRITON_ATTN 后端支持 SM75–SM88（Turing/Ampere）GPU 上的 FP8 KV cache，通过 Triton inline ASM 实现 fp8e4m3 ↔ fp16/bf16 转换，填补老显卡硬件的空白。([链接](https://github.com/vllm-project/vllm/pull/45829))
- **#46202** [CPU] 为 Qwen3.5 混合线性注意力模型解除 AMX CPU 上 chunked prefill 和 prefix caching 的硬性禁用，同步修复 `_zero_block_ids` 非 full-attention block 处理逻辑。([链接](https://github.com/vllm-project/vllm/pull/46202))
- **#46532** [Core][DP] 修复数据并行模式下 chunked-prefill 过度节流问题：之前将 prefix cache 命中（`num_computed_tokens==0`）误判为新 prefill 而延迟处理，导致全缓存命中请求也被阻塞。([链接](https://github.com/vllm-project/vllm/pull/46532))
- **#46553** [Llama4] 将 chunked local attention 与混合 KV cache（HMA）组合的功能恢复为默认关闭：两者同时启用时在 AMD MI300X 上存在延迟回退。([链接](https://github.com/vllm-project/vllm/pull/46553))

### Commits 直推 main

（通过 MCP API 无法直接枚举外部仓库 commits，上述 merged PR 等效记录。）

---

## SGLang

### Merged PRs

- **#28975** [AMD][GLM5] 为 gfx950（MI350X）新增 opt-in Triton FP8 sparse-MLA prefill kernel：每 query 单独起 Triton flash kernel（2-warp，BLOCK_N=32），直接读取 `q_nope`/`q_rope` 避免冗余 concat，TTFT ↓13-14%，decode 继续使用 TileLang。通过 `SGLANG_DSA_TRITON_PREFILL=1` 启用。([链接](https://github.com/sgl-project/sglang/pull/28975))
- **#28455** [AMD][DeepSeek-V4] 修复 gfx942（MI300/MI325，CDNA3）上 Triton flashmla FP8 KV path：原 kernel 假设 gfx950 的 e4m3fn 格式，但 gfx942 使用 e4m3fnuz，修正 dtype 选择与指数偏置处理。([链接](https://github.com/sgl-project/sglang/pull/28455))
- **#25090** [AMD] Qwen3.5 GQA 模型在 Triton 后端支持 decode context parallel（DCP）：使用 zigzag KV 分片跨 DCP rank 分布，新增 `--decode-context-parallel-size`（别名 `--dcp-size`）服务参数。([链接](https://github.com/sgl-project/sglang/pull/25090))

### Open PRs 值得关注

- **#29074** [WIP] 用 Rust 重写 RadixCache 设备层（L1 only）：支持 FULL attention、SWA 和 Mamba，通过 `--radix-cache-backend rust_unified_tree` 启用，目标是消除 Python GIL 开销，降低 prefix cache 树操作延迟。([链接](https://github.com/sgl-project/sglang/pull/29074))
- **#29090** [Perf] 优化 `mla_kv_pack_quantize_fp8` 融合 kernel 的分发逻辑，修复 `_v1_flat_kernel` 路径中的无效计算（cat(k_nope, broadcast k_pe) + FP8 量化）。([链接](https://github.com/sgl-project/sglang/pull/29090))
- **#27616** 修复 chunked-prefill + overlap 调度下 `extend_input_len` 的双重语义冲突：在 overlap 调度中该字段被下一轮迭代提前覆写，导致部分请求 extend 长度计算错误。([链接](https://github.com/sgl-project/sglang/pull/27616))
- **#28614** [HiCache] 移除 host 内存池必须大于 device 池的硬性约束，支持 host ≤ device 的「buffer-only」prefix cache 模式。([链接](https://github.com/sgl-project/sglang/pull/28614))
- **#28068** [mem_cache] RadixCache evict 时不再触发 GPU device sync：将 `PagedTokenToKVPoolAllocator.free()` 中 `torch.unique`（CUDA 张量，会触发 `cudaStreamSynchronize`）改为 CPU 侧计算，消除 KV pool 驱逐路径的隐式同步。([链接](https://github.com/sgl-project/sglang/pull/28068))
- **#27563** [HiSparse] 修复 NIXL disaggregation 中 HiSparse decode KV buffer 位于 host DRAM 时的注册错误（被误标为 VRAM），影响使用 KV offload 的稀疏注意力模型。([链接](https://github.com/sgl-project/sglang/pull/27563))

---

## TensorRT-LLM

### Merged PRs

（今日窗口内无 attention 相关 PR 合并。）

### Open PRs 值得关注

- **#15513** [DSA] IndexCache：跨 decoder 层复用 DSA indexer Top-K 结果，避免每层重复运行 indexer，将此优化从 vLLM/SGLang 移植至 TRT-LLM，通过 config 开关启用。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15513))
- **#15519** [feat] 分块 KV cache 传输 with early block release：为 disaggregated serving 新增可配置 `chunk_size_blocks` 的 KV 传输，并支持 prefix block 提前释放以回收显存。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15519))
- **#15429** [feat] 在 Blackwell（SM100）和 Hopper（SM90）上通过 FlashInfer TRTLLM-Gen kernel 支持 cross-attention，替换原有 THOP fallback，支持可配置 KV cache dtype 和硬件兼容性检查。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15429))
- **#14810** [feat] DeepSeek-R1 低并发优化：MLA 投影使用多流并行（`q_b` 与 `kv_b` 重叠）；融合 `q_a + kv_a_with_mqa` 为 `dsv3_fused_a_gemm`；移除 MLA deinterleave load hook（trtllm-attn 已原生支持 interleaved 输入）。目标 B200x4 达到 120 tps（ISL1K/OSL1K）。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14810))
- **#15459** [DSA] 对超长序列自适应调整 indexer prefill chunk size（>512K tokens → 8K；[256K,512K] → 16K；<256K → 默认 32K），防止 `fp8_fp4_mqa_logits` 激活显存随压缩 KV 长度线性增长导致 OOM。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15459))
- **#15434** [fix] 将 SM121（Blackwell 变体）加入 MLA KV cache reuse 和 MLA chunked-prefill 白名单，修复过严的 SM 判断导致两个功能在该架构上被禁用的问题。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15434))
- **#15526** [feat] 新增 `enable_prefix_aware_scheduling` 配置开关，允许用户关闭 prefix-aware KV cache 调度（默认开启），为特定场景提供 opt-out 路径。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15526))
- **#15467** [fix] 修复 chunked prefill 在 FLASHINFER_STAR_ATTENTION 后端或 MLA 不支持的 SM 上静默降级后 `llm_args.enable_chunked_prefill` 未同步置 false，导致过大 prompt 绕过 per-request token 上限检查。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15467))

---

## Blogs & 长文

（过去 24 小时内未发现三个团队的新博客/长文发布；最近相关长文为 2026-04-10 LMSYS 的 [HiSparse](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/) 和 2026-04-25 的 [DeepSeek-V4 Day-0 支持](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)，不在本日窗口内。）

---

## 横向观察

三个框架今日均在同步推进 **DeepSeek Sparse Attention（DSA）/ MLA 的工程化落地**，但各自侧重不同：SGLang 以 AMD 硬件适配为突破口（Triton FP8 sparse-MLA prefill、gfx942 dtype 修复），TRT-LLM 在算法层面推进 DSA IndexCache 跨层复用和自适应 chunk size，vLLM 则聚焦多平台覆盖（ROCm gfx950 稀疏注意力、Intel XPU MLA 修复）。KV 传输基础设施也同步演进：vLLM 的 UCCL P2P connector、TRT-LLM 的分块 KV transfer with early release，都在为 P/D disaggregation 打磨更低延迟的 KV 搬运通道。
