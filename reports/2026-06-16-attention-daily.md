# Attention Daily — 2026-06-16

## TL;DR

- **vLLM 修复 DSV4 KV cache dtype 注册 bug**：明确 FlashMLA 不支持 `bfloat16`、FlashInfer 不支持 `fp8_ds_mla`，修复 #44699 引入的回归。([#44892](https://github.com/vllm-project/vllm/pull/44892))
- **SGLang 合并 FlashMLA head64 MLA decode 优化**：为 DeepSeek V4 decode 阶段将 q-heads 补齐至 64，匹配 FlashMLA head64 kernel 要求；同步合并 AMD Triton 稀疏 MLA decode refactor。([#27954](https://github.com/sgl-project/sglang/pull/27954), [#28265](https://github.com/sgl-project/sglang/pull/28265))
- **SGLang 修复 FlashAttention-3 + piecewise CUDA graph NaN 问题**：`fa_skip_kv_cache` 路径在 Hopper 上产生 NaN 嵌入向量，影响所有 FA3 生产部署。([#27343](https://github.com/sgl-project/sglang/pull/27343))
- **vLLM prefix cache 多处 bugfix 落地**：跨 attention group 的两阶段 KV 分配竞态、KV Offloading reset_cache、LRU 驱逐策略等同日合并。([#44409](https://github.com/vllm-project/vllm/pull/44409), [#44541](https://github.com/vllm-project/vllm/pull/44541))
- **TensorRT-LLM 修复 fp8 MLA KV reuse workspace OOB**：`attentionOp` 用 `max_num_token` 预分配 workspace 但实际使用 `total_kv_len`，高负载下触发越界。([#14852](https://github.com/NVIDIA/TensorRT-LLM/pull/14852))

---

## vLLM

### Merged PRs

- **#44892** 修复 DeepSeek V4 KV cache dtype 验证：FlashMLA 不接受 `bfloat16`，FlashInfer 不接受 `fp8_ds_mla`，修复 #44699 引入的支持矩阵回归。([链接](https://github.com/vllm-project/vllm/pull/44892))
- **#44541** 为 `TieringOffloadingManager` 实现 `reset_cache`，使 KV tiered offloading 支持请求结束后的缓存重置。([链接](https://github.com/vllm-project/vllm/pull/44541))
- **#44409** 修复跨 attention group prefix cache 命中的两阶段 KV 分配竞态，避免 block 命中计数与实际分配不一致导致的错位（supersedes #33775）。([链接](https://github.com/vllm-project/vllm/pull/44409))
- **#43914** 清理 Triton KV cache dtype 冗余断言，明确将 fp8 架构支持下界收紧到 sm89+。([链接](https://github.com/vllm-project/vllm/pull/43914))
- **#45564** 修复 V1 model-runner 中 V2 attention group 按 `num_heads_q` 拆分的逻辑错误。([链接](https://github.com/vllm-project/vllm/pull/45564))
- **#45391** 重构 CPU attention 前端接口，整理 dispatch 路径（Intel 贡献）。([链接](https://github.com/vllm-project/vllm/pull/45391))
- **#45086** 修复 CPU 路径 KV cache 大小计算未遵守容器 cgroup 内存限制，容器化部署下可能超出可用内存。([链接](https://github.com/vllm-project/vllm/pull/45086))
- **#45606** 修复 NIXL EP 接收路径：NVFP4 量化跳过逻辑应基于 MoE quant dtype 而非 `--moe-backend` 标志，对齐 DeepEP low-latency 行为。([链接](https://github.com/vllm-project/vllm/pull/45606))

### Open PRs 值得关注

- **#44389** 新增 Triton 软件 NVFP4 KV cache 支持（`--kv-cache-dtype nvfp4`）：通过 E2M1+E4M3 block scale 格式实现约 3× KV 容量压缩，针对 Hopper+ GPU 上的 Qwen3.6 等模型。([链接](https://github.com/vllm-project/vllm/pull/44389))
- **#45444** [Mooncake] 对 SWA blocks 跳过 KV lookup，减少 DeepSeek V4 TP4/GB300 上 Mooncake KV offload 的无效查询开销。([链接](https://github.com/vllm-project/vllm/pull/45444))
- **#45340** 修复 NIXL/Mooncake KV connector 在 PD disaggregation + DCP/PCP 下的 block 计数，正确按 CP degree 缩放 token-to-block 映射。([链接](https://github.com/vllm-project/vllm/pull/45340))
- **#43468** [KV Offloading] OffloadingConnector 新增 self-describing KV events，携带 `token_ids`/`block_size`/`parent_hash`，方便外部系统索引 offloaded KV block。([链接](https://github.com/vllm-project/vllm/pull/43468))
- **#42656** 修复 prefix cache LRU 驱逐策略：将未哈希的 partial block 排除在驱逐候选池之外，防止有效 cache block 被过早驱逐。([链接](https://github.com/vllm-project/vllm/pull/42656))
- **#41834** 为 DeepSeek V4 Flash（FlashMLA）适配 SM120/SM121 Blackwell 消费级 GPU（RTX 5090、GB10、DGX Spark），引入 SM12x fallback tuning 栈。([链接](https://github.com/vllm-project/vllm/pull/41834))

### Open Issues 值得关注

- **#45704** `SimpleCPUOffloadConnector` 在 GPU→CPU KV block 存储前缺少 `wait_stream` 屏障，prefix cache 命中时回放过期 KV 数据，混合 SWA+full-attention 模型下产生静默乱码输出。([链接](https://github.com/vllm-project/vllm/issues/45704))
- **#45741** Blackwell（B300/GB300）上 NVFP4 decode 吞吐崩溃 87-93%：`create_fp4_scale_tensor` 将 `torch.zeros` 改为 `torch.empty` 导致 swizzled scale buffer 未初始化，KV cache 量化 dequant 结果错误。([链接](https://github.com/vllm-project/vllm/issues/45741))
- **#45734** Qwen3.5 等混合 attention 模型上 `ExampleHiddenStatesConnector` 返回 NaN：slot mapping 从未被填入真实 block ID，所有 token 写入 slot 0。([链接](https://github.com/vllm-project/vllm/issues/45734))

### Commits 直推 main

（上述所有 merged 记录均经 PR review 合并，无绕过 PR 的直推 commit。）

---

## SGLang

### Merged PRs

- **#27954** 为 DeepSeek V4 MLA decode 将 q-heads 补齐至 64（而非完整 `n_heads`），匹配 FlashMLA head64 kernel 的输入规格，修复 decode 计算偏差。([链接](https://github.com/sgl-project/sglang/pull/27954))
- **#27343** 修复 FlashAttention-3 在 piecewise CUDA graph 下 `fa_skip_kv_cache` 路径产生 NaN 嵌入向量的 bug，Hopper 上所有使用 FA3 的生产部署均受影响。([链接](https://github.com/sgl-project/sglang/pull/27343))
- **#28241** [Spec v2] TRT-LLM MHA draft extend 路由改走 decode kernel 路径，移除临时 env guard `SGLANG_TRTLLM_MHA_DRAFT_EXTEND_V2_DECODE`，修复 speculative decoding 下的内存越界崩溃（对应 issue #24863）。([链接](https://github.com/sgl-project/sglang/pull/28241))
- **#28265** [AMD] 重构 DeepSeek V4 Triton 后端的稀疏 MLA decode kernel，提升代码结构清晰度与 AMD ROCm 后端可维护性。([链接](https://github.com/sgl-project/sglang/pull/28265))
- **#28275** [AMD] 将 unified_kv attention metadata 重构为 dataclass，并融合 c4/128 `out_loc` 计算，减少 AMD Triton 路径冗余字段。([链接](https://github.com/sgl-project/sglang/pull/28275))

### Open PRs 值得关注

- **#28161** 将 SWA early-lock-release 标志接入 Unified Cache backend，修复 SWA 激活时 Unified Cache 触发 cascade-evict 崩溃（此前仅 legacy SWARadixCache 支持该标志）。([链接](https://github.com/sgl-project/sglang/pull/28161))
- **#26471** DeepSeek-V4 Online KV Compress 支持 MTP：在线 KV 压缩与多 token 预测组合，约 2.8× token 容量提升，吞吐损失约 2%。([链接](https://github.com/sgl-project/sglang/pull/26471))
- **#27928** [AMD] 为 DeepSeek V4 unified_kv MLA attention 路径添加 prefill context parallel 支持，修复 AMD/HIP unified prefill 分支缺失 cross-rank all-gather 的问题。([链接](https://github.com/sgl-project/sglang/pull/27928))

### Open Issues 值得关注

- **#27252** [Roadmap] Prefill Context Parallel Refactor：计划将 CP 切分策略（zigzag/interleave）从 per-model attention 代码解耦，统一 FlashAttention 与 FlashInfer 的 KV-split 路径。([链接](https://github.com/sgl-project/sglang/issues/27252))
- **#25887** CP+PP 组合在约 17 小时后触发 tensor shape mismatch（`[1]` vs 预期维度），根因指向 FlashInfer chunked-prefill KV cache 在 `ATTN_CP` 激活时的布局问题（GLM-5.1）。([链接](https://github.com/sgl-project/sglang/issues/25887))
- **#28264** Gemma + MTP + HiCache 在 4×L40s 上触发 KV cache buffer shape mismatch，HiCache prefix-caching block manager 与 CUDA graph buffer 存在布局冲突。([链接](https://github.com/sgl-project/sglang/issues/28264))

### Commits 直推 main

（同上，以 merged PR 记录为准。）

---

## TensorRT-LLM

### Merged PRs

- **#14852** 修复 `attentionOp` fp8 MLA KV reuse workspace 大小计算：原用 `max_num_token` 预分配 workspace，但实际 KV reuse 需要 `total_kv_len`，高负载下触发潜在越界内存访问（OOB）。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14852))

### Open PRs 值得关注

- **#15204** 重构 TRT-LLM PyTorch attention backend 为多 FMHA library 类（FlashAttention、FlashInfer、TRTLLM-native），支持按 attention 类型（MHA/GQA/MLA）分别配置 FMHA backend，架构层面意义重大。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15204))
- **#14810** DeepSeek-R1 低并发推理优化：引入 multi-stream MLA（q_b/kv_b projection 重叠计算）、DSv3 fused GEMM for MLA q_a+kv_a_with_mqa，移除不再需要的 MLA deinterleaving loadhook。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14810))
- **#15381 + #15384** DSV4 稀疏 MLA 预备工作：新增 IndexerTopK/TopK CUDA primitives，并完成 attention op plumbing（token routing、KV cache layout），为 DSV4 sparse-MLA KV 压缩铺路。([#15381](https://github.com/NVIDIA/TensorRT-LLM/pull/15381), [#15384](https://github.com/NVIDIA/TensorRT-LLM/pull/15384))
- **#15251** 修复 FlashMLA metadata 在 speculative decoding draft model KV cache 生成步骤中未刷新的 bug。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15251))
- **#15343** 为 DeepSeek MLA FMHA kernel（D=576、DV=512、bf16、Hopper-only）添加 SM < 90 版本检测，防止在 A100 上触发 `std::terminate` 崩溃。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15343))

### Open Issues 值得关注

- **#15367** Feature Request：在 AutoDeploy 中为 MLA latent KV cache 实现 Context-parallel（Helix）sharding，使每 rank 仅存 `1/cp_size` 的 latent，避免跨 TP rank 全量复制。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/15367))
- **#14942** Bug：Gemma 3/4 在 L4（SM89）上三处失败——FlashInfer 拒绝该架构、KV layout metadata 不匹配、AutoDeploy `use_cache` 配置错误，三者叠加完全阻断推理。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/14942))
- **#15295** Bug：GLM-5.1-FP8 在 8×H200 TP8/EP8 + `kv_cache_config.dtype=auto` + block reuse 下产生乱码 tool-call 输出，KV block reuse 与 FP8 路径存在交互 bug。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/15295))
- **#11799** Feature Request：为 SM120/SM121 消费级 Blackwell（RTX 5090、DGX Spark）编译 FMHA cubins，当前 FlashInfer trtllm-gen FMHA backend 因缺少对应 cubin 无法在这些 GPU 上运行。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/11799))

---

## Blogs & 长文

（今日检索周期（2026-06-15 至 2026-06-16）内未发现 blog.vllm.ai、lmsys.org/blog 或 developer.nvidia.com/blog 有新的 attention 相关文章发布。最近相关文章为：[Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT LLM](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)，2026-03-16。）

---

## 横向观察

**DeepSeek V4 MLA 成今日三框架共同焦点**：vLLM 修复 FlashMLA/FlashInfer dtype 注册 bug（#44892），SGLang 落地 FlashMLA head64 kernel q-heads 对齐优化（#27954）并推进 AMD Triton 稀疏 MLA refactor（#28265），TensorRT-LLM 修复 fp8 MLA workspace OOB bug（#14852）。MLA 支持在三家同步进入 bug 收尾与跨硬件覆盖阶段（NVIDIA Hopper/Blackwell + AMD ROCm）。

**消费级 Blackwell（SM120/SM121）出现多处阻塞**：vLLM open PR #41834 适配 DeepSeek V4 Flash SM12x，TensorRT-LLM #11799 请求补全 FMHA cubins。RTX 5090 / DGX Spark 上的 attention kernel 完整度仍是各框架共同短板。
