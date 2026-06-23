# Attention Daily — 2026-06-23

## TL;DR

- **TRT-LLM：DeepSeek 稀疏注意力（DSA）基础设施密集落地**：IndexCache（Top-K 跨层复用）、IndexerTopK 原语、MoE 路由后端三个 PR 同期推进，加速 DSv4 稀疏注意力系统性支持。([#15513](https://github.com/NVIDIA/TensorRT-LLM/pull/15513), [#15381](https://github.com/NVIDIA/TensorRT-LLM/pull/15381), [#15402](https://github.com/NVIDIA/TensorRT-LLM/pull/15402))
- **SGLang：AMD MI350X 获 Triton fp8 sparse-MLA prefill kernel**：针对 GLM-5.1-MXFP4 等 DSA 模型的 HIP fp8 prefill 路径首次开放，目前为 opt-in。([#28975](https://github.com/sgl-project/sglang/pull/28975))
- **TRT-LLM：分离式服务 KV cache 分块传输+早期释放**：Phase 1a 实现分块传输时提前释放已传输块，通过 NIXL GPUDirect RDMA 降低 disaggregated prefill 的显存压力。([#15519](https://github.com/NVIDIA/TensorRT-LLM/pull/15519))
- **vLLM：RFC 提议统一 Prefill CP 与 Decode CP**：将两类上下文并行化合并为正交框架，为长上下文 attention 的规模化伸缩提供系统性方案。([#46358](https://github.com/vllm-project/vllm/issues/46358))
- **SGLang：修复 AMD decode-attention int32 溢出崩溃**：高 `max_kv_splits` 配置下 stage1/2 decode-attention kernel 的 int32 索引溢出 bug，已有 PR 提交修复。([#28788](https://github.com/sgl-project/sglang/pull/28788))

---

## vLLM

### Merged PRs

- **#46148** 放宽 ROCm FP8 query scale 断言：`RocmAttentionImpl.forward()` 此前要求 `q_scale==1.0` 方可使用 FP8 KV cache，但该条件仅对 KV cache 本身成立；修复后 FP8 KV cache 可与非单位 query scale 共存。([链接](https://github.com/vllm-project/vllm/pull/46148))

### Open PRs 值得关注

- **#46114** 修复 ROCm Triton MLA 在 context parallelism 下的 chunk 对齐问题：`max_context_chunk` 对齐逻辑仅在 CUDA 路径通过 `aot_schedule` 生效，ROCm 的 Triton MLA 路径缺失同等对齐，已在此 PR 中补齐。([链接](https://github.com/vllm-project/vllm/pull/46114))
- **#46202** CPU AMX 平台开放 Qwen3.5 的 chunked prefill 与 prefix caching：移除 `vllm/platforms/cpu.py` 中针对线性注意力模型无条件禁用上述特性的守卫代码。([链接](https://github.com/vllm-project/vllm/pull/46202))
- **#44389** Triton 软件路径支持 NVFP4 KV cache（`--kv-cache-dtype nvfp4`）：以 E2M1 FP4 数据加 E4M3 block scale 存储 KV，Triton kernel 负责打包/解包。([链接](https://github.com/vllm-project/vllm/pull/44389))
- **#45845** 为 Mamba/线性注意力 KV cache group 接入 prefix cache 保留间隔：将 `VLLM_PREFIX_CACHE_RETENTION_INTERVAL` 环境变量的作用域扩展到非标准注意力层。([链接](https://github.com/vllm-project/vllm/pull/45845))
- **#46424** 修复 Mamba2 混合模型在 prefix-caching + speculative decoding 同时开启时的断言崩溃：prefill 被重分类为 decode 且无并发 spec token 时触发。([链接](https://github.com/vllm-project/vllm/pull/46424))
- **#42215** V1 启动 dummy profiling 补全 attention metadata 热身：修复 request 形态的 decode 与 cached-prefill 变体在启动阶段跳过 attention metadata 生成，导致首请求触发 JIT 编译的问题。([链接](https://github.com/vllm-project/vllm/pull/42215))
- **#46429** 修复 XPU KV cache layout 测试：XPU 不支持 CUDA MLA backend，切换至 `TritonMLABackend` 对齐 ROCm 行为。([链接](https://github.com/vllm-project/vllm/pull/46429))

### Open Issues 值得关注

- **#46358** [RFC] 统一 Prefill Context Parallelism 与 Decode Context Parallelism 为正交框架（PCP ⊥ DCP），长上下文 attention 并行化的架构演进提案，值得持续跟踪。([链接](https://github.com/vllm-project/vllm/issues/46358))
- **#45702** [RFC] 细粒度 prefix cache 命中率改进：为注意力层使用更小的 KV block size（16-32 token），提案将层组类型分开分配 block，对 Mamba 混合模型尤其有价值。([链接](https://github.com/vllm-project/vllm/issues/45702))
- **#46411** 跟踪 ROCm AITER MLA decode 的跨层 KV cache layout 支持，对应 PR #46401 的后续验证工作。([链接](https://github.com/vllm-project/vllm/issues/46411))
- **#46105** DFlash（speculative decode with attention）部署支持追踪列表，记录当前缺口与待合并项。([链接](https://github.com/vllm-project/vllm/issues/46105))
- **#42948** DeepSeek-V4-Flash 混合模型 prefix cache 命中率 0%：hybrid group 在每次请求重分配时丢失所有首 block 缓存 key。([链接](https://github.com/vllm-project/vllm/issues/42948))

### Commits 直推 main

（无法通过 MCP 工具枚举外部仓库 commits，以 merged PR 记录为准。）

---

## SGLang

### Merged PRs

- **#28884** 修复 DP-attention 下 `mem_fraction_static` 计算顺序错误：`_handle_data_parallelism()` 将 `chunked_prefill_size` 按 `dp_size` 分割的操作早于 `mem_fraction_static` 计算触发，导致每 DP rank 显存比例错误；修复重排顺序。([链接](https://github.com/sgl-project/sglang/pull/28884))
- **#28972** 回滚 FA4 `page_size` 强制覆盖逻辑：撤销 PR #28825 中对 `--attention-backend fa4` 的自动 page_size 强制设置，原因是触发了回归。([链接](https://github.com/sgl-project/sglang/pull/28972))

### Open PRs 值得关注

- **#28975** AMD gfx950（MI350X）opt-in Triton fp8 sparse-MLA prefill kernel：针对 HIP 上 DSA 模型（GLM-5.1-MXFP4 等）的 fp8 prefill 路径，修复 `tilelattn` 计算并使用 FP8 精度。([链接](https://github.com/sgl-project/sglang/pull/28975))
- **#28788** 修复 AMD Triton decode-attention 的 int32 索引溢出：`Mid_O`/`Mid_O_1` 缓冲区以 `cur_batch * stride` 做扁平索引，`max_kv_splits` 较大时 int32 溢出；将索引类型改为 int64。([链接](https://github.com/sgl-project/sglang/pull/28788))
- **#28970** 解耦 `TRTLLMHAAttnBackend` 与 `FlashInferAttnBackend` 的继承关系：移除 speculative decoding 路径下的初始化 bug，重构 attention backend 层级。([链接](https://github.com/sgl-project/sglang/pull/28970))
- **#28789** 恢复 SM90 FlashInfer allreduce fusion：PR #23402 后 Hopper 上该 fusion 未自动启用，此 PR 以安全默认值重新激活。([链接](https://github.com/sgl-project/sglang/pull/28789))
- **#27058** 新 feature：session radix cache（`--enable-session-radix-cache`）：以 session_id 为 tag 在普通可驱逐 radix KV 树上实现会话级 KV 复用，无需 pin slot 或 timeout 机制。([链接](https://github.com/sgl-project/sglang/pull/27058))
- **#27638** 为 MiMo-V2.5 Pro MXFP4 目标模型添加 DFlash speculative decoding：单机 TP/DP-attention 配置下的 FP4 目标模型 spec decode 支持。([链接](https://github.com/sgl-project/sglang/pull/27638))
- **#28757** 跳过 HIP indexer MQA-logits 的冗余 -inf 预填充：DSA/GLM-5.1-MXFP4 长上下文场景下减少不必要的 kernel 启动。([链接](https://github.com/sgl-project/sglang/pull/28757))
- **#28938** AMD MI35x DSv4 高并发性能优化：TP8 + DP-attention c512 场景下的逐层 trace 分析与 attention 相关算子修复。([链接](https://github.com/sgl-project/sglang/pull/28938))
- **#26976** HiCache 多层 KV cache 可观测性：将 prefill `#cached-token` 指标拆分为 L1 GPU / L2 host / L3 storage 分层统计。([链接](https://github.com/sgl-project/sglang/pull/26976))

### Open Issues 值得关注

- **#28874** HiSparse 长上下文稀疏注意力服务路线图，追踪 SGLang 的分层稀疏 attention 集成里程碑。([链接](https://github.com/sgl-project/sglang/issues/28874))
- **#28569** EAGLE3 speculative decoding 在 gpt-oss-120b（滑窗 + hybrid attention）上 CUDA graph replay 时触发非法内存访问崩溃，running batch 缩小时必现。([链接](https://github.com/sgl-project/sglang/issues/28569))
- **#28631** [Feature] 请求优先级穿透 P→D KV 传输与 HiCache 分层，让高优请求获得更快的 KV 物化，降低 TTFT。([链接](https://github.com/sgl-project/sglang/issues/28631))

### Commits 直推 main

（同上，以 merged PR 记录为准。）

---

## TensorRT-LLM

### Merged PRs

（过去 24 小时内确认合并的 attention 相关 PR 暂无，以下均为今日活跃的 open PR。）

### Open PRs 值得关注

- **#15513** DSA IndexCache：将 DeepSeek 稀疏注意力（DSA）的 indexer Top-K 结果跨 decoder 层复用（config-gated），避免每层重复运行 indexer，与 vLLM #44420 的设计思路一致。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15513))
- **#15381** DSv4 IndexerTopK 与 TopK 原语：为 DSv4 稀疏注意力 dispatch 独立落地核心构建块。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15381))
- **#15402** DSv4 MoE routing 与 DSA backend 支持：从 umbrella PR #14751 拆出，含 DeepGEMM 依赖更新与 DSA routing 基础。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15402))
- **#15519** 分离式服务 KV cache 分块传输+早期释放（Phase 1a）：V1 KV cache manager（C++ BlockManager）+ Python transceiver（NIXL GPUDirect RDMA）实现分块传输时提前释放已完成 block，降低峰值显存。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15519))
- **#15429** Blackwell（SM90/SM100）跨注意力（cross-attention）接入 FlashInfer TRTLLM-Gen kernel：`TRTLLM_ENABLE_TRTLLM_GEN_ATTENTION=1` 下替换原有 THOP fallback。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15429))
- **#15434** 修复 SM121 缺失于 MLA allowlist：`py_executor_creator.py` 中 MLA KV cache 复用与 MLA chunked prefill 的允许列表缺少 SM121，导致 Blackwell GB10x 硬件无法使用 MLA 功能。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15434))
- **#14810** AutoDeploy 多流 MLA 优化：针对 DeepSeek-R1 低并发（c=1）场景，将 q_b 与 kv_b 重叠计算，融合 MLA q_a + kv_a，目标 B200×4 单请求 120 TPS。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14810))
- **#15526** 新增 prefix-aware scheduling 可关闭开关：`enable_prefix_aware_scheduling` flag，允许用户退出 prefix cache 感知调度。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15526))
- **#14280** VisualGen 中集成 Video Sparse Attention（VSA）：B200 CuteDSL kernel，基于 VSA 论文（arxiv 2505.13389）。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14280))
- **#11685** KV cache 块驱逐优先级优化：将无可复用状态的空块优先推入 free queue 头部，保留携带 prefix state 的块存活更久。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/11685))

### Open Issues 值得关注

- **#15344** SM121 MLA KV 复用与 chunked prefill 列表遗漏（已由 #15434 修复）。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/15344))
- **#15463** chunked prefill 被静默降级时 `llm_args.enable_chunked_prefill` 未同步更新，导致下游状态不一致。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/15463))
- **#15516** GLM-5.1-NVFP4 在 `enable_chunked_prefill=true` + FP8 KV cache 配置下启动崩溃：PRE_MLP_FUSION 访问未量化 dense 层缺失的 `input_scale`。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/15516))

### Commits 直推 main

（无法通过 MCP 工具枚举外部仓库 commits，以 open PR 记录为准。）

---

## Blogs & 长文

（过去 24 小时内，blog.vllm.ai、lmsys.org/blog 及 developer.nvidia.com/blog 均未检测到 attention 相关新文章发布。近期可参考：[HiSparse: Turbocharging Sparse Attention with Hierarchical Memory](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/)（2026-04-10，SGLang 团队）；[Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT LLM](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)（2026-03，NVIDIA）。）

---

## 横向观察

**DeepSeek 稀疏注意力（DSA/NSA）成为今日三家共同焦点**：TRT-LLM 正以拆分 PR 方式系统性落地 DSv4 的 IndexCache、TopK 原语和 MoE routing（#15513、#15381、#15402）；SGLang 推出 AMD gfx950 上的 fp8 sparse-MLA prefill kernel（#28975）并优化 HIP 侧 DSA 路径；vLLM 侧则有 DFlash 追踪 issue（#46105）和混合模型 prefix cache RFC（#45702）呼应。三家在稀疏注意力的实现路径上各有侧重，但方向高度一致：更快的稀疏 indexer、更细粒度的 KV 缓存命中、更低的 fp8 prefill 开销。

**MLA 多硬件覆盖进入收尾巡检阶段**：vLLM 修复 ROCm Triton MLA chunk 对齐（#46114）并追踪 AITER MLA 跨层 layout（#46411）；TRT-LLM 补齐 SM121 MLA allowlist（#15434）并推进多流 MLA 重叠（#14810）；SGLang 推出 AMD fp8 sparse-MLA（#28975）。当日 MLA 相关 PR 覆盖 CUDA、ROCm 和 HIP 三条路径，说明 MLA 功能本体已基本稳定，当前工作以平台适配和性能精调为主。
