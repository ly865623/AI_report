# Attention Daily — 2026-06-21

> 时间窗口：2026-06-20T00:00:00Z — 2026-06-21T00:00:00Z

## TL;DR

- **SGLang** 正在合并一个 5-PR 系列的 attention backend 元数据重构（#28763–28767），将 eager/cuda-graph-capture/replay 三条路径收拢为单一 `_compute_forward_metadata`，是近期影响最广的架构整理 [[系列入口]](https://github.com/sgl-project/sglang/pull/28765)
- **vLLM** 合并了 packed HMA KV cache layout 支持（#46205），为跨层 KV offloading 的分组存储打基础，紧接着 #46252 在门控逻辑上做了 follow-up [[#46205]](https://github.com/vllm-project/vllm/pull/46205)
- **TensorRT-LLM** 提交了将 FP4 量化 MLA 封装为 FMHA 库 kernel 的 PR（#15375），是 MLA 进入低精度量化路径的关键一步 [[#15375]](https://github.com/NVIDIA/TensorRT-LLM/pull/15375)
- **SGLang** #28025 为 Blackwell SM120 上的 DeepSeek-V4-Flash 添加 FlashInfer MXFP4 W4A4 路径并捆绑自定义 FlashMLA kernel，端到端 MLA 量化推理首次在 SM120 上跑通 [[#28025]](https://github.com/sgl-project/sglang/pull/28025)
- **vLLM** #46145 为稀疏 MLA 模型（GLM-5.2 系列）开启 Decode Context Parallelism，消除 TP-rank 间 KV 冗余拷贝 [[#46145]](https://github.com/vllm-project/vllm/pull/46145)

---

## vLLM

### Merged PRs

- **#46205** [KV Offload] 支持 packed HMA KV cache layout — 为 HMA（Hierarchical Memory Architecture）增加紧凑分组存储格式，让同类型 KV 可以连续打包，减少 offloading 时的内存碎片 [[link]](https://github.com/vllm-project/vllm/pull/46205)
- **#46222** [ROCm] 修复 ROCm Sparse Indexer — 修正 AMD GPU 上 DeepSeek 风格稀疏 MLA attention 索引器的计算错误，恢复 ROCm 路径正确性 [[link]](https://github.com/vllm-project/vllm/pull/46222)
- **#45737** [KV-Offloading] 暴露 CPU cache 使用率指标 — 将 CPU 侧 KV cache 占用量纳入可观测指标，便于 offloading 流水线的监控与调优 [[link]](https://github.com/vllm-project/vllm/pull/45737)
- **#39831** [SimpleCPUOffloadConnector] 支持 PCP + DCP — 在简易 CPU KV offload 连接器上叠加 Prefill-Context Parallelism 和 Decode-Context Parallelism，扩大 offloading 场景的并行选项 [[link]](https://github.com/vllm-project/vllm/pull/39831)

### Open PRs 值得关注

- **#46252** [KV Offload] 用 cross-layer config 门控 packed HMA KV cache — 对 #46205 的补丁，确保 DeepSeek V4 风格的均匀类型 KV 规格在默认路径上不误触发打包逻辑 [[link]](https://github.com/vllm-project/vllm/pull/46252)
- **#46251** [Hybrid] 解耦 block_size 与 allocation block size — 混合模型（attention + Mamba/GDN 层）中 KV cache 块大小与实际分配粒度不再绑定，消除过度分配 [[link]](https://github.com/vllm-project/vllm/pull/46251)
- **#46145** [DCP] 为稀疏 MLA 启用 Decode Context Parallelism — 在 bf16 和 fp8 KV cache 两种精度下，让 DeepSeek 风格稀疏 MLA 模型支持 DCP，不再为每个 TP rank 重复存储 KV [[link]](https://github.com/vllm-project/vllm/pull/46145)
- **#45829** TRITON_ATTN 在 SM75–SM89 上支持 fp8 KV cache — 通过 PTX 内联汇编实现软件 fp8↔fp16/bf16 转换，将 fp8 KV 存储能力延伸到 Turing/Ampere 旧卡 [[link]](https://github.com/vllm-project/vllm/pull/45829)
- **#43355** 原生 CUDA fused RoPE + KV cache write kernel — 将 RoPE 编码与 KV cache 写入融合为单一 CUDA kernel，flash_attn 后端可选启用，减少一次额外显存读写 [[link]](https://github.com/vllm-project/vllm/pull/43355)
- **#38476** TRITON_MLA_SPARSE backend — 为不支持 FlashMLA-Sparse/FlashInfer-MLA-Sparse 的 SM80/SM121 架构提供 Triton 版稀疏 MLA 后端 [[link]](https://github.com/vllm-project/vllm/pull/38476)
- **#46103** [ROCm][Perf] TP-shard Lightning indexer prefill — 将 DeepSeek-V3.2 Lightning indexer prefill 计算拆分到各 TP rank，消除每 rank 的冗余计算（AMD gfx950）[[link]](https://github.com/vllm-project/vllm/pull/46103)

### Commits 直推 main

当日无可识别的直推 attention 相关 commit（均经 PR 流程）。

---

## SGLang

### Merged PRs

- **#27273** [mem_cache] 提取 host KV cache 基础层到独立 package — 将约 2960 行的宿主侧 KV cache 基类从 `memory_pool_host.py` 拆出为 `pool_host` 包，mem_cache 重构系列第 5 轮 [[link]](https://github.com/sgl-project/sglang/pull/27273)
- **#28185** [GDN/KDA] 线性注意力 prefix cache 的 int8 checkpoint pool — 为存储在 Radix Tree 中的 GDN/KDA 线性注意力循环状态添加 int8 量化 checkpoint pool，降低保存前缀状态的显存开销 [[link]](https://github.com/sgl-project/sglang/pull/28185)

### Open PRs 值得关注

**Attention Backend 重构系列（同日挂出 5 PR）**

- **#28763** 纯机械重命名：`init_cuda_graph_state` → `init_static_metadata_buffers`，覆盖 37 个后端文件 [[link]](https://github.com/sgl-project/sglang/pull/28763)
- **#28764** 将 attention 静态元数据 buffer 分配移到 eager init 阶段，不再在 CUDA graph 构建时才分配 [[link]](https://github.com/sgl-project/sglang/pull/28764)
- **#28765** 把 eager / cuda-graph-capture / cuda-graph-replay 三条元数据构建路径合并为每个后端单一的 `_compute_forward_metadata` 方法 [[link]](https://github.com/sgl-project/sglang/pull/28765)
- **#28766** 让 CPU attention 后端（torch_native/flex/intel_amx/xpu）走统一的 `init_forward_metadata_out_graph` 路径，删掉各后端的 eager override [[link]](https://github.com/sgl-project/sglang/pull/28766)
- **#28767** 从所有后端的 `_compute_forward_metadata` 签名中删除 `use_bound` 参数，将 captured-vs-eager 的路由逻辑内化到每个后端 [[link]](https://github.com/sgl-project/sglang/pull/28767)

**FlashInfer**

- **#28789** 重新启用 SM90 上的 FlashInfer allreduce fusion — 修复 backend 选择逻辑（单节点映射到 `trtllm`，SM10X 多节点才用 `mnnvl`），恢复 Hopper 上的 allreduce 融合 [[link]](https://github.com/sgl-project/sglang/pull/28789)
- **#28025** [SM120] FlashInfer MXFP4 路径 + 自定义 SM120 FlashMLA — 为 DeepSeek-V4-Flash 在 Blackwell SM120 上实现 W4A4 fused-MoE decode + 自定义 FlashMLA kernel [[link]](https://github.com/sgl-project/sglang/pull/28025)

**KV Cache & AMD 修复**

- **#28788** [AMD] 修复 Triton decode-attention int32 offset 溢出 — 长上下文 MLA 模型在 `max_kv_splits` 较大时 stage1/stage2 scratch buffer 索引会整数溢出，此 PR 修正 [[link]](https://github.com/sgl-project/sglang/pull/28788)
- **#28455** [AMD] 修复 DeepSeek-V4 fp8 KV 路径（gfx942）— 将 fp8 格式从 `e4m3fn` 改为 MI300/MI325 正确的 `e4m3fnuz`，恢复 AMD 上的数值精度 [[link]](https://github.com/sgl-project/sglang/pull/28455)
- **#28755** 用 chunk cache 时对 SWA pool 大小加上限 — 启用 chunk cache 时，滑动窗口注意力（SWA）的 in-window token pool 按最大活跃请求数封顶，释放更多 KV budget [[link]](https://github.com/sgl-project/sglang/pull/28755)

---

## TensorRT-LLM

### Open PRs 值得关注

- **#15375** [feat] 将 FP4 MLA 封装为 FMHA 库 kernel — 把 FP4 量化 Multi-head Latent Attention 接入 FMHA kernel 库接口，将 MLA 推入低精度量化推理路径 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15375)
- **#11685** [fix] 优先驱逐无可重用状态的 KV cache 块 — 将没有 prefix-cacheable 状态的空块调到 free queue 队首优先淘汰，尽可能保留有复用价值的 KV 块 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/11685)
- **#15456** [fix] AutoDeploy 多流 MLA 变换中修复 dist all_gather — 修正分布式 all_gather 在多流 MLA 变换路径下的处理 bug [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15456)
- **#15187** [fix] 在 chunked-prefill 准备边界处正确处理 token budget — 修复序列边缘处 token budget 计算可能溢出/下溢的问题 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15187)

### Merged PRs

当日无 attention 相关 PR merge（CI 豁免单除外）。

---

## Blogs & 长文

- **DFlash 和 Spec V2：下一代推测解码**（LMSYS，2026-06-15）— SGLang 团队详述 DFlash 推测解码框架与 Spec V2 引擎，重点介绍 draft/verify 阶段的 attention 计算解耦与 AMD GPU 上 AITER attention backend 的适配 [[link]](https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/)
- **Ling-2.6-1T on TPU with SGLang-JAX**（LMSYS，2026-06-17）— 讲述如何用单个 Pallas kernel 隐藏 MoE 数据搬运延迟，同时支持 GLA（Gated Linear Attention）与混合 KV/循环内存池的协同调度 [[link]](https://www.lmsys.org/blog/2026-06-17-ling-2-6-tpu/)

> 注：以上两篇发布于 24h 窗口之前，但为本周期内最新相关长文，纳入参考。当日（2026-06-21）未检测到三家团队发布新 blog。

---

## 横向观察

今日三个框架在 **MLA + 低精度量化** 方向呈现明显趋同：vLLM 的 #46145 推进稀疏 MLA 的 DCP 并行，SGLang 的 #28025 在 SM120 上完成 FlashMLA + MXFP4 W4A4 端到端通路，TensorRT-LLM 的 #15375 将 FP4 MLA 封装进 FMHA 库。三家都在同一时间窗口内把 MLA 推向更低精度和更大并行度，印证了 DeepSeek 架构在工业部署中的持续吸引力。

AMD ROCm 支持也是共同发力点：vLLM 同日合并 ROCm sparse indexer 修复并提交 TP-shard Lightning indexer PR，SGLang 同日提交了两个 AMD-specific KV cache 精度修复，显示双方都在加速 MI300/gfx950 生态的成熟度。
