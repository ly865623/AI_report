# Attention Daily — 2026-06-30

## TL;DR
- **SGLang 单日合并两大 MLA Kernel**：SM90（H100）的 FP8 Sparse MLA Prefill JIT 内核（[#25751](https://github.com/sgl-project/sglang/commit/bc8b3ab1f55c60951b586d84d4aec773a6f654df)）与 SM120（Blackwell）的 FlashInfer sparse MLA decode for DSv4-Flash（[#27455](https://github.com/sgl-project/sglang/commit/f0bf96390bd259eefb5d147ae153619742742d9d)）同日入库，是当日最大增量。
- **vLLM 两个 MLA 高危 Bug 待修**：FlashInfer MLA DCP 的 LSE 返回 log2 而 combine 步骤按 ln 处理，decode 输出静默出错（[#47079](https://github.com/vllm-project/vllm/pull/47079)）；ROCm AITER MLA FP8 decode 未传 dtype 致 MI355X 上 GSM8K 从 0.93 跌至近 0（[#46997](https://github.com/vllm-project/vllm/pull/46997)）。
- **vLLM 新增 KVarN**：无需标定的方差归一化 4-bit K / 2∼4-bit V KV cache 量化后端 RFC 活跃（[#46613](https://github.com/vllm-project/vllm/issues/46613) / [PR #46812](https://github.com/vllm-project/vllm/pull/46812)）。
- **TRT-LLM 新开跨实例 KV 主动迁移**：提议通过 `POST /v1/kv_transfer` 在不触发生成步骤的前提下，经 disagg transceiver 将 KV 从一个实例主动推送/复制到另一个（[#15735](https://github.com/NVIDIA/TensorRT-LLM/issues/15735) / [PR #15736](https://github.com/NVIDIA/TensorRT-LLM/pull/15736)）。
- **Sparse MLA 三框架同向加速**：vLLM、SGLang 均在推进 DeepSeek 系列 sparse/DSA MLA，TRT-LLM 同步推进 DSv4 sparse attention 移植与 Helix Context Parallel MLA 规划。

---

## vLLM

### Commits 直推 main
- **Fix FA4 dynamic_causal for full attention layers** — 修复 FlashAttention-4 在非因果掩码（full attention）层上错误使用动态因果掩码的问题 [[commit]](https://github.com/vllm-project/vllm/commit/8fc1b2d046f4a991b5c24bb5470bf45efcfe9d01)
- **Fix sparse attention issue for GLM5.2 non-torch compile path** — 修复 GLM5.2 在非 torch.compile 路径下 sparse attention 计算错误 [[commit]](https://github.com/vllm-project/vllm/commit/75698e60b3b0db7f443f8bf19d5d3a20ddc4ce0a)
- **[MRv2] Support mamba hybrid models align prefix cache** — MRv2 runner 下 Mamba hybrid 模型的 prefix cache 行为对齐 [[commit]](https://github.com/vllm-project/vllm/commit/61ab70ec3bd13dd422b86f3b80207d322994a5e7)

### Open PRs 值得关注

**Bug Fixes（优先级高）：**
- **#47079** — FlashInfer TRT-LLM MLA decode 的 LSE 以 log2 返回，但 DCP combine 按 ln 处理，导致 decode context parallelism 下输出静默出错 [[link]](https://github.com/vllm-project/vllm/pull/47079)
- **#46997** — ROCm AITER MLA：get_mla_metadata_v1 未传 Q/KV dtype，MI355X 上 FP8 KV cache MLA 模型 GSM8K 从 0.93 跌至接近 0 [[link]](https://github.com/vllm-project/vllm/pull/46997)
- **#47074** — 增大 FlashInfer MLA LSE 的 workspace buffer，修复服务 Kimi K2.6 时的 workspace 不足 [[link]](https://github.com/vllm-project/vllm/pull/47074)
- **#47043** — 修复 plain FP8 MLA KV cache（fp8/fp8_e4m3/fp8_e5m2）的 page size 计算错误 [[link]](https://github.com/vllm-project/vllm/pull/47043)

**Features / Architecture：**
- **#46812 / #46613** — **KVarN**：基于 Hadamard 旋转 + log-domain Sinkhorn 方差归一化的无需标定 4-bit K / 2-4-bit V KV cache 量化后端（RFC + 实现 PR 同步推进） [[PR]](https://github.com/vllm-project/vllm/pull/46812) [[RFC]](https://github.com/vllm-project/vllm/issues/46613)
- **#44455** — KV Cache 大重构第 2 步：将 K/V 沿 content dim 打包，跨所有 attention 后端统一布局（RFC #42082） [[link]](https://github.com/vllm-project/vllm/pull/44455)
- **#46570** — MRV2 虚拟 batch PCP for MLA：引入 PCPManager 将 InputBatch 重写为虚拟行以支持 prefill context parallelism [[link]](https://github.com/vllm-project/vllm/pull/46570)
- **#46330** — MRv2 FlashAttention PCP/DCP 支持 GQA（如 Qwen3-30B-A3B MoE）[[link]](https://github.com/vllm-project/vllm/pull/46330)
- **#46995** — **DSpark** 投机解码：复用 SparseMLA 后端实现非因果滑窗注意力 [[link]](https://github.com/vllm-project/vllm/pull/46995)
- **#38476** — TRITON_MLA_SPARSE 后端：面向 SM80/SM110/SM121（A100/GB10/DGX Spark）的 Triton sparse MLA，填补无 DeepGEMM/FlashMLA-Sparse 的设备空白 [[link]](https://github.com/vllm-project/vllm/pull/38476)
- **#46807** — Mooncake P/D disagg 连接器新增 Qwen3.5 GDN hybrid KV 与 DeepSeek-V4-Flash MLA 支持 [[link]](https://github.com/vllm-project/vllm/pull/46807)

### Open Issues 值得关注
- **#42426** — Kimi-K2.6 间歇性输出乱码，怀疑 FA4 MLA prefill 在 KV len ≥ 8192 时出现 NaN [[link]](https://github.com/vllm-project/vllm/issues/42426)
- **#46856** — ROCm AITER_MLA_SPARSE 在 60k–137k token 长度区间持续输出损坏（gfx942，v0.23.0）[[link]](https://github.com/vllm-project/vllm/issues/46856)
- **#46358** — RFC：统一 PCP ⊥ DCP 的 Context Parallelism 框架，两轴正交覆盖 prefill 序列并行与 decode KV 分片 [[link]](https://github.com/vllm-project/vllm/issues/46358)

---

## SGLang

### Commits 直推 main
- **[Kernel] Add SM90 Q8KV8 FP8 Sparse MLA Prefill JIT Kernel** — H100（SM90）上 FP8 量化 sparse MLA prefill JIT 内核，含测试与基准 [[commit]](https://github.com/sgl-project/sglang/commit/bc8b3ab1f55c60951b586d84d4aec773a6f654df)
- **[SM120] Add FlashInfer sparse MLA decode for DSv4-Flash** — Blackwell（SM120）上 FlashInfer sparse MLA decode，专为 DeepSeek V4-Flash [[commit]](https://github.com/sgl-project/sglang/commit/f0bf96390bd259eefb5d147ae153619742742d9d)
- **feat(mem_cache): page-major (layer-major within page) KV/state layout** — KV 存储重组为 page-major 布局，改善内存访问局部性 [[commit]](https://github.com/sgl-project/sglang/commit/fc96edd297c0127824546532db34116525a80844)
- **[Spec] Frozen-KV MTP** — 修复 MTP 投机解码中 target KV 绑定时序及 draft out_cache_loc 状态清理问题 [[commit]](https://github.com/sgl-project/sglang/commit/f480c5f1f93ea586d0e684bc8b561427f4e52a0c)

### Open PRs 值得关注

**MLA / Sparse Attention：**
- **#29421** — DSA Cache Layer Split（GLM5.2）：Prefill CP 下将 KV/indexer cache 按 layer range 分片到各 CP rank，每 rank KV 内存降低约 74% [[link]](https://github.com/sgl-project/sglang/pull/29421)
- **#28709** — **Double Sparsity v2**：查询感知 KV 稀疏化器，对 MLA decode 选 Top-K KV 位置后路由至 FlashMLA sparse 路径 [[link]](https://github.com/sgl-project/sglang/pull/28709)
- **#29161** — 修复 DSA MLA CP prefill（FP8 + trtllm backend）KV all-gather 时序导致 shape mismatch 崩溃 [[link]](https://github.com/sgl-project/sglang/pull/29161)

**SWA + Unified Radix Cache 修复群（三连）：**
- **#29351 / #29352 / #29282** — SWA tombstone 阻止 radix leaf 创建、locked Full KV 被覆写、insert ownership flag 缺失等三类正确性 bug [[#29351]](https://github.com/sgl-project/sglang/pull/29351) [[#29352]](https://github.com/sgl-project/sglang/pull/29352) [[#29282]](https://github.com/sgl-project/sglang/pull/29282)

**跨硬件与架构扩展：**
- **#29304** — NVFP4 KV cache 支持 SM120+SM121，修复 Gemma-4 VO-split paged-attention 与 FP4 prefix-cache 正确性 [[link]](https://github.com/sgl-project/sglang/pull/29304)
- **#29678** — `--enable-shared-kv-pool`：full-attention KV 与 Mamba/SWA state 共享同一连续 buffer，运行时弹性分配（MultiEndedAllocator）[[link]](https://github.com/sgl-project/sglang/pull/29678)
- **#29641** — 华为昇腾 A5（950PR/DT）NPU 支持 MLA prolog、FP8 KV cache（仅 MLA）与 ChunkPrefill [[link]](https://github.com/sgl-project/sglang/pull/29641)
- **#29690** — 融合 trtllm-gen attention 预处理 kernel（KV-write / FP8量化 / query-cast / 1/kv-scale 合为一个 JIT kernel）[[link]](https://github.com/sgl-project/sglang/pull/29690)

### Open Issues 值得关注
- **#28874** — HiSparse 路线图：仅保留热 KV 工作集在 HBM，全量历史 token 卸载至 CPU pinned memory，按需换入，面向长上下文 decode [[link]](https://github.com/sgl-project/sglang/issues/28874)
- **#29695** — Speculative CUDA graph 元数据 buffer 用 context_len 而非 req_to_token pool 容量，导致 index OOB [[link]](https://github.com/sgl-project/sglang/issues/29695)

---

## TensorRT-LLM

### Commits 直推 main
- **Parallelize host KV cache pool prefault + THP control** — 并行化 host 端 KV cache 内存预错误处理，新增 Transparent Huge Pages 控制，减少 KV cache 初始化耗时 [[commit]](https://github.com/NVIDIA/TensorRT-LLM/commit/c9b6518c8a6c1e51dcd1911b009ef90a4c8dc5ae)

### Open PRs 值得关注
- **#15717** — **DSv4 sparse attention 移植**：将 DeepSeek V4 sparse attention 接入当前 main branch，含 fused FP8 Q 量化、QNorm、inverse-RoPE FP8 量化和 Top-K indexer [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15717)
- **#15633** — DSv4 runtime KV-cache 基础设施扩展：更丰富的 KV 统计（peak/evictable/host-drop）、SWA scratch 复用、MLA FMHA 管道改进 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15633)
- **#15138** — **CuteDSL FP8/FP16 MLA decode 后端（Blackwell）**：将 MLA decode-only batch 路由至 CuTe DSL kernel，其余回退 TrtllmAttention [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15138)
- **#15736** — **跨实例 KV 迁移实现**：`POST /v1/kv_transfer` 经 disagg transceiver（UCX/IB）将 KV 从源实例拉取并提交本地 reuse cache，无需生成步骤 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15736)
- **#15727** — 管线化 KV cache 传输：prefill chunk 完成即触发 RDMA 传输，将传输延迟隐藏在计算中 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15727)
- **#14396** — 实验性 cascade attention：对 paged-KV decoder 声称比 MMHA 快 4.6x（长上下文 decode） [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14396)
- **#15588** — SWA 死锁修复：预留 worst-case SWA slots，修复 cache slot 耗尽导致的单请求死锁 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15588)
- **#15434** — 将 SM121（Blackwell）加入 MLA KV cache reuse 与 chunked prefill 白名单 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/15434)

### Open Issues 值得关注
- **#15367** — [Feature] AutoDeploy MLA 的 Helix Context Parallel 分片：每 rank 仅存 1/cp_size 的 latent KV，消除当前 TP 下全量复制的内存浪费 [[link]](https://github.com/NVIDIA/TensorRT-LLM/issues/15367)
- **#15735** — [Feature] 跨实例 KV 主动迁移接口（新 issue，由 #15736 跟进） [[link]](https://github.com/NVIDIA/TensorRT-LLM/issues/15735)
- **#9628** — [Bug] trtllm-serve 大请求（>8000 tokens）下周期性崩溃：KV 槽耗尽（"No free slots"）[[link]](https://github.com/NVIDIA/TensorRT-LLM/issues/9628)

---

## Blogs & 长文
三家官方博客今日（2026-06-30 UTC）无新发布。近期值得回顾：
- **NVIDIA TensorRT-LLM Multiblock Attention** — H200 上多块 attention 将长序列生成吞吐提升 3.5x [[link]](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-multiblock-attention-boosts-throughput-by-more-than-3x-for-long-sequence-lengths-on-nvidia-hgx-h200/)

---

## 横向观察

今日三框架在两个方向同向收敛，值得记录：

**1. Sparse MLA 竞速**：SGLang 一日合并 H100 + Blackwell 两条 sparse MLA kernel；vLLM 同步推进 TRITON_MLA_SPARSE（SM80/110/120）与 FLASHINFER_MLA_SPARSE 的 DCP 支持，TRT-LLM 正移植 DSv4 sparse attention 并通过 CuteDSL 为 Blackwell 定制 MLA decode 后端。DeepSeek V3/V4 的 MLA 已成为三框架优化的硬性要求，sparse MLA 加速正从实验特性转为基础能力。

**2. KV Cache 布局与内存管理统一演进**：SGLang 合并了 page-major layout 重组，并新增 shared KV pool 弹性分配；vLLM 推进跨后端 K/V packed layout 大重构（RFC #42082）；TRT-LLM 扩展了运行时 KV 统计与 SWA scratch 复用。三框架均在减少 KV 内存碎片、优化 HBM 利用率，方向一致但技术路线各异。
