# Attention Daily — 2026-05-31

## TL;DR

- **vLLM 合并**：ROCm AITer FlashAttention 后端新增 attention sink 支持（[#43817](https://github.com/vllm-project/vllm/commit/3becc5db4034a65802c7d7b867fd236655c0ebcc)），长上下文 ROCm 推理覆盖面扩大。
- **vLLM 重点 PR**：融合 RoPE + KV cache 写入的原生 CUDA kernel（[#43355](https://github.com/vllm-project/vllm/pull/43355)）在小/中 batch 下实现 1.6–1.77× 加速；MLA decode 路径首次支持 FP8 KV cache + 分布式 Checkpoint（[#44044](https://github.com/vllm-project/vllm/pull/44044)）。
- **SGLang 合并**：attention TP 组复用（[#23996](https://github.com/sgl-project/sglang/commit/714bcd84e2426f603da92f97629b6d55f809a60b)）与昇腾 NPU CP attention batch>1 修复（[#26705](https://github.com/sgl-project/sglang/commit/fe4b29d3911acc3ec36c410e286791b7915b8d38)）落地；DeepSeek-V4 DSA sparse attention 索引器新优化 PR（[#26788](https://github.com/sgl-project/sglang/pull/26788)）提升 decode 关键路径。
- **TensorRT-LLM 进展**：FlashInfer 即将成为 Blackwell+ 的默认 decode attention 后端（[#14618](https://github.com/NVIDIA/TensorRT-LLM/pull/14618)）；DeepSeek-V4 sparse-MLA 完整支持草稿 PR 更新（[#14751](https://github.com/NVIDIA/TensorRT-LLM/pull/14751)）。
- **跨框架共振**：vLLM、SGLang、TensorRT-LLM 今天均在处理 **SWA（滑动窗口注意力）与 prefix cache 结合**的 bug，hybrid attention 模型的生产化成为当前共同挑战。

---

## vLLM

### Commits 直推 main

- **[ROCm] AITer FlashAttention 后端新增 attention sink 支持** — 为 ROCm 平台的 AITer FlashAttention 后端实现 attention sink 机制，使长序列推理能丢弃远端 KV 而保留"哨兵"词元，提升 ROCm 下长上下文生成的可用性。([commit 3becc5d](https://github.com/vllm-project/vllm/commit/3becc5db4034a65802c7d7b867fd236655c0ebcc))

### Merged PRs

（今日搜索结果中无 `merged_at` 标记的 PR，已合并内容体现在上方 Commit 条目）

### Open PRs 值得关注

- **#43355 — 融合 RoPE + KV cache 写入的原生 CUDA kernel** — 新增单 pass 融合算子同时完成 RoPE 旋转位置编码和 paged KV cache 写入，`FlashAttentionImpl` 通过 `RopeKVCacheFusionPass` 启用，小/中 batch decode 性能提升 1.6–1.77×。([链接](https://github.com/vllm-project/vllm/pull/43355))

- **#44065 — 同步 FlashAttention 上游代码** — 将 vLLM 的 FA fork 与上游 flash-attention [PR #141](https://github.com/Dao-AILab/flash-attention/pull/141) 对齐，合入最新修复。([链接](https://github.com/vllm-project/vllm/pull/44065))

- **#44044 — MLA decode 路径支持 FP8 KV cache + 分布式 Checkpoint (DCP)** — 解除 MLA 解码路径对 DCP+FP8 KV cache 组合的硬拒绝，DeepSeek 系列模型在分布式场景下的断点续训可用性改善。([链接](https://github.com/vllm-project/vllm/pull/44044))

- **#44082 — 修复 SWA prefix-cache mask 在 EAGLE/MTP 下缓存命中率归零的 bug** — `SlidingWindowManager._cache_block_mask()` 过于激进地裁剪了 EAGLE/MTP 推测解码所需的额外 lookahead block，导致 prefix cache 命中率从正常值降为 0%；本 PR 精确保留该 lookahead block。([链接](https://github.com/vllm-project/vllm/pull/44082))

- **#44069 — 重置 FlashMLA tile metadata 修复 MRV2 + DSV4 + MTP prefill 捕获错误** — Model Runner V2 在使用 DeepSeek-V4 + MTP 时，FlashMLA tile schedule 未在 `forward` 捕获前重置，导致运行时报错；本 PR 修复该初始化时序问题。([链接](https://github.com/vllm-project/vllm/pull/44069))

- **#43990 — Model Runner V2 支持 hybrid + FP8 KVCache 的新分配 KV block 清零** — 将 V1 的 KV block 清零逻辑移植到 V2，防止未初始化内存导致 FP8 KV cache hybrid 模型（如 Qwen3.5）产生 NaN attention 输出。([链接](https://github.com/vllm-project/vllm/pull/43990))

- **#43366 — NIXL KV 连接器支持流水线并行 PD 分离部署** — 在 NIXL 预填充-解码分离路径中加入 pipeline-parallel 支持，使 prefiller 和 decoder 可采用不同的 PP×TP 拓扑（如 PP=2 prefiller + TP=2 decoder）。([链接](https://github.com/vllm-project/vllm/pull/43366))

- **#41968 — 多层 KV cache offloading 新增对象存储作为第二级** — 以 S3 兼容的对象存储作为 KV cache offloading 的第二层（通过 NVIDIA NIXL 访问），驱逐的 KV block 可持久化到远端对象存储，扩展了超长上下文的 KV 容量。([链接](https://github.com/vllm-project/vllm/pull/41968))

- **#42212 — Triton 快速路径优化小批量 CPU→GPU KV block 拷贝** — 针对 `OffloadingConnector` 中小批次 KV block 的 CPU→GPU 传输（`cuMemcpyBatchAsync` 吞吐不足），引入 Triton kernel 替代，端到端 KV offloading 吞吐提升 105–154%。([链接](https://github.com/vllm-project/vllm/pull/42212))

- **#43718 — ROCm DeepSeek-V4 启用 CSA 多流 decode** — 为 ROCm 平台上的 DeepSeek-V4 启用 CSA（Chunked Sparse Attention）多流调度，与 CUDA 路径功能对齐。([链接](https://github.com/vllm-project/vllm/pull/43718))

### Issues 值得关注

- **#43457 — DeepGEMM paged_mqa_logits kernel 在 MLA sparse attention + MTP next_n=3 时触发断言** — `smxx_fp8_fp4_paged_mqa_logits` kernel 在 Hopper 上 next_n=3（即 2 个推测 token）时 assert 失败，将 MTP speculative decoding 限制在 1 token，损失约 25% 可得加速。([链接](https://github.com/vllm-project/vllm/issues/43457))

- **#41063 — DeepGEMM SM 12.x kernel 覆盖缺口追踪（消费级 Blackwell RTX 50/GB10）** — 汇总了阻塞 DeepSeek-V4-Flash 完整推理的 SM12.x dispatch 缺失路径，包括 `sm120_fp8_paged_mqa_logits`（MQA attention）、`fp8_ds_mla` KV-cache dtype 路由和 FP4 attention kernel dispatch。([链接](https://github.com/vllm-project/vllm/issues/41063))

- **#43885 — Qwen3.6 Gated-DeltaNet hybrid attention 在 prefill burst 时 CUDA stream 卡死** — GB10 上 Qwen3.6-27B-FP8 在大批量 prefill 时 GPU 利用率钉死 96% 但实际吞吐为零，指向 hybrid-attention forward pass 的边缘情况。([链接](https://github.com/vllm-project/vllm/issues/43885))

---

## SGLang

### Commits 直推 main

- **[parallel] 支持 moe_dense_tp_size == attn_tp_size 以共享 attention TP 组** — 允许 MoE 稠密层和 attention 层使用相同的 TP 进程组，减少通信开销，PR #23996。([commit 714bcd8](https://github.com/sgl-project/sglang/commit/714bcd84e2426f603da92f97629b6d55f809a60b))

- **[Bugfix] 修复昇腾 NPU CP attention batch size > 1 时的错误** — PR #26705 修复 Context Parallel attention 在华为昇腾 NPU 上 batch > 1 时的逻辑错误。([commit fe4b29d](https://github.com/sgl-project/sglang/commit/fe4b29d3911acc3ec36c410e286791b7915b8d38))

### Open PRs 值得关注

- **#26788 — DeepSeek-V4 DSA 索引器：融合 top-k + 页表变换（k ≤ 2048）** — 为 DeepSeek-V4 的 DSA（Dynamic Sparse Attention）索引器提供一个 JIT 融合 kernel，将 top-k KV 位置选取与页表查询合并为单次 kernel，优化 long-context decode 关键路径。([链接](https://github.com/sgl-project/sglang/pull/26788))

- **#26612 — DP attention 新增 prefix_match 缓存感知负载均衡路由** — 通过前缀哈希将同前缀请求路由到同一 DP rank，RadixCache 命中率提升 5.7× TTFT 加速（对比轮询）。([链接](https://github.com/sgl-project/sglang/pull/26612))

- **#26615 — SWA prefix cache 统一缓存中的窗口感知 LRU 刷新** — 使 SWA（Sliding Window Attention）的 RadixCache LRU 驱逐策略感知滑动窗口边界，窗口外节点可独立驱逐，显著改善 SWA 模型多轮对话的 KV cache 利用率。([链接](https://github.com/sgl-project/sglang/pull/26615))

- **#26703 — 用 numpy 向量化 RadixKey.match 消除 PyLong boxing** — 在 RadixAttention 每次 `match_prefix` / `insert` 树遍历的热路径上，用 numpy 替换逐 token 的 Python 整数比较，减少长共享前缀的 CPU 开销。([链接](https://github.com/sgl-project/sglang/pull/26703))

- **#26599 — SGLang 构建切换至 torch ABI stable FlashAttention-3** — 将 FA3 构建改为使用 torch ABI-stable C++ 接口，提升 FlashAttention-3 的跨版本稳定性。([链接](https://github.com/sgl-project/sglang/pull/26599))

- **#26607 — DeepSeek-V4 PD prefill 不再被 SWA pool 尺寸误限** — 修复 `DeepSeekV4TokenToKVPool` 中 PD 分离 prefill 请求数被 SWA KV pool 大小错误上限的 bug，恢复长上下文 prefill 容量。([链接](https://github.com/sgl-project/sglang/pull/26607))

- **#26203 — 修复 YARN scaling 关闭时 MLA 缩放系数错误** — Mistral/Pixtral 风格配置在 `apply_yarn_scaling=False` 时 MLA attention scale 计算有误，导致 B200 NVFP4 推理精度下降；PR 修复 scale 传递逻辑。([链接](https://github.com/sgl-project/sglang/pull/26203))

- **#26791 — 修复 Gemma4 NVFP4 MoE 默认 attention 后端选错** — `Gemma-4-26B-A4B-NVFP4` 在 SM10X 上错误使用 `trtllm_mha` 导致 MMLU 从 0.622 暴跌至 0.037，PR 将默认后端切换为 `triton`。([链接](https://github.com/sgl-project/sglang/pull/26791))

### Issues 值得关注

- **#26796 — MambaRadixCache.sanity_check() O(N) 全树遍历导致调度器卡死** — `MambaRadixCache` 的合法性检查在每个调度器空闲 tick 无限制地触发完整 radix tree 遍历，在持续多流负载下锁死所有调度进程。([链接](https://github.com/sgl-project/sglang/issues/26796))

---

## TensorRT-LLM

### Commits 直推 main

（今日搜索时段内未发现符合条件的直推 commit）

### Open PRs 值得关注

- **#14618 — FlashInferTrtllmGenAttention 成为默认 decode attention 后端** — 在 Blackwell+（SM90+）上将 FlashInfer decode attention 从 opt-in 改为默认开启，正式取代原有后端作为标准 decode 路径。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14618))

- **#14751 — 支持 DeepSeek-V4 模型（sparse-MLA + sparse KV cache，草稿）** — 为 PyTorch 后端添加 DeepSeek-V4 完整支持，包括 sparse-MLA attention、稀疏 KV cache 管理、compressor/indexer kernel 和 QK-norm 融合算子。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14751))

- **#14767 — 用原生 C++ BlockKeyHasher 替换 disagg 路由中的 Python 哈希循环** — 分离部署编排器中的 KV cache block key 哈希改为 C++ 实现，消除长 prompt 高并发时 asyncio event-loop 瓶颈，显著改善 TTFT。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14767))

- **#14780 — 修复 FlashInfer gdn_prefill SM 版本门控缺失 + MTP draft KV cache budget 计算错误** — 恢复 SM≥90 的 FlashInfer gdn_prefill import 保护（防止 A100 崩溃），同时修正 Mamba hybrid MTP draft 的 KV cache size 核算。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14780))

- **#14779 — 修复滑动窗口 KV pool key 不匹配导致运行时查找失败** — AutoDeploy 的滑动窗口 attention 资源管理器在 `_identify_managed_kv_resources` 中使用未截断的 `sliding_window` 值作为 pool 字典 key，与实际分配时使用的 `min(sliding_window, max_seq_len)` 不一致，导致查找失败。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14779))

- **#14759 — AutoDeploy 支持 StepFun Step-3.7-Flash（混合 Full/SWA GQA）** — 接入 StepFun 198B 稀疏 MoE 模型，实现 mixed full-attention + sliding-window GQA、head-wise attention gate、per-head QK RMSNorm 和分层 partial RoPE 的组合注意力架构。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14759))

- **#14768 — 加固分离部署中 KV cache 传输的生命周期完整性** — 从 #13713 cherry-pick 多项修复，关闭分离服务路径中的 KV block use-after-free 和生命周期完整性漏洞。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14768))

- **#14578 — KVCacheManagerV2 接入 PyExecutor 动态再平衡钩子** — 将 KVCacheManagerV2 自动调优器的 `adjust()` 再平衡钩子接入 PyExecutor 推理循环，支持在不重建 CUDA graph 的前提下动态调整 KV cache pool 大小。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14578))

---

## Blogs & 长文

（今日 24 小时内无新发布博客，以下为近期相关参考）

- **vLLM Blog — FP8 KV-Cache 与 Attention 量化现状（2026-04-22）** — 系统梳理 `--kv-cache-dtype fp8` 的实现细节：FP8 将 QK 和 ScoreV 矩阵乘法全部下沉到 FP8 精度运行，对 memory-bound decode 场景 ITL 显著降低，为 NVFP4 等后续量化路线奠基。([链接](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html))

- **LMSYS Blog — DeepSeek-V4 on SGLang：ShadowRadix prefix caching（2026-04-25）** — 深入介绍 DeepSeek-V4 每层 SWA+C4+C128 的 hybrid attention 结构，以及 SGLang 专为此设计的 ShadowRadix——用虚拟全 token slot 统一三种 attention 类型的 radix 树索引坐标系。([链接](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/))

- **LMSYS Blog — HiSparse：分层内存加速稀疏 Attention（2026-04-10）** — HiSparse 通过层级化内存系统（GPU HBM 热 buffer + Host DRAM 冷存储）主动卸载不活跃的 KV cache 条目，大幅降低 GPU 显存压力，同时保持稀疏 attention 的计算效率。([链接](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/))

---

## 横向观察

今天三个框架都在处理同一个问题：**SWA（滑动窗口注意力）与 prefix/radix cache 系统的整合 bug**。vLLM 有两个并行 PR（#44082、#42784）修复 SWA cache block mask 与 EAGLE/MTP 的冲突；SGLang 有 #26615 修复 SWA 节点的 LRU 驱逐策略、#26607 修复 SWA pool size 对 PD prefill 的误限；TensorRT-LLM 有 #14779 修复 sliding window KV pool key 不匹配。这集中反映了 DeepSeek-V4 等 hybrid-SWA 模型规模化部署时，现有 KV cache 管理抽象与滑动窗口边界语义之间的系统性张力——所有框架都在补丁式解决，尚未有统一的架构方案。
