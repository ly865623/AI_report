# Attention Daily — 2026-06-03

## TL;DR

- **vLLM PR #44365**：将 DeepSeek V4 fused MLA、自定义 all-reduce、MiniMax reduce-RMS 及 MXFP8 MoE 一并迁移至 libtorch stable ABI，是 MLA kernel 路径的重要基础设施升级。([链接](https://github.com/vllm-project/vllm/pull/44365))
- **vLLM PR #43447**：为 DeepSeekV4 的滑窗 KV cache 实现"选择性前缀保留"策略，允许在 sliding-window 约束下仍享受 prefix caching 加速。([链接](https://github.com/vllm-project/vllm/pull/43447))
- **SGLang PR #26623（已关闭）**：修复 hybrid linear attention 将普通 RadixAttention linear 层错误路由的 bug，直接影响混合注意力模型的正确性。([链接](https://github.com/sgl-project/sglang/pull/26623))
- **TensorRT-LLM PR #14200**：为 Eagle3 speculative decode 启用 sliding window attention，推进长上下文场景下投机解码的可用性。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14200))
- **TensorRT-LLM Issue #14575**：详细记录 GB10/sm_121a 上 MTP 路径的三重故障链：CUTLASS sm_120 grouped-GEMM 初始化失败 → SMEM 超限 → Triton fallback 生成 `.rs` PTX 被 PTXAS 拒绝，目前 sm_121a 上 MTP 不可用。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/14575))
- **NVIDIA Blackwell Ultra MLPerf**（博客，2026-06 初）：Blackwell Ultra 在 DeepSeek-R1 上以 NVFP4+FP8 KV cache 实现最高 1.4× 单卡吞吐，attention block 因 SFU 升级获约 1.3× 加速。([链接](https://developer.nvidia.com/blog/nvidia-blackwell-ultra-sets-new-inference-records-in-mlperf-debut/))

---

## vLLM

### Merged PRs

- **#44308** [ROCm] 修复 AITER RMSNormQuantFusion 在 Kimi-Linear 模型上的问题，与 KV 路径上的 ROCm 融合 kernel 相关。([链接](https://github.com/vllm-project/vllm/pull/44308))

### Open PRs 值得关注

- **#44365** 将 DeepSeek V4 fused MLA kernel、自定义 all-reduce、MiniMax reduce-RMS 和 MXFP8 MoE 一并迁移至 libtorch stable ABI（系列第 10 步）。这是 vLLM 推进 kernel 二进制稳定性的关键节点，MLA 计算路径将受益于更好的跨版本兼容性。([链接](https://github.com/vllm-project/vllm/pull/44365))
- **#44362** [NIXL] 引入 CacheLayout meta-tensor 抽象，用于 KV cache descriptor 生成，为 NIXL KV 连接器提供统一的 cache 布局描述接口。([链接](https://github.com/vllm-project/vllm/pull/44362))
- **#44357** 将 `find_longest_cache_hit` 分解为可组合的"hittable-array pipeline"，对 prefix cache 命中逻辑进行架构级解耦，提升可测试性和扩展性。([链接](https://github.com/vllm-project/vllm/pull/44357))
- **#43447** [Prefix Caching] 为 DeepSeekV4 的 sliding-window KV cache 实现选择性前缀保留：在窗口约束下识别并保留仍有效的 prefix 块，避免缓存命中率大幅下滑。([链接](https://github.com/vllm-project/vllm/pull/43447))
- **#43232** 新增 XQA（Extended Query Attention）decode kernel，专为解码阶段 attention 计算优化，有望提升长序列下的 decode 吞吐。([链接](https://github.com/vllm-project/vllm/pull/43232))
- **#43134** 将 cumem allocator 设为 KV cache 的默认内存分配器，改善显存碎片化问题。([链接](https://github.com/vllm-project/vllm/pull/43134))
- **#42832** [ROCm] 在 fused RoPE+KV 路径上融合 RoPE 与静态 Q FP8 量化，减少 attention 前的额外 kernel launch。([链接](https://github.com/vllm-project/vllm/pull/42832))
- **#42374** [WIP] 标准化 KV layout，计划统一各 backend 的 KV tensor 存储格式，为多 backend 互操作打基础。([链接](https://github.com/vllm-project/vllm/pull/42374))

### Open Issues 值得关注

- **#44276** [RFC] Model customized KVCache Planning：提案允许模型自定义 KV cache 规划策略，今日有新活动。([链接](https://github.com/vllm-project/vllm/issues/44276))
- **#42449** [RFC] Attention Backend 架构大重构：今日再次更新，该 RFC 拟系统性清理 FlashAttention / FlashInfer / xformers 多 backend 耦合，落地影响范围极大。([链接](https://github.com/vllm-project/vllm/issues/42449))
- **#43888** MLA 在 chunked prefill 下，使用量化 `ColumnParallelLinear` 时 `kv_b_proj.weight.dtype` 抛 AttributeError，影响 DeepSeek 系列模型的 FP8 chunked prefill。([链接](https://github.com/vllm-project/vllm/issues/43888))
- **#44250** 外部 KV cache key 未包含 LoRA 身份信息，导致不同 adapter 之间可能产生错误的跨适配器 KV 命中，为安全性/正确性 bug。([链接](https://github.com/vllm-project/vllm/issues/44250))

---

## SGLang

### Merged / Closed PRs

- **#26623**（已关闭）修复 hybrid linear attention 将普通 RadixAttention linear 层错误路由至 full attention backend 的 bug（影响 Ring-2.5-1T 等混合模型），是正确性关键修复。([链接](https://github.com/sgl-project/sglang/pull/26623))
- **#26643**（已关闭）修复 FlashInfer dispatcher workspace 大小计算错误及 `set_dp_buffer_len` 问题，影响数据并行场景下 FlashInfer 后端稳定性。([链接](https://github.com/sgl-project/sglang/pull/26643))

### Open PRs 值得关注

- **#27091** 统一 full attention → SWA（Sliding Window Attention）的索引转换逻辑，移入 `init_forward_metadata`，并删除冗余 pool cache，减少 SWA 路径的状态分散。([链接](https://github.com/sgl-project/sglang/pull/27091))
- **#27093** mori PD（prefill-decode disaggregation）修复：修正嵌套 state metadata、per-layer `kv_item_len` 计算及 DSV4 pool page alignment，保证 disaggregated serving 中 KV 传输的正确性。([链接](https://github.com/sgl-project/sglang/pull/27093))
- **#25418** 集成 `flash_mla_sparse_fwd`：将 FlashMLA 的稀疏前向 kernel 接入 SGLang，为 MLA + sparse attention 联合优化铺路。([链接](https://github.com/sgl-project/sglang/pull/25418))
- **#25195** [实验性] 为 DeepSeek V4 DP attention 实现 breakable CUDA graph：允许在 DP attention 路径中打断 CUDA graph，提升灵活性。([链接](https://github.com/sgl-project/sglang/pull/25195))

### Open Issues 值得关注

- **#21542**（已关闭）[RFC] HiCache retention slots：今日有更新，HiCache 是 SGLang 的 prefix cache 机制，retention slots 提案旨在更精细地控制 host 侧 KV cache 的保留策略。([链接](https://github.com/sgl-project/sglang/issues/21542))
- **#26975** HiCache host 命中时返回错误的 `routed_experts` 行数，导致 MoE+prefix-cache 场景下的正确性问题。([链接](https://github.com/sgl-project/sglang/issues/26975))
- **#27007** [Bug] FrozenKVMTPVerifyInput 缺少 `merge_batch` 处理，在 tool calls / stop sequence 场景下服务崩溃，影响 MTP（Multi-Token Prediction）路径稳定性。([链接](https://github.com/sgl-project/sglang/issues/27007))

---

## TensorRT-LLM

### Merged PRs

- **#14801**（已合并，2026-06-03）以 Cutlass backend 实现 per-expert LoRA 支持，间接影响 MoE attention 路径中的 LoRA 计算。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14801))

### Open PRs 值得关注

- **#14851** 为 trtllm-gen FMHA（Fused Multi-Head Attention）JIT kernel 添加 warmup 步骤，避免首次推理时因 JIT 编译导致的延迟尖峰。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14851))
- **#14806** 将 KV cache block-hash 链暴露给 KV cache connector，使外部 connector 可感知 block 的内容哈希，为跨节点 prefix sharing 提供基础。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14806))
- **#14578** KVCacheManagerV2：为 PyExecutor 接入 rebalance hook，允许在运行时动态调整 KV cache 的 block 分布。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14578))
- **#14200** 为 Eagle3 speculative decode 启用 sliding window attention：Eagle3 草稿模型现在可以使用 SWA，提升长上下文下投机解码的效率。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14200))
- **#13944** VisualGen：Attention2D + Ulysses 序列并行 & 多 GPU LPIPS 评估，探索 2D 空间注意力在视觉生成中的多卡扩展方案。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/13944))

### Open Issues 值得关注

- **#14575** [关键] GB10/sm_121a 上，MTP 路径触发三重故障链：① CUTLASS sm_120 grouped-GEMM 初始化失败；② MTP shape 下 SMEM 超出 GPU 限制；③ Triton fallback 生成含 `.rs`（随机舍入）特性的 PTX，PTXAS 拒绝 `sm_121a` target。当前 sm_121a 上 MTP 不可用，是 GB10 部署的重大阻塞。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/14575))
- **#14500** GB10/sm_121a 上 `rc15` 冷启动时在 fused_moe/quantization.py 挂起（rc12 正常），与 KV cache dtype fp8 + chunked prefill 配置相关，目前有社区 patch 可绕过。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/14500))
- **#13939**（已关闭/已修复）MLA fallback 将 `kv_cache_config.enable_block_reuse` 置 False，但未同步更新 attention runtime 的 `cache_reuse` 标志，造成 KV manager 与 attention 运行时状态分裂，今日标记为已完成。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/13939))

---

## Blogs & 长文

- **vLLM on the DGX Spark**（2026-06-01）— 介绍 vLLM 的 PagedAttention KV cache 管理在 GB10 Grace Blackwell SoC（CPU+GPU 统一内存）上的运行方式，包含 `--gpu-memory-utilization` 等配置调优，验证 NVFP4 200B 模型本地部署可行性。[链接](https://vllm.ai/blog/2026-06-01-vllm-dgx-spark)

- **NVIDIA Blackwell Ultra Sets New Inference Records in MLPerf**（2026-06 初）— Blackwell Ultra 在 MLPerf Inference v5.1 中以 DeepSeek-R1（671B MoE）为目标，利用 NVFP4 加速、FP8 KV cache 及 disaggregated prefill/decode，对比 GB200 NVL72 实现单卡最高 1.4× 吞吐提升，attention block 本身因 SFU 升级获得约 1.3× 加速。[链接](https://developer.nvidia.com/blog/nvidia-blackwell-ultra-sets-new-inference-records-in-mlperf-debut/)

- **Making Softmax More Efficient with NVIDIA Blackwell Ultra**（2026-06 初）— Blackwell Ultra 倍增 SFU 指数运算吞吐，直接加速 attention kernel 内的 softmax 步骤，并引入 LDTM.STAT 硬件卸载、cuDNN softmax 融合及 NVFP4 KVCache 协同设计，防止 attention block 成为新瓶颈。[链接](https://developer.nvidia.com/blog/making-softmax-more-efficient-with-nvidia-blackwell-ultra/)

---

## 横向观察

三个框架今日均有围绕 **DeepSeek V4 + sliding-window KV cache** 的动态：vLLM 正在为其设计选择性 prefix 保留策略（#43447），SGLang 在统一 SWA 索引转换路径（#27091），TensorRT-LLM 在 Eagle3 投机解码中引入 SWA 支持（#14200）。这反映出滑窗注意力与 prefix caching 的兼容性问题正成为三家共同面对的工程挑战——DeepSeekV4 系列的普及直接推动了这一方向的集中投入。

此外，**MLA 的 KV cache 运行时正确性** 今日在两个框架出现问题：vLLM 存在 chunked prefill 下 MLA `kv_b_proj` 的 dtype bug（#43888），TensorRT-LLM 存在 MLA fallback 状态不同步 bug（#13939，今日修复）。结合 NVIDIA 博客展示的 Blackwell Ultra 对 FP8 KV cache 和 attention softmax 的持续硬件级加速，三家正处于"硬件能力快速跃升、软件实现边界条件密集暴露"的交汇期。
