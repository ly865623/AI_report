# Attention Daily — 2026-06-06

## TL;DR

- **vLLM 新开 NIXL 混合 GQA/MLA KV 传输 PR**：#44583 引入 per-region KV 传输抽象，同一 KV cache group 内可同时存在 GQA（head-sharded）和 MLA（latent KV）层，是 PD 分离架构深化的关键一步。([#44583](https://github.com/vllm-project/vllm/pull/44583))
- **vLLM Triton 注意力 KV-tile 滑窗对齐优化**：#44584 对 sliding-window/chunked attention 的 KV-tile 起点做边界对齐，消除每个 query 末尾一次冗余 KV load/MMA/softmax。([#44584](https://github.com/vllm-project/vllm/pull/44584))
- **TRT-LLM 集中修复 Disaggregated KV 移交 bug**：四个 PR（#15025/#15027/#15032/#15033）同日关闭，修复 disaggregated serving 中 context 节点直接完成请求时 `ctx_request_id=None` 导致的约 1/640 概率 HTTP 500。
- **SGLang 合并两个 MLA KV Pool / EAGLE speculative decoding bugfix**：Kimi-K2.5 EAGLE3 导致 MLATokenToKVPool IndexError（#26726）和 topk>1 时 kv_indices 欠分配（#27338）已修复。([#26726](https://github.com/sgl-project/sglang/pull/26726), [#27338](https://github.com/sgl-project/sglang/pull/27338))
- **TRT-LLM 将 FlashInferTrtllmGenAttention 设为 SM100+ 默认 decode backend**：#14618 把原需环境变量开启的 FlashInfer decode 路径变为 Blackwell 架构的默认选择。([#14618](https://github.com/NVIDIA/TensorRT-LLM/pull/14618))

---

## vLLM

### Merged PRs

- **#42832** [ROCm] 在 RoPE+KV 融合路径上新增 RoPE(q,k) → static Q FP8 量化的编译期融合，减少 ROCm backend kernel launch 开销。([链接](https://github.com/vllm-project/vllm/pull/42832))
- **#44574** 修复 Inductor 不安全 clone 消除 pass 误删 layout-changing `aten.clone`，防止 attention kernel 出现静默数据损坏。([链接](https://github.com/vllm-project/vllm/pull/44574))
- **#44130** 修复 `sequence_parallel_chunk_impl` 在序列长度已整除 tp_size 时返回输入视图而非拷贝，避免违反 chunked attention functional 语义。([链接](https://github.com/vllm-project/vllm/pull/44130))
- **#41968** 为多层 KV cache offloading 新增 objectstore 作为第二级存储后端。([链接](https://github.com/vllm-project/vllm/commit/6a894574bf7b78fe639cb0c5ddf3eed911ea9011))

### Open PRs 值得关注

- **#44583** [NIXL] 引入 per-region KV 传输类，支持同一 KV group 内混合 GQA（SPLIT）和 MLA（REPLICATE 潜变量 KV）的 PD 分离传输。([链接](https://github.com/vllm-project/vllm/pull/44583))
- **#44584** [Triton] unified attention kernel 中对 sliding-window/chunked 做 KV-tile 起始边界对齐，消去每次查询末尾一次冗余 tile 遍历。([链接](https://github.com/vllm-project/vllm/pull/44584))
- **#44699** 将 DeepSeek V4 和 V3.2 的 Sparse MLA 元数据处理路径解耦，允许两个模型独立演进 attention 元数据。([链接](https://github.com/vllm-project/vllm/pull/44699))
- **#38476** 为 SM80/SM121 新增基于 Triton 的 `TRITON_MLA_SPARSE` 后端，覆盖不支持 FlashMLA-Sparse 的硬件。([链接](https://github.com/vllm-project/vllm/pull/38476))
- **#43306** [ROCm][DSv4] 用手写 HIP kernel（gfx950 MFMA）替换 Triton 版稀疏注意力 decode kernel，针对 DeepSeek V4 MLA。([链接](https://github.com/vllm-project/vllm/pull/43306))
- **#44602** 修复 Anthropic 格式多轮对话中内联 system 消息合并后改变对话前缀、破坏 prefix cache 命中率的回归。([链接](https://github.com/vllm-project/vllm/pull/44602))

### Open Issues 值得关注

- **#44223** [RFC] Semantic KV Cache Reuse Interface：提出语义层面的 KV cache 复用接口，允许应用层精确控制跨请求的 KV 重用策略。([链接](https://github.com/vllm-project/vllm/issues/44223))

---

## SGLang

### Merged PRs

- **#26726** 修复 Kimi-K2.5 EAGLE3 在 `num_nextn_predict_layers=0` 时触发 `MLATokenToKVPool.set_mla_kv_buffer` IndexError 崩溃。([链接](https://github.com/sgl-project/sglang/pull/26726))
- **#27338** 修复 EAGLE topk>1 时多步骤 draft CUDA graph 的 `kv_indices` 缓冲区欠分配（遗漏 topk 因子），防止静默内存越界。([链接](https://github.com/sgl-project/sglang/pull/27338))
- **#27166** 重新落地 DeepSeek-V3/32 NextN = 2/4 多步投机解码支持。([链接](https://github.com/sgl-project/sglang/pull/27166))

### Commits 直推 main

- `57909f7` [PD] 修复 prefill 被中止时未通知正在进行的 prefill 导致 KV cache 数据损坏（#27372）。([链接](https://github.com/sgl-project/sglang/commit/57909f731b0fb325f0313946cf358a23fbe0fd00))

### Open PRs 值得关注

- **#27402** 在 chunked prefill 后主动释放滑出 SWA 窗口的 KV slot，限制长上下文请求的 SWA KV pool 峰值。([链接](https://github.com/sgl-project/sglang/pull/27402))
- **#27343** 修复 `fa_skip_kv_cache` FlashAttention-3 快路径在分段 CUDA graph 下产生约 40% NaN 输出的问题。([链接](https://github.com/sgl-project/sglang/pull/27343))
- **#26639** [AMD] 为 ROCm（MI355X）开启 HiSparse 稀疏注意力，支持 FP8/BF16 KV cache，TileLang 作为默认后端。([链接](https://github.com/sgl-project/sglang/pull/26639))
- **#23402** 重新引入 FlashInfer fused all-reduce + 残差 + RMSNorm 的 MNNVL backend，修复与分段 CUDA graph 的兼容性问题。([链接](https://github.com/sgl-project/sglang/pull/23402))

### Open Issues 值得关注

- **#27384** DeepSeek-V4-Flash 在 B300（sm_103）上 `flash_mla_sparse_fwd` 触发 device-side assert，影响 Blackwell 稀疏 MLA 推理。([链接](https://github.com/sgl-project/sglang/issues/27384))
- **#27367** Triton MLA decode attention 在 EAGLE 投机解码且 KV 维度非对称时崩溃。([链接](https://github.com/sgl-project/sglang/issues/27367))

---

## TensorRT-LLM

### Merged PRs

- **#14906** [AutoDeploy] 修复非滑窗模型被错误映射到 sliding-window attention 的 bug，将 KV 窗口 normalize 回 full attention。([链接](https://github.com/NVIDIA/TensorRT-LLM/commit/df2d5b93cdda6c8d8743b5b7909317299dcd952f))
- **#15025 / #15027 / #15032 / #15033** 集中修复 disaggregated serving 中 context 节点直接完成请求（EOS）时 `ctx_request_id=None` 导致的 HTTP 500（nvbugs/6245861），已在 DeepSeek-R1-FP4 + MTP3 + NIXL 配置下验证。

### Open PRs 值得关注

- **#14618** 将 `FlashInferTrtllmGenAttention` 设为 SM100+（Blackwell）默认 decode 注意力后端，原先需环境变量开启。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14618))
- **#14706** 在 dev container 中加入 FlashAttention-4（v4.0.0b11）安装步骤，FA4 正式进入 TRT-LLM 开发环境。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14706))
- **#14057** 为 AutoDeploy backend 新增 disaggregated serving 支持，通过接入 `KvCacheTransceiver` 实现 context → generation 节点的 KV cache 传输。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14057))
- **#14876** 为 disaggregated serving 新增 beam search 支持，KV 传输元数据携带 per-beam block-id 列表与 beam scores。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14876))
- **#14851** 为 trtllm-gen FMHA JIT kernel 新增 warmup pass，预编译常用 kernel shape，消除首请求延迟尖峰。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14851))

### Open Issues 值得关注

- **#10241** 提议在 `trtllm-gen` 中为 SM120 新增 NVFP4 KV cache 支持，进一步压缩 Blackwell 上的 KV 显存占用。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/10241))

---

## Blogs & 长文

（今日检索周期内未发现 blog.vllm.ai、lmsys.org/blog 或 developer.nvidia.com/blog 有与 attention 直接相关的新文章发布。）

---

## 横向观察

**Disaggregated KV 传输稳定性成今日最高优先级**：vLLM 推进 NIXL 混合 GQA/MLA 跨 region 传输（#44583）和 PP 支持（#43366），TRT-LLM 四个 PR 同日修复 disagg serving 的 ctx 移交边界 bug，SGLang 修复 abort 时 KV cache 数据损坏（commit #27372）。三家同步在 disaggregated serving 可靠性上加力。

**稀疏 MLA 进入多硬件扩展阶段**：vLLM 同时推进 ROCm HIP kernel（#43306）和 Triton 通用后端（#38476）；SGLang 为 ROCm MI355X 开启 HiSparse（#26639）同时追踪 B300 的 sparse MLA 设备端断言（#27384）。稀疏 MLA 从 NVIDIA Hopper 独占向 AMD ROCm 和 Blackwell 全面扩展。
