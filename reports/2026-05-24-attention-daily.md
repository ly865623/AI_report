# Attention Daily — 2026-05-24

## TL;DR

- **SGLang 高产日**：24 小时内合并 8 个 attention 相关 PR，亮点是首次实现 MLA prefill 的 Context Parallelism（[#23292](https://github.com/sgl-project/sglang/pull/23292)），以及经历"merge → revert → reland"波折的 CUDA graph 跨 attention backend 统一重构。
- **vLLM 推进 consumer Blackwell（SM120）上的 sparse MLA**：[#43477](https://github.com/vllm-project/vllm/pull/43477) 将 DSv4 sparse MLA 路由到 FlashInfer SM120 wrapper，[#42856](https://github.com/vllm-project/vllm/pull/42856) 同步修复 RTX 5090/PRO 6000 上的 OOM 问题。
- **vLLM 新增 prefix-cache 感知的 DP 路由**（[#43483](https://github.com/vllm-project/vllm/pull/43483)）：通过 prompt block hash 将请求路由到最可能命中前缀 KV 的 DP engine，多引擎部署下降低 KV miss 率。
- **TensorRT-LLM 多线并进**：FlashInfer MLA 后端（[#13428](https://github.com/NVIDIA/TensorRT-LLM/pull/13428)）、DSv4 FP8 sparse-MLA bug 修复（[#14480](https://github.com/NVIDIA/TensorRT-LLM/pull/14480)）、以及 SWA 窗口未传递 FMHA kernel 的正确性漏洞（[#13719](https://github.com/NVIDIA/TensorRT-LLM/pull/13719)）同时在推进。
- **arXiv 新论文**：FlashMLA-ETAP 展示 H20 GPU 上 MLA 的高效转置注意力流水线（[2506.01969](https://arxiv.org/pdf/2506.01969)）；GQLA 提出 GQA+MLA 融合方案（[2605.15250](https://arxiv.org/html/2605.15250)）。

---

## vLLM

### Merged PRs

- **#43433** — 修复外部 KV Connector 异步释放时调度器提前退出的死锁：确保 pending KV block cleanup 完成前调度器保持存活 [[link]](https://github.com/vllm-project/vllm/pull/43433) *(merged 2026-05-23)*
- **#43392** — 为 MooncakeStore KV connector 添加命中率、加载/存储延迟等遥测指标，与 P2P connector 监控能力对齐 [[link]](https://github.com/vllm-project/vllm/pull/43392) *(merged 2026-05-23)*
- **#42787** — 修复 FlashInfer 作为 Qwen2.5-VL 视觉编码器 attention backend 时的崩溃，正确传播 FlashInfer metadata 至 vision encoder attention 路径 [[link]](https://github.com/vllm-project/vllm/pull/42787) *(merged 2026-05-23)*

### Open PRs / Issues 值得关注

- **#43483** — 引入 `--data-parallel-prefix-cache-lb` 标志，通过 prompt block hash 路由请求到最可能持有前缀 KV 的 DP engine [[link]](https://github.com/vllm-project/vllm/pull/43483)
- **#43477** *(draft)* — 将 DSv4 sparse MLA 接入 FlashInfer SM120 wrapper，并添加 GLM-5.1 SM120 支持，面向消费级 Blackwell GPU（RTX 5090 等）[[link]](https://github.com/vllm-project/vllm/pull/43477)
- **#42856** — 缩减 `indexer.py` 和 `flashmla_sparse.py` 中为 H200 140 GiB 设计的 workspace，修复 RTX 5090（95 GiB）上 sparse MLA 的 OOM 问题 [[link]](https://github.com/vllm-project/vllm/pull/42856)
- **#43142** — 扩展 KV offloading connector 支持 DSv4 的多 block size KV cache 布局 [[link]](https://github.com/vllm-project/vllm/pull/43142)
- **#38888** — 为 Qwen VL 添加基于 ViT attention 列和得分的图像 token 剪枝（`--image-pruning-rate`），降低视觉-语言模型的 KV cache 压力 [[link]](https://github.com/vllm-project/vllm/pull/38888)
- **#41495** — 修复 Mamba/attention 混合模型（Qwen3.5/GDN）中 Mamba state 被错误计入 attention KV capacity 导致的 tensor sizing 错误 [[link]](https://github.com/vllm-project/vllm/pull/41495)

---

## SGLang

### Merged PRs

- **#23292** — 实现 MLA prefill 的 Context Parallelism，首次支持 DeepSeek 风格 MLA prefill 阶段的多卡并行 [[link]](https://github.com/sgl-project/sglang/pull/23292) *(merged 2026-05-23)*
- **#26134** — 将各 attention backend 重复的 CUDA graph capture/replay 初始化逻辑统一到基类帮助方法中（后被回滚）[[link]](https://github.com/sgl-project/sglang/pull/26134) *(merged 2026-05-23)*
- **#26166** — 紧急回滚 #26134，因与 SWA triton_backend 修复存在冲突 [[link]](https://github.com/sgl-project/sglang/pull/26166) *(merged 2026-05-23)*
- **#26152** — 修复 `SWAKVPool.translate_loc_from_full_to_swa` 中 per-batch memoization cache 在 loc tensor 变化时触发误报警告的 bug [[link]](https://github.com/sgl-project/sglang/pull/26152) *(merged 2026-05-23)*
- **#26170** — 修复 tokenspeed MLA attention kernel JIT 编译的 broken import 路径 [[link]](https://github.com/sgl-project/sglang/pull/26170) *(merged 2026-05-23)*
- **#25925** — 使 TRT-LLM MHA kernel 能参与 speculative decoding 的 overlap plan stream，修复 draft-independent causal attention 的 seq_lens/page_table metadata [[link]](https://github.com/sgl-project/sglang/pull/25925) *(merged 2026-05-23)*
- **#25898** — 修复 AMD DSv4 两个运行时崩溃：SWA `translate_from_swa_loc_to_state_loc()` 除零 + fused_softmax_pool_triton import 失败 [[link]](https://github.com/sgl-project/sglang/pull/25898) *(merged 2026-05-23)*
- **#24587** — 修复 ROCm aiter attention backend 在 `page_size > 1` 时的 KV 索引越界，影响 MI300X [[link]](https://github.com/sgl-project/sglang/pull/24587) *(merged 2026-05-23)*

### Open PRs 值得关注

- **#26168** — 在 SWA 冲突修复后重新 apply CUDA graph attention backend 统一重构（#26134 的 reland）[[link]](https://github.com/sgl-project/sglang/pull/26168)
- **#26162** — 将 CUDA graph 统一系列扩展到 DSv4 两种 backend、FlashInfer MLA 和 DSv4 Sparse Attention [[link]](https://github.com/sgl-project/sglang/pull/26162)
- **#23515** — PD disaggregation 模式下将逐层 KV cache RDMA 传输与 GPU prefill 计算重叠，减少长提示的 TTFT [[link]](https://github.com/sgl-project/sglang/pull/23515)
- **#26187** — 修复 LFM2/LFM2-MoE attention 层静默忽略 YARN RoPE scaling 的 bug（transformers v5 将 `rope_scaling` 改为 `rope_parameters`）[[link]](https://github.com/sgl-project/sglang/pull/26187)
- **#26133** — 修复 DSv2 MLA attention 在 padded forward batches 下的数值正确性和吞吐量回归 [[link]](https://github.com/sgl-project/sglang/pull/26133)
- **#26161** — 将 HiSparse sparse attention 与 UnifiedRadixCache/HiCache 集成，使 HiSparse 激活时可命中 host prefix KV cache [[link]](https://github.com/sgl-project/sglang/pull/26161)

---

## TensorRT-LLM

*今日查询窗口内无 merged PR，以下均为 open 状态*

### Open PRs 值得关注

- **#13428** — 新增 FlashInfer MLA attention backend，生成阶段用 `BatchMLAPagedAttentionWrapper`，prefill 阶段用 `BatchPrefillWithRaggedKVCacheWrapper` [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/13428)
- **#14480** — 修复 DSv4 FP8 量化的 sparse-MLA context 分支中 `quant_q_buffer`、量化 scale 和 BMM scale 未赋值导致的静默正确性错误 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14480)
- **#13719** — 修复 V2 KV cache 的 SWA prefix-aware reuse 路径：KV block 正确失效但 FMHA kernel 从未获知窗口大小，输出 attention 结果错误 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/13719)
- **#12947** — 将 SkipSoftmax（BLASST）稀疏 attention kernel 接入视觉生成 pipeline，引入可扩展的 `BaseSparseAttentionConfig` [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/12947)
- **#14060** — 为混合 Mamba/attention 模型启用 disagg serving + block reuse，新增 CUDA kernel 处理 TP 不匹配的 RNN state split/concat，并扩展 prefix caching 到 attention + Mamba 层 [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14060)
- **#14194** — 废弃 AutoDeploy 中旧版非 paged Triton attention，将 Gemma 4 等配置统一到 paged KV cache + two-stage flash-decoding Triton backend [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14194)
- **#14481** — 修复 `enable_attention_dp=True` 下 per-rank 活跃请求数仅有断言校验而未实际 cap 的溢出 bug [[link]](https://github.com/NVIDIA/TensorRT-LLM/pull/14481)

---

## Blogs & 长文

- **Accelerating Long-Context Inference with Skip Softmax in TensorRT-LLM** — NVIDIA 介绍 SkipSoftmax 稀疏 attention：比较 block 局部最大 logit 与全局 running max，跳过低贡献 block 的 softmax+BMM2；Hopper/Blackwell 上 TTFT 和 TPOT 最高提升 1.4× [[link]](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)
- **DeepSeek-V4 on Day 0 with SGLang** — SGLang 集成更新版 FlashMLA 接口，将 SWA 与完整 attention 融合为单 kernel 调用以支持 DSv4 混合 attention 架构 [[link]](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)
- **NVIDIA TensorRT-LLM Multiblock Attention Boosts Throughput 3×+** — TRT-LLM 将 decode 阶段 attention 拆分为小 block 并分发至全部 GPU SM，最大化自回归解码 SM 利用率，H200 长序列吞吐提升 3×+ [[link]](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-multiblock-attention-boosts-throughput-by-more-than-3x-for-long-sequence-lengths-on-nvidia-hgx-h200/)
- **FlashMLA-ETAP: Efficient Transpose Attention Pipeline for MLA on H20 GPUs**（arXiv 2506.01969）— 针对 DeepSeek-R1 671B 在 H20 GPU 上的 MLA 推理，设计转置注意力流水线以提升 H20 的 HBM 带宽利用率 [[link]](https://arxiv.org/pdf/2506.01969)
- **GQLA: Group-Query Latent Attention**（arXiv 2605.15250）— 提出 GQA 与 MLA 融合的混合注意力方案，在内存效率与计算密度间取得硬件自适应的平衡 [[link]](https://arxiv.org/html/2605.15250)

---

## 横向观察

三个框架今日均在高强度推进 **MLA + consumer Blackwell（SM120）适配**：vLLM 修复 sparse MLA workspace OOM 并接入 FlashInfer SM120；SGLang 合并 MLA Context Parallelism，同时在 CUDA graph 层统一所有 attention backend 的 forward metadata 接口；TensorRT-LLM 正在集成 FlashInfer MLA backend 并修复 FP8 sparse-MLA 量化 bug。另一个值得注意的共性问题是 **SWA 在 paged KV cache 环境下的正确性**：SGLang 当天修复了 SWA loc-translation cache 的误报，TensorRT-LLM 修复了 V2 KV cache SWA 窗口未传达 FMHA kernel 的漏洞——两者都是"KV block 层面已正确处理但 attention kernel 层面未同步"的同类 bug，说明 SWA + paged KV 的交叉场景仍是高发错误区。
