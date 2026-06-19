# Attention Daily — 2026-06-19

## TL;DR
- **TRT-LLM #15204 已合并**：重构 PyTorch attention 路径，FlashInfer、cuDNN、TRTLLM-Gen 成为可插拔 FMHA 后端，是架构层面的重大变动。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15204)
- **SGLang #28421 已合并**：CP v2 zigzag 策略正式落地，FlashAttention 下上下文并行分割效率提升，Qwen3 系列直接受益。[链接](https://github.com/sgl-project/sglang/pull/28421)
- **vLLM #46035 开放**：AMD MI300X 上针对 MiniMax-M3 的 block-sparse GQA Triton kernel 双路优化，prefill 提速 1.1–2.5×，decode 最高 2.8×。[链接](https://github.com/vllm-project/vllm/pull/46035)
- **vLLM 与 TRT-LLM 同日推进 MiniMax-M3 sparse attention 支持**：vLLM #46035（ROCm kernel）+ TRT-LLM #15292（PyTorch 后端），两框架同步跟进。
- **vLLM #42699 活跃讨论**：prefix cache 命中路径与全量重算路径输出不一致的正确性 Bug，影响所有依赖确定性推理的场景。[链接](https://github.com/vllm-project/vllm/issues/42699)

---

## vLLM

### Merged PRs
- **#45706** [ROCm][Spec Decode] 修复 probabilistic draft 测试中 attention 后端参数传递错误，ROCm 上推测解码测试恢复正常。[链接](https://github.com/vllm-project/vllm/commit/e2352c29743aeec4a2dafc66c4fdd0e10b37072e)
- **#45758** [XPU] 修复 Triton attention 后端对 XPU 设备误用 CUDA compute capability 检查导致 fp8/bf16 dtype 被错误拒绝。[链接](https://github.com/vllm-project/vllm/pull/45758)

### Open PRs 值得关注
- **#46035** [ROCm][Perf] 面向 MiniMax-M3 的两个独立 Triton kernel 优化：`_gqa_sparse_fwd_kernel`（prefill block-sparse GQA，1.1–2.5×）和 `_decode_index_score_kernel`（decode 索引，~2.8×），针对 AMD MI300X (gfx942)。[链接](https://github.com/vllm-project/vllm/pull/46035)
- **#44044** [Feature] MLA decode 路径正式支持 DCP + FP8 KV cache 组合，解除此前的硬拒绝限制，允许 MLA decode 直接 all-gather 已量化的 FP8 KV 张量。[链接](https://github.com/vllm-project/vllm/pull/44044)
- **#45798** [ROCm][MLA] 新增 `MLARoPEKVCacheCatFusionPass` 图改写 Pass，将 RoPE 应用与 MLA KV-cache 写入融合为单个 AITER Triton kernel，减少 ROCm 上的内存带宽压力。[链接](https://github.com/vllm-project/vllm/pull/45798)
- **#44455** [KV-Cache Layout Refactor 2/N] 跨 attention 后端（含 FlashInfer）将 K/V 张量 pack 进 content 维度，是 RFC #42082 KV cache 布局统一化的关键一步。[链接](https://github.com/vllm-project/vllm/pull/44455)
- **#46032 + #46104** 同时推进 Sliding Window Attention 在推测解码中的支持：#46032 修复 SWA draft 模型的 KV cache 块分配；#46104 为 DFlash 添加 causal+SWA 混合支持，为 MiMo 系列铺路。[#46032](https://github.com/vllm-project/vllm/pull/46032) [#46104](https://github.com/vllm-project/vllm/pull/46104)
- **#45829** TRITON_ATTN 后端扩展支持 SM75–SM88（Turing/Ampere）上的 `--kv-cache-dtype fp8`，补齐非 Hopper 硬件的 FP8 KV cache 覆盖。[链接](https://github.com/vllm-project/vllm/pull/45829)
- **#45181** [Spec Decode] 为 DFlash 风格推测解码解决 draft/target 模型 KV page size 不一致问题，新增 padding fallback 和 FlashInfer 路径支持。[链接](https://github.com/vllm-project/vllm/pull/45181)

### Issues 值得关注
- **#42699** Prefix cache 命中路径与全量重算路径产生不同 greedy 输出——同样 prompt、相同设置下两条路径答案不一致，属于 KV prefix caching 正确性回归，高优先级。[链接](https://github.com/vllm-project/vllm/issues/42699)
- **#46105** [Tracking] DFlash Bring-Up Tracker：集中追踪 SWA+混合 KV page size+多后端适配等阻塞项，是 vLLM 推测解码近期演进的总线索。[链接](https://github.com/vllm-project/vllm/issues/46105)
- **#46097** MiniMax-M2.7 多节点 TP=4 环境下，同时启用 FlashInfer + prefix caching + chunked prefill 时触发 NCCL deadlock，指向三者交互中的竞态 Bug。[链接](https://github.com/vllm-project/vllm/issues/46097)

---

## SGLang

### Merged PRs
- **#28421** [CP v2] 实现 zigzag Context Parallelism 策略（由 `SGLANG_ENABLE_CP_V2=1` 开关），通过序列交错分片让 FlashAttention 在长上下文 Qwen3 推理中更均衡地利用 CP 槽位。[链接](https://github.com/sgl-project/sglang/pull/28421)
- **#28346** 为 Nemotron 模型在 MNNVL（多节点 NVLink）路径上启用 FlashInfer allreduce 融合，减少 collective 开销。[链接](https://github.com/sgl-project/sglang/pull/28346)
- **#28579** hybrid linear attention 后端的推测解码完全重叠（fully overlap）：prefill 与 draft verify 阶段异步化，针对含线性 attention 层的混合架构。[链接](https://github.com/sgl-project/sglang/commit/241173724484767d151320485ca74754e36738a6)
- **#28559** 修复推测解码的 draft worker 错误覆盖 target 的 attention 后端配置，导致 target 使用错误后端的正确性 Bug。[链接](https://github.com/sgl-project/sglang/commit/fa71064147a16b3710755a520f1257323c99b459)
- **#27793** AMD gfx950（MI350X/MI355X）上调优 extend attention（prefill 扩展）的 block size，专门针对 head_dim > 128 的配置。[链接](https://github.com/sgl-project/sglang/commit/c1067f88d6970562525d0385b80c7916aa8ea2a8)

### Open PRs 值得关注
- **#28468** [Unified HiCache] 修复 HiCache write_back 在 SWA 场景下的两个 Bug：缓存命中率计算错误 + host 侧 use-after-free，并补充 SWA + RadixAttention 交互的回归测试。[链接](https://github.com/sgl-project/sglang/pull/28468)
- **#27382** [AMD][Perf] 为 EAGLE/NEXTN target-verify 的 Triton 后端引入 split-KV flash-decode，将原本串行的 prefix KV 循环并行化，有效降低 AMD 上推测解码的 verify 延迟。[链接](https://github.com/sgl-project/sglang/pull/27382)
- **#28692** 修复 MambaRadixCache 在 paged KV（trtllm_mha）下 prefix 匹配不对齐 64 token 页面边界导致命中失败的 Bug。[链接](https://github.com/sgl-project/sglang/pull/28692)
- **#28161** 在 Unified Cache 上接通 `SGLANG_OPT_SWA_RELEASE_LEAF_LOCK_AFTER_WINDOW` 优化标志，允许 SWA 叶节点在 attention window 过期后释放锁，降低 RadixAttention 树的锁竞争。[链接](https://github.com/sgl-project/sglang/pull/28161)

### Issues 值得关注
- **#27619** HiCache 文件存储后端在服务重启后缓存命中率骤降至 0.031（~235 GB 已写入），冷启动后 on-disk KV cache 未被正确重载，影响 prefix sharing 效果。[链接](https://github.com/sgl-project/sglang/issues/27619)
- **#28685** gfx950（MI350X）上 GLM-5.2-FP8（DeepSeek-V3.2 架构）输出完全错误，GSM8K 精度归零，定位到 CK kernel `gemm_a8w8_blockscale_bpreshuffle` 在 attention 线性层上的数值错误。[链接](https://github.com/sgl-project/sglang/issues/28685)
- **#27252** [Roadmap] Prefill Context Parallel 重构路线图：解耦 FlashAttention 分片逻辑与模型代码，统一 MLA/GQA 的 zigzag/interleave 策略抽象。[链接](https://github.com/sgl-project/sglang/issues/27252)

---

## TensorRT-LLM

### Merged PRs
- **#15204** [feat] 重构 TRTLLM PyTorch attention 层，将 FMHA 实现拆分为可插拔的库类（FlashInfer、cuDNN、TRTLLM-Gen），统一调度逻辑，是 attention 后端架构的最大改动之一。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15204)
- **#15460** [fix] 修复 encoder-decoder cross KV-cache manager 路径中 sparse attention kwargs 名称过期（`sparse_attn_config` → `sparse_attention_config`）导致的配置失效。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15460)

### Open PRs 值得关注
- **#15429** [feat] Blackwell（sm100）上为 cross-attention 启用 FlashInfer TRTLLM-Gen kernel 路径，此前 cross-attention 在 sm90/sm100 均回退到 THOP。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15429)
- **#15292** [feat] MiniMax-M3 PyTorch 后端全面带入，包含 sparse block-attention 配置支持（含 text-only 和 VL 变体），API 有 breaking change。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15292)
- **#15106** [feat] 新增 `BaseResourceManager` 框架，让 KV cache 压缩/驱逐算法（如 token eviction、KV compaction）可独立于现有 KV cache manager 运行，为 SnapKV 等技术铺路。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15106)
- **#15486** [fix] 修复 TRTLLM-Gen FMHA JIT warmup 在大模型（Qwen3-Next-80B，tp4ep4）下 grid size 超出 FlashInfer 2^32 TMA descriptor 上限导致 OOM 的 Bug。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15486)
- **#15474** [fix] 强制 chunked-prefill 场景下始终走 q-split + allgather 路径（修复 `q_split_eligible=True` 时条件分支错误走独立 fp8_mqa_logits 导致输出错误）。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15474)
- **#15479** [fix] GQA（`enable_gqa=True`）下 SDPA 被迫使用 math 后端，在 Llama-3.1-8B prefill warmup（8192 token）时生成 8 GiB fp32 score tensor 导致 OOM。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15479)
- **#15403** [fix] 保证 hybrid Mamba/linear-attention 模型在 `skip_softmax` 算法下仍走 hybrid KV cache-manager 路由，防止被错误降级。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15403)

### Issues
（今日 TRT-LLM 的 GitHub 公开 issues 搜索无相关新增结果）

---

## Blogs & 长文
过去 24 小时内三个框架官方博客均无新发布。近期相关参考：
- [The State of FP8 KV-Cache and Attention Quantization in vLLM](https://vllm.ai/blog/2026-04-22-fp8-kvcache)（vLLM，2026-04-22）— FlashAttention-3 + FP8 KV 量化的系统性总结，FP8 使 decode ITL 斜率减半，break-even 约 7k tokens。
- [HiSparse: Turbocharging Sparse Attention with Hierarchical Memory](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/)（LMSYS，2026-04-10）— SGLang HiSparse 将不活跃 KV 卸载至 CPU，支持更大 batch 的稀疏 attention 推理。

---

## 横向观察
**MiniMax-M3 稀疏 attention 同日在两框架同步推进**：vLLM #46035（ROCm Triton kernel，已在 review）与 TRT-LLM #15292（PyTorch backend，open），体现出该模型的 block-sparse attention 架构已成为多框架当前适配重点。

**Sliding Window Attention 修复潮**：vLLM（#46032 draft SWA 支持、#46104 DFlash+SWA、#28161 Unified Cache SWA lock）+ SGLang（#28468 HiCache SWA Bug）今日同时出现多个 SWA 相关修复，与近期大量推出 SWA 架构模型（MiMo、MiniMax-M3 等）的趋势直接相关。

**FlashInfer 生态持续深入**：SGLang 今日合并 FlashInfer allreduce fusion（#28346），TRT-LLM 合并 FMHA 多后端框架（#15204）并新开 Blackwell cross-attention FlashInfer PR（#15429），三框架均在持续加深与 FlashInfer 的集成深度。
