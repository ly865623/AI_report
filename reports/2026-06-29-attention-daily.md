# Attention Daily — 2026-06-29

## TL;DR

- **vLLM #46774**：新 WIP PR 提出 2-bit KV cache 量化后端，声称可将显存占用压缩 5 倍，是本日最激进的 KV cache 优化提案。([链接](https://github.com/vllm-project/vllm/pull/46774))
- **SGLang #29589**：FlashAttention-3/4 跨所有后端与所有阶段（prefill/extend/decode）实现 sync-free，大幅降低流水线同步开销。([链接](https://github.com/sgl-project/sglang/pull/29589))
- **SGLang #29472**：新增 FlashKDA prefill 后端，首次为线性注意力（KDA，Kernel-based Deep Attention）提供专用安全门控 kernel，扩展了非标准 attention 变体的覆盖面。([链接](https://github.com/sgl-project/sglang/pull/29472))
- **TensorRT-LLM #15683（已关闭）**：DSA（Dense Sparse Attention）自适应调整 prefill chunk size，长序列下稀疏注意力推理效率可观提升。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15683))
- **vLLM #46979**：新开 RFC 级 issue，审计 RoPE + KV-cache fusion 在 GQA、MLA、SparseMLA 三类 attention 上的覆盖缺口，指出现有 CUDA kernel 融合路径存在系统性盲区。([链接](https://github.com/vllm-project/vllm/issues/46979))

---

## vLLM

### Merged PRs

- **#45033** [ROCm][Perf][MLA] 新增 AITER FlashAttention MLA prefill 后端（`ROCM_AITER_FA`）：在 AMD GPU 上引入基于 AITER 库的 MLA prefill kernel，与现有 ROCm 稀疏 MLA decode 路径形成配套，覆盖 ROCm 完整 MLA 推理链路。([链接](https://github.com/vllm-project/vllm/pull/45033))
- **#44527** [ROCm][DSv3.2] 消除稀疏 MLA decode 热路径中的 per-decode `FillFunctor` kernel 启动：在 gfx9 稀疏 MLA decode 循环中去除冗余 launch，减少 CPU→GPU dispatch 延迟。([链接](https://github.com/vllm-project/vllm/pull/44527))

### Open PRs 值得关注

- **#46774** [WIP] 新 2-bit KV cache 量化后端：提出比现有 FP8/INT4 方案更激进的压缩策略，PR 描述声称可切 5 倍显存，当前为早期 WIP，实现细节待评审。([链接](https://github.com/vllm-project/vllm/pull/46774))
- **#46329** [Attention][Quantization] 在 Blackwell 消费级/SoC 型号（sm120/sm121）上支持 NVFP4 KV cache：扩展 FP4 KV 量化到 GeForce/Jetson 级别 Blackwell 芯片，填补此前仅覆盖数据中心 sm100 的空白。([链接](https://github.com/vllm-project/vllm/pull/46329))
- **#46963** [Core] 在 SM100 以下 GPU 上使用 FlashInfer 完成 NVFP4 KV cache 更新：为非 Blackwell 数据中心卡引入 FlashInfer 作为 NVFP4 KV 写回后端，避免额外编写 Triton/CUDA 路径。([链接](https://github.com/vllm-project/vllm/pull/46963))
- **#46952** [Bugfix][ROCm][MLA] 修复 gfx950 上 FP8 MLA decode head count 对齐问题：在 ROCm 路径将解码时的 head count padding 到 native 值，解决 MI300X 系列在 FP8 MLA 下的正确性问题。([链接](https://github.com/vllm-project/vllm/pull/46952))
- **#45426** [Attention][MLA] FlashMLA 稀疏路径在 FP8 混合 batch + MTP 场景下启用 DCP：将 FlashMLA sparse 的 FP8 decode-context parallelism 路径打通，对 MTP（Multi-Token Prediction）配合 Eagle 的推测解码场景有效。([链接](https://github.com/vllm-project/vllm/pull/45426))
- **#46819** [Kernel] Triton MLA logits workspace：为基于 Triton 的 MLA 路径添加独立的 logits 工作区管理，解决高并发下 workspace 分配冲突。([链接](https://github.com/vllm-project/vllm/pull/46819))
- **#38476** [Feature] `TRITON_MLA_SPARSE` 后端：为 SM8x/11x/12x（Ampere/Ada/Blackwell 消费卡）提供基于 Triton 的 DSA 稀疏 MLA 后端，覆盖 FlashInfer 不支持的旧款 GPU。([链接](https://github.com/vllm-project/vllm/pull/38476))
- **#46942** [MRV2] 在 MRV2（Model Runner V2）上启用多模态 prefix bidi-attention：允许多模态请求在 prefix 阶段使用双向注意力，改善 VLM 推理的 prefix cache 命中。([链接](https://github.com/vllm-project/vllm/pull/46942))
- **#46972** [Bugfix][KV offload] 修复 MTP/Eagle 下 chunk 边界块的 KV offload 存储：针对 MTP 与 Eagle speculative decoding 场景，补全了 prefill chunk 内部边界处的 KV 块未被正确写出的 bug。([链接](https://github.com/vllm-project/vllm/pull/46972))
- **#43483** [Core] 为内部 DP 负载均衡添加 prefix-cache-aware 路由：在数据并行调度层引入基于 prefix hash 的请求路由，提升 KV cache 命中率。([链接](https://github.com/vllm-project/vllm/pull/43483))

### Open Issues 值得关注

- **#46979** 审计 RoPE + KV-cache fusion 在 GQA/MLA/SparseMLA 上的覆盖缺口：RFC 级 issue，指出当前 CUDA 融合 kernel 未系统覆盖三种 attention 变体的组合，要求建立测试矩阵。([链接](https://github.com/vllm-project/vllm/issues/46979))
- **#46971** MTP/Eagle 开启时 KV offload prefix reuse 完全失效：用户报告在 MTP 加速场景下 KV offloading 的前缀复用命中率降为零，与 #46972 的 bugfix 相关联。([链接](https://github.com/vllm-project/vllm/issues/46971))
- **#46933** CPU KV-Offloading 在 CUDA Graph capture 阶段死锁：用户在启用 CPU KV offload 与 CUDA Graph 后出现 capture 挂起，尚无补丁。([链接](https://github.com/vllm-project/vllm/issues/46933))

---

## SGLang

### Open PRs 值得关注

- **#29589** FA3/FA4 全后端、全阶段 sync-free：重构 FlashAttention-3/4 的流调度，消除 prefill、extend、decode 三个阶段切换时的 CUDA stream sync 点，理论上可叠加其他流水线优化。([链接](https://github.com/sgl-project/sglang/pull/29589))
- **#29551** sgl-kernel 更新 sgl-attn，修复 varlen num_splits 导致的 OOM：在变长序列下 attention kernel 的 split-k 策略曾触发显存溢出，该补丁已合入 sgl-attn 并推上游。([链接](https://github.com/sgl-project/sglang/pull/29551))
- **#29472** [KDA] 新增 FlashKDA prefill 后端：为 KDA（linear attention 的一种门控变体）提供专用 prefill kernel，安全门控避免了线性注意力常见的训练/推理输出不一致问题。([链接](https://github.com/sgl-project/sglang/pull/29472))
- **#29533** mem_cache page-major（layer-major within page）KV/state 布局：重构 KV cache 存储方式，将同一 page 内的 layer 数据连续存放，改善 prefetch 局部性，对长上下文有益。([链接](https://github.com/sgl-project/sglang/pull/29533))
- **#29586 / #29580** GLM-5.2 FP8 DSA 支持 SM120 / RTX PRO 6000：GLM-5.2 的稀疏注意力（DSA）在消费级 Blackwell 卡（sm120）上落地，两个 PR 分别负责 kernel 和 serving 层接入。([链接1](https://github.com/sgl-project/sglang/pull/29586), [链接2](https://github.com/sgl-project/sglang/pull/29580))
- **#29499** [DSA] 优化 DSA CUDA graph replay 元数据生成：减少稀疏 MLA 在 CUDA graph 模式下 replay 准备阶段的 CPU 端开销。([链接](https://github.com/sgl-project/sglang/pull/29499))
- **#29161** [Fix] 推迟 FP8 trtllm prefill PD 模式下的 DSA MLA CP KV gather：在 PD disaggregation 路径将 KV gather 延迟到正确时间点，修复 FP8 MLA 精度问题。([链接](https://github.com/sgl-project/sglang/pull/29161))
- **#29368** [Mamba] 修复长 prefill 后 radix prefix-cache state restore 精度下降：Mamba hybrid 模型在 radix cache 恢复后出现输出偏移，根因在 state restore 顺序错误。([链接](https://github.com/sgl-project/sglang/pull/29368))
- **#27455** [SM120] FlashInfer 稀疏 MLA decode for DSv4-Flash：为 Blackwell 消费卡增加 FlashInfer 驱动的 DSv4-Flash sparse MLA decode 路径。([链接](https://github.com/sgl-project/sglang/pull/27455))
- **#29587** [Speculative] DFlash tree drafting host-side tree-construction：在 host 侧实现 DFlash 草稿 token 的树形构造核心逻辑，是 JetSpec 推测解码的关键子步骤。([链接](https://github.com/sgl-project/sglang/pull/29587))

### Open Issues 值得关注

- **#29577** Qwen3.5 FP4 从 RadixLinearAttention 意外路由到 base AttentionBackend：ModelOpt FP4 量化与线性 attention 的 backend 路由逻辑存在冲突，导致 fallback 到低效路径。([链接](https://github.com/sgl-project/sglang/issues/29577))
- **#29575** chunked_prefill_size 参数约束 bug：用户触发 `max_prefill_tokens` 与 `chunked_prefill_size` 不一致导致的断言失败。([链接](https://github.com/sgl-project/sglang/issues/29575))

---

## TensorRT-LLM

### Merged PRs

- **#15683** DSA 自适应 prefill chunk size：根据序列长度动态调整 DSA indexer 的 prefill 分块大小，避免超长序列下固定 chunk 带来的 GPU 利用率下降。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15683))
- **#15414** DSv4 模型、tokenizer 及集成覆盖：DeepSeek V4 在 TRT-LLM 的完整上线，为后续 DSA/MLA 优化建立基线。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15414))
- **#15356** Disagg transfer 轮询与准入上界：修复 KV cache 分离传输中轮询无上界导致的系统资源耗尽问题。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15356))

### Open PRs 值得关注

- **#15697** [feat] KVCacheManagerV2 支持 non-growing KV history，为 KV-cache 压缩铺路：允许 KV cache manager 处理不随时间增长的历史 KV（如 RNN/SSM 混合架构），为 compression-aware 调度提供基础。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15697))
- **#15695** [fix] KvCacheCreator 中 MLA 的 FM（Flash MLA）显存上界计算修正：修复 MLA KV cache 预分配时的上界估算错误，防止 OOM 或过度保留显存。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15695))
- **#15692** [fix] 为 VSWA 正确传递 layer_idx，并收窄 FlashInfer+spec 路径的判断：修复 variable sliding window attention（VSWA）在多层模型中 layer index 错传导致的错误 window 大小，同时收窄 FlashInfer 与推测解码联合路径的触发条件。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15692))
- **#15655** [fix] 为 PP>1 启用 disagg partial reuse store：修复 pipeline parallelism 大于 1 时 KV cache 部分复用存储未激活的问题。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15655))
- **#15666** [feat] Laguna DFlash drafter 支持：集成 Laguna 架构的 DFlash 草稿生成器，扩展推测解码对 DFlash 系列模型的兼容性，涉及 attention backend 的 drafter 路由。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15666))
- **#15230** [fix] 修复 GPTOSS + SM120 下 FMHA kernel 找不到的问题：Blackwell 消费卡在 GPTOSS（GPT optimized softmax）模式下 FMHA kernel 选择逻辑缺失，导致运行时崩溃。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15230))

---

## Blogs & 长文

（今日检索周期内未发现 blog.vllm.ai、lmsys.org/blog 或 developer.nvidia.com/blog 有过去 24 小时内新发布的 attention 相关文章。最近一篇 vLLM 博客为 2026-04-22 的 FP8 KV-Cache 量化综述，供参考：[The State of FP8 KV-Cache and Attention Quantization in vLLM](https://vllm.ai/blog/2026-04-22-fp8-kvcache)。）

---

## 横向观察

**SM120（Blackwell 消费卡）成为三家共同攻坚方向**：vLLM（#46329 NVFP4 KV cache、#38476 Triton MLA sparse）、SGLang（#29586/#29580 GLM DSA、#27455 FlashInfer sparse MLA）、TensorRT-LLM（#15230 FMHA kernel 修复、#15680 NVFP4 MTP）在本日均有针对 sm120/RTX PRO 6000 的活跃 PR，显示 Blackwell 消费/工作站级别 GPU 的推理生态正在集中补齐。

**DSA/Sparse MLA 全面落地收尾**：三家框架均在本日有 DSA 或稀疏 MLA 相关改动——vLLM 的 Triton MLA sparse 后端（#38476）、SGLang 的 DSA CUDA graph 优化（#29499）与 GLM DSA SM120 支持（#29586）、TensorRT-LLM 的 DSA 自适应 chunk（#15683 已合并）——说明 DeepSeek 系列稀疏注意力的覆盖工作已从主干 GPU 延伸到边缘/消费卡，进入批量收尾阶段。
