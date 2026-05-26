# Attention Daily — 2026-05-26

## TL;DR

- **TensorRT-LLM** 合并了 FlashInfer GDN（Gated Delta Network）prefill kernel，为 Qwen3.5 提供新型 FlashInfer attention 路径，同日还合并了 SkipSoftmax 稀疏 attention 支持（视觉生成场景）。[[#13644]](https://github.com/NVIDIA/TensorRT-LLM/pull/13644) [[#12947]](https://github.com/NVIDIA/TensorRT-LLM/pull/12947)
- **SGLang** 合并 FlashInfer v0.6.10 集成，新增 `--dsa-topk-backend` 参数，支持 DeepSeek V3.2 / GLM-5 等模型切换 DSA topk 后端。[[#22851]](https://github.com/sgl-project/sglang/pull/22851)
- **vLLM** 正在审查 DeepSeek V4 sliding-window KV cache 的前缀缓存选择性保留方案，实验显示 prefix cache 命中率提升 74%，是本日最具影响力的开放 PR。[[#43447]](https://github.com/vllm-project/vllm/pull/43447)
- **vLLM** 修复了 Mamba 混合模型 align-mode 下 prefix cache null block 查找 bug 并已合并，同日又开了跟进 PR 以颗粒化 prefill 方式根治该问题。[[#43614]](https://github.com/vllm-project/vllm/pull/43614) [[#43628]](https://github.com/vllm-project/vllm/pull/43628)
- **TensorRT-LLM** 多个 SWA（Sliding Window Attention）相关 PR 同期在审：MLA prefill warmup 缺失、XQA IMA 无效页处理、Gemma4 混合 head_dim 等问题集中浮现。[[#14536]](https://github.com/NVIDIA/TensorRT-LLM/pull/14536) [[#13719]](https://github.com/NVIDIA/TensorRT-LLM/pull/13719)

---

## vLLM

### Merged PRs

- **#43614** Mamba align-mode prefix cache 空块查找修复 — 为 Mamba align-mode 的空位置添加逻辑 prefix cache 条目，修复混合缓存查找时无法命中前缀的问题，已合并。[[链接]](https://github.com/vllm-project/vllm/pull/43614)
- **#43281** Mooncake KV connector 抢占后状态修复 — 高 KV cache 压力下，Mooncake connector 因 tracker 已移除而断言失败导致服务崩溃，此 PR 做了防御处理。[[链接]](https://github.com/vllm-project/vllm/pull/43281)
- **#42296** DeepSeek V4 Flash 支持 SimpleCPUOffloadBackend KV offload — 为 DSV4 解析 scheduler/hash block size，并正确跳过 SWA 层的 prefix cache 块，CPU offload 实测 TPOT 提升 57%、TTFT 中位数降低 47%。[[链接]](https://github.com/vllm-project/vllm/pull/42296)

### Open PRs / Issues 值得关注

- **#43447** DeepSeek V4 sliding-window KV cache 前缀保留策略 — 新增 `--prefix-cache-retention-interval` 参数，让 SWA 滑动窗口推进时不立即驱逐仍有价值的 prefix cache 块；实验命中率从 ~40% 升至 ~70%。[[链接]](https://github.com/vllm-project/vllm/pull/43447)
- **#43628** Mamba align-mode 颗粒化 prefill（跟进 #43614）— 通过 `VLLM_MAMBA_ALIGN_GRANULAR_PREFILL` 环境变量将每步 prefill 上限限制为一个 block，确保每个 Mamba 边界状态都被物化并缓存，彻底修复增量多模态请求的 0 命中率问题。[[链接]](https://github.com/vllm-project/vllm/pull/43628)
- **#43355** 融合 RoPE + KV cache 写入 CUDA kernel — 为 flash_attn 后端提供可选的原生 CUDA fused kernel，单步消除 RoPE 计算和 KV 写入之间的 launch 开销。[[链接]](https://github.com/vllm-project/vllm/pull/43355)
- **#43543** GQA spec-decode draft 中 attention 分组 bug 修复 — FlashInfer / Triton 后端在 target 与 draft 层 Q 头数不匹配（GQA 场景）时，attention 分组键计算错误，此 PR 按 `num_heads_q` 拆分。[[链接]](https://github.com/vllm-project/vllm/pull/43543)
- **#43162** DeepSeek V4 MLA 融合 Q padding 进 qk_rope_norm kernel — 消除 TP attention 路径中的 `F.pad` 临时张量，减少 MLA 推理开销。[[链接]](https://github.com/vllm-project/vllm/pull/43162)
- **Issue #43626** hybrid attention（DeltaNet + SWA）主模型 + dense draft 时 KV cache spec page-size 统一断言失败 — 暴露了混合 SWA 架构在 spec-decode KV cache 规格对齐上的未处理路径。[[链接]](https://github.com/vllm-project/vllm/issues/43626)

### Commits 直推 main

（今日通过 PR 合并方式提交，无直推 main 记录。）

---

## SGLang

### Merged PRs

- **#26313** DP attention idle batch forward_metadata 泄漏修复 — unpadded idle batch 场景下旧的 `forward_metadata` 未重置，导致后续请求使用错误的注意力元数据；已修复。[[链接]](https://github.com/sgl-project/sglang/pull/26313)
- **#22851** FlashInfer v0.6.10 集成 + DSA topk 后端 — 升级 FlashInfer 至 v0.6.10，新增 `--dsa-topk-backend` 参数，支持 DeepSeek V3.2、GLM-5 等模型在 FlashInfer 与 PyTorch topk 之间切换，改善 DSA 模式下的稀疏 attention 后端选择灵活性。[[链接]](https://github.com/sgl-project/sglang/pull/22851)
- **#26295** HiCache 层级缓存调度策略重构 — 将 HiCache 的存储层分发逻辑提取为策略对象，为后续扩展 L3（对象存储）层做架构准备，属 KV cache 层次化调度基础设施改进。[[链接]](https://github.com/sgl-project/sglang/pull/26295)
- **#26197** 修复 Blackwell 上 FlashInfer allreduce fusion 未生效 — SM 100 架构下 FlashInfer allreduce 融合路径被意外禁用，此 PR 恢复该优化。[[链接]](https://github.com/sgl-project/sglang/pull/26197)

### Open PRs / Issues 值得关注

- **#26229** DeepSeek V4 IndexCache 支持 — 为 DeepSeek V4 CSA/C4 层的稀疏注意力索引添加专用缓存，减少每步重新计算 TopK 索引的开销。[[链接]](https://github.com/sgl-project/sglang/pull/26229)
- **#26062** UnifiedRadixTree 支持 L3 HiStorage — 将 S3 兼容对象存储作为三级 KV cache tier 接入 RadixTree，构建 GPU/CPU/存储三层缓存体系。[[链接]](https://github.com/sgl-project/sglang/pull/26062)
- **#25195** DeepSeek V4 DP attention 可中断 CUDA graph（实验性）— 探索在 DP attention 路径中支持 piecewise CUDA graph，以降低调度延迟，目前仍为实验阶段。[[链接]](https://github.com/sgl-project/sglang/pull/25195)
- **Issue #26305** 启用 `--enable-hierarchical-cache` 后 GLM-4.7-Flash decode TPOT 严重下降 — 层次化缓存路径引入的额外同步开销导致每 token 延迟显著增加，尚待定位根因。[[链接]](https://github.com/sgl-project/sglang/issues/26305)
- **Issue #26265** prefill KV pool 耗尽时 scheduler 以 SIGQUIT 崩溃 — 瞬时 KV pool OOM 应当优雅回退（retract），而非直接退出，相关 PR #26266 已提出修复。[[链接]](https://github.com/sgl-project/sglang/issues/26265)

---

## TensorRT-LLM

### Merged PRs

- **#13644** FlashInfer GDN prefill kernel 集成（Qwen3.5）— 将 FlashInfer 的 Gated Delta Network prefill kernel 集成进 TRT-LLM，为 Qwen3.5 提供基于 FlashInfer 的新型 attention 路径，是今日最重要的 attention kernel 更新。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/13644)
- **#12947** SkipSoftmax 稀疏 attention 支持（视觉生成）— 在 VisualGen 模块中启用 SkipSoftmax 稀疏 attention，跳过低显著性 attention score 的 softmax 计算，降低视觉 token 的 attention 开销。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/12947)
- **#13773** FlashInfer NVFP4 MoE 后端（SM120/SM121）— 为 Nemotron 系列在 Blackwell SM120/SM121 架构上启用 FlashInfer NVFP4 MoE 后端，与 attention 路径协同优化。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/13773)

### Open PRs / Issues 值得关注

- **#14536** MLA prefill warmup 缺失导致 torch.compile 每请求重编译 — `forward_context` 在有 cached KV 的 MLA prefill 路径中未调用 warmup，导致每个不同 shape 触发一次 torch.compile 重编译，可致服务挂起 300 秒；修复为在该路径补调 warmup。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/14536)
- **#14529** visual_gen 融合 QK-Norm + RoPE dispatch 统一化 — 重构 QK-Norm + RoPE fused kernel 分发逻辑，将 `num_heads` 上限从 32 提升至 64，在 ≥4k token 场景下测得 2–3.9x 加速。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/14529)
- **#14369** TurboQuant4 KV cache 量化支持 — 新增 4-bit KV cache 量化模式，含量化/反量化原生 CUDA kernel，并支持 sliding-window attention 场景。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/14369)
- **#13719** V2 KV cache FMHA kernel 未接收外部 SWA 窗口参数 — sliding-window 大小在 V2 KV cache 路径中未正确传递给底层 FMHA kernel，导致长上下文下 SWA 模型输出错误。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/13719)
- **#13745** Gemma4 混合 head_dim KV pool + SWA 本地视图 — 支持同一模型中不同层使用不同 head_dim（SWA 层 256 / global 层 512），并为 Triton kernel 提供 SWA 本地滑动窗口视图。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/13745)
- **#14280** VisualGen Video Sparse Attention（VSA）— 为 Wan 2.1 视频生成模型引入 VSA 后端，使用 B200 CuTe DSL kernel 实现稀疏 attention 计算（Draft PR）。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/14280)
- **#14512** FlashInfer-python 升级至 0.6.12rc1 — 依赖版本推进，包含 `test_flashinfer_attention.py` 测试更新。[[链接]](https://github.com/NVIDIA/TensorRT-LLM/pull/14512)

---

## Blogs & 长文

- **DeepSeek-V4 on Day 0: From Fast Inference to Verified RL with SGLang and Miles**（2026-04-25，LMSYS）— 描述 SGLang 为 DeepSeek V4 上线首日提供的混合 SWA + FlashMLA 推理路径，单 fused kernel 调用同时处理 SWA 与 global attention，并展示了 RL 训练与推理在同一框架内协同的完整链路。[[链接]](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)
- **Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT LLM**（2026-03，NVIDIA）— 介绍 SkipSoftmax 如何跳过低显著性 attention score 的 softmax 计算，降低长上下文场景下的 attention 开销，该技术本日已通过 #12947 落地视觉生成模块。[[链接]](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)

---

## 横向观察

三个框架今日在以下两个方向高度趋同：

**1. FlashInfer 版本同步升级潮**：vLLM 正在修 FlashInfer 后端的 GQA 分组 bug（#43543），SGLang 合并了 FlashInfer v0.6.10（#22851），TensorRT-LLM 合并了 FlashInfer GDN kernel 并在推进 v0.6.12rc1（#13644、#14512）。三家几乎同步在推 FlashInfer 的不同版本特性，说明 FlashInfer 正成为跨框架的 attention kernel 公共底座。

**2. DeepSeek V4 SWA + MLA 适配集中爆发**：vLLM 在修 SWA prefix cache 保留策略（#43447）和 MLA Q padding fusion（#43162），SGLang 在做 DP attention CUDA graph 和 IndexCache（#25195、#26229），TensorRT-LLM 在修 SWA 窗口传播 bug、MLA warmup 缺失、Gemma4 混合 head_dim（#13719、#14536、#13745）。SWA + MLA 的组合已成为三家工程重心的最大公约数。
