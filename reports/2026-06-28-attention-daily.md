# Attention Daily — 2026-06-28

## TL;DR

- **vLLM 修复 KV offloading stride 计算错误**：PR #44577 引入的跨层 KV cache 布局导致 Qwen3.6-35B、Nemotron-120B 等模型 offloading 崩溃，#46888 已于今日合并修复。([#46888](https://github.com/vllm-project/vllm/pull/46888))
- **vLLM 稀疏 MLA 获得解码上下文并行（DCP）支持**：#45426 为 GLM-5.x / DeepSeek-V3.2 的 fp8 稀疏 FlashMLA 路径启用 DCP，4×H200 上 KV cache 池从 218K tokens 扩展到 100 万 tokens。([#45426](https://github.com/vllm-project/vllm/pull/45426))
- **SGLang 推进 NVFP4 KV cache**：#29304（Draft）为 Blackwell SM120/SM121 的 Gemma-4 实现原生 FP4 KV 量化，并修复 FP4 prefix-cache 与 split-KV 的精度 bug。([#29304](https://github.com/sgl-project/sglang/pull/29304))
- **SGLang 修复 B300 上 FlashInfer allreduce 崩溃**：sm_103（B300/GB300）被错误路由到 `mnnvl` 后端导致非法内存访问，#29485 引入 `_is_blackwell_ultra()` 检测纠正路由。([#29485](https://github.com/sgl-project/sglang/pull/29485))
- **TensorRT-LLM 两处 attention 崩溃防御修复**：SM120 + FP8 KV + 不支持 head-dim 触发的 FMHA dispatch 崩溃（#15230），以及 FlashInfer TMA 描述符尺寸溢出崩溃（#15496），均在今日提 PR 修复。

---

## vLLM

### Merged PRs

- **#46888** 修复 KV offloading 的 `tensors_per_block` stride 计算错误。PR #44577 引入的跨层 KV cache 布局在非 layer-packed 场景下直接使用 `layer_kv_cache` stride，导致 Qwen3.6-35B、Nemotron-120B 等模型在 offloading 时触发断言失败。本次修复对 packed/non-packed 两种情况分别处理，验证 Nemotron-120B + offloading 在 GSM8K 上仍保持 91.8% 正确率。([链接](https://github.com/vllm-project/vllm/pull/46888))

### Open PRs 值得关注

- **#45426** `[Attention][MLA] FlashMLA sparse：在 fp8 混合批次路径和 MTP + full cudagraphs 上启用 DCP`。核心改动：稀疏 FlashMLA 在 decode 阶段返回 softmax LSE 以支持跨 rank 合并；Indexer 改用每 rank 本地序列长度构建 decode metadata；解除了 fp8 KV cache + DCP 的组合限制。在 4×H200 上测试，KV cache 池由纯 TP=4 时的约 218K tokens 扩展至 DCP=4 时的约 100 万 tokens，同时保持推理精度。([链接](https://github.com/vllm-project/vllm/pull/45426))

- **#46450** `[KV Offload] 将 ScheduleEndContext 传递给 on_schedule_end hook`。引入包含 `new_req_ids` 和 `preempted_req_ids` 的 dataclass，使 offloading manager 能感知每步调度决策（哪些请求新增、哪些被抢占），从而做出更精准的 KV 块放置与驱逐决策。([链接](https://github.com/vllm-project/vllm/pull/46450))

### Commits 直推 main

（本日外部仓库 commit 无法通过 MCP 直接枚举，以上 merged PR 为等效记录。）

---

## SGLang

### Merged PRs

（今日暂未发现已确认合并的 attention 相关 PR。）

### Open PRs / Issues 值得关注

- **#29485** `[BUGFIX] 修复单节点 sm_103 上 FlashInfer allreduce fusion 自动后端选择错误`。B300/GB300（sm_103）在 GLM-5.1-NVFP4 + TP + EAGLE speculative decoding 场景下，`_resolve_backend("auto")` 将 sm_103 错误路由到不稳定的 `mnnvl` 后端，导致非法内存访问崩溃。PR 新增 `_is_blackwell_ultra()` 辅助函数专门识别 sm_103，将其路由到稳定的 `trtllm` 后端，已通过 B300 TP=4 + EAGLE 验证。([链接](https://github.com/sgl-project/sglang/pull/29485))

- **#29533** `feat(mem_cache)：page-local layer-major KV/state 布局`。引入可选的物理内存布局：将同一页内所有层的 K/V 及 Mamba conv/temporal state 集中存储在连续缓冲区中，为 KV offloading 和跨层数据移动提供更好的局部性。默认关闭，page_size=1 时 Triton kernel 通过 constexpr-folding 消除冗余计算，零额外开销。设计为为未来 disaggregated prefill 和 offloading 的基础设施。([链接](https://github.com/sgl-project/sglang/pull/29533))

- **#29304** `[Feature] NVFP4 KV cache：SM120 + SM121、Gemma-4 VO-split、FP4 prefix-cache 正确性修复`（Draft）。为 Blackwell 消费级 GPU（RTX PRO 6000 / GB10 / DGX Spark）上的 Gemma 模型家族实现 FP4 KV cache，通过 FlashAttention-2 paged attention 路径实现。关键修复：FA2 scheduler 在短 query 访问长 cached prefix 时会选择 split-KV，而 split-KV 对 FP4 有精度损失（chunk 边界不对齐 16 元素 scale block），修复方案为对 FP4 KV cache 禁用 split-KV。此外支持 Gemma-4 的 512-wide full-attention VO-split 场景。([链接](https://github.com/sgl-project/sglang/pull/29304))

- **#29532** `[Cache] 基于 SessionRadixCache 的会话级缓存驱逐框架`（Draft）。构建 Agent/StreamingSession 场景下的分层缓存驱逐策略，支持基于优先级的 KV 驱逐，与 RadixAttention 的现有 prefix sharing 机制配合。CI 尚未通过，属于早期 RFC 阶段。([链接](https://github.com/sgl-project/sglang/pull/29532))

---

## TensorRT-LLM

### Merged PRs

（今日暂未发现已确认合并的 attention 相关 PR。）

### Open PRs / Issues 值得关注

- **#15230** 在 `TrtllmAttention.forward()` 中为 SM120/SM121 + FP8 KV cache + 不支持的 head-dim 组合添加防御性 guard。SM120/121 的 paged-kv FMHA cubin 仅覆盖 head_size ∈ {128, 192, 576}；当 FP8 KV cache 与 head_size=64（如 GPT-OSS）同时出现时，attention dispatcher 因找不到对应 kernel 而崩溃。修复策略：设 `use_paged_context_fmha=False`，回退到 BF16/BF16 paged-KV kernel，以稳定性换取精度无损。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15230))

- **#15496** 在 `FlashInferTrtllmGenAttention.is_supported()` 中添加 TMA 描述符尺寸溢出检测。FlashInfer 的 `buildNdTmaDescriptor` 强制要求每维度不超过 2^32；当 max_batch_size=720、max_seq_len=131072 时，乘积超过阈值（256×16384 ≈ 420 万），导致溢出崩溃并引发 NCCL 集体通信挂起（其他 rank 等待已中止的 rank）。修复：超出阈值时回退到遗留 `thop.attention` 路径（TRT-LLM C++ 运行时，不使用 FlashInfer TMA 描述符）。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15496))

---

## Blogs & 长文

- **"The State of FP8 KV-Cache and Attention Quantization in vLLM"**（2026-04-22，vLLM Blog）— 系统评估 `--kv-cache-dtype fp8` 效果：在 head_dim 64/128 场景下精度损失 ≤0.7 点，最佳情况下 KV cache 存储成本降至 BF16 的 54%，prefill 和 decoding 均有加速。([链接](https://vllm.ai/blog/2026-04-22-fp8-kvcache))

- **"Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT LLM"**（NVIDIA Developer Blog）— 介绍 SkipSoftmax 稀疏注意力算法集成到 TensorRT-LLM 的 FlashAttention kernel（Hopper 和 Blackwell GPU），在 TTFT 和 TPOT 上均实现最高 1.4× 加速，无需重新训练模型。([链接](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/))

---

## 横向观察

今日三个框架在 **Blackwell GPU（SM120/SM121/SM103）的 attention 适配** 上集中出现多个修复 PR：vLLM #45426 的 FlashMLA DCP 针对 H200（SM90）扩展，但 SM120 适配在 SGLang #29304 和 TRT-LLM #15230 上均有专项修复，暴露出 Blackwell 新架构（FP8 cubin 覆盖不完整、TMA 描述符限制、allreduce 后端路由错误）对三个框架的 attention kernel 路径仍有摩擦。此外，**KV cache offloading 基础设施**在 vLLM（#46888 修复、#46450 接口扩展）和 SGLang（#29533 新内存布局）上同步推进，反映出 disaggregated/long-context 场景下 CPU offloading 的工程重要性持续上升。
