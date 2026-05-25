# Attention Daily — 2026-05-25

## TL;DR

- **SGLang 三路 MLA/FlashAttention 并进**：FlashMLA DSA sparse prefill（[#26215](https://github.com/sgl-project/sglang/pull/26215)）、NVFP4 + FlashAttention-4 attention 路径（[#25511](https://github.com/sgl-project/sglang/pull/25511)）、GLM-4.7-Flash standalone MLA（[#26088](https://github.com/sgl-project/sglang/pull/26088)）同日活跃，是今日 attention 方向最密集的推进。
- **vLLM 精细化 sliding-window prefix-cache**：[#43447](https://github.com/vllm-project/vllm/pull/43447) 为 DeepSeek V4 SWA KV cache 引入 selective prefix retention，避免滑窗场景下 prefix cache 被错误驱逐。
- **TensorRT-LLM 合并三个 attention/MLA 相关 PR**：SWA scratch rewind（[#14412](https://github.com/NVIDIA/TensorRT-LLM/pull/14412)）、DSv4 MLA aux scratch resize（[#14443](https://github.com/NVIDIA/TensorRT-LLM/pull/14443)）、LTX-2 fused RMSNorm+RoPE（[#13985](https://github.com/NVIDIA/TensorRT-LLM/pull/13985)）均已入库。
- **Blackwell（sm_100/sm_121）适配全线推进**：SGLang #22921 为 SM100+ 新增 FlashInfer prefill；TensorRT-LLM rc15 在 GB10/sm_121 上暴露 NVFP4 MoE 路径回归（[#14500](https://github.com/NVIDIA/TensorRT-LLM/issues/14500)），三家均在快速向新硬件适配。

---

## vLLM

### Merged PRs

（今日时间窗口内未见已合并的 attention 相关 PR，下列均为 open 状态）

### Open PRs 值得关注

- **[#43447](https://github.com/vllm-project/vllm/pull/43447)** [Prefix Caching] 为 DeepSeek V4 sliding-window KV cache 增加 selective prefix-cache retention 策略：在 SWA 场景中可按需保留部分 KV 块而非一律驱逐，修复长上下文下 prefix cache 命中率骤降问题。
- **[#43543](https://github.com/vllm-project/vllm/pull/43543)** [Bugfix] spec-decode draft 阶段按 `num_heads_q` 正确划分 attention group，修复 GQA 模型下 draft head 分组错误导致的维度不匹配。
- **[#43542](https://github.com/vllm-project/vllm/pull/43542)** [Quant] 为 static FP8 attention output 引入手动算子 fusion，防止编译器自动 fusion 路径失效时精度/性能回退。
- **[#43525](https://github.com/vllm-project/vllm/pull/43525)** [Kernel] 扩展 TRT-LLM ragged MLA prefill kernel 以支持 GLM-5 的特殊 head 维度。
- **[#42953](https://github.com/vllm-project/vllm/pull/42953)** DeepSeek-V4 XPU（Intel GPU）attention decode 路径支持，含 MLA KV cache 适配。
- **[#42095](https://github.com/vllm-project/vllm/pull/42095)** 统一 FlexAttention 与 FlashAttention 的 num-blocks-first 内存布局，减少两种 backend 间的数据重排开销。
- **[#36297](https://github.com/vllm-project/vllm/pull/36297)** 为 MLA `forward_mqa` 路径实现 Fused BMM + FP8 量化 Triton kernel，降低 `_v_up_proj` 的显存带宽压力。

### Issues 值得关注

- **[#15647](https://github.com/vllm-project/vllm/issues/15647)** 追踪 Cascade Attention 在 FlashAttention-3 下的启发式阈值更新，当前 FA3 场景下 cascade 策略触发条件可能次优。
- **[#37729](https://github.com/vllm-project/vllm/issues/37729)** V1 引擎在 FP8 + prefix caching + Qwen3.5 组合下偶发死锁，根因尚未定位，生产环境需关注。

---

## SGLang

### Merged PRs

（今日时间窗口内未见已合并的 attention 相关 PR）

### Open PRs 值得关注

- **[#26215](https://github.com/sgl-project/sglang/pull/26215)** 支持 FlashMLA sparse prefill 与 DSA context parallel 联动：在分布式上下文并行下直接使用稀疏 MLA prefill kernel，是 FlashMLA 落地生产的关键步骤。
- **[#25511](https://github.com/sgl-project/sglang/pull/25511)** [Diffusion] 为扩散模型 attention 路径增加 NVFP4 + FlashAttention-4 支持，将 FA4 低精度优化引入图像生成场景。
- **[#26088](https://github.com/sgl-project/sglang/pull/26088)** GLM-4.7-Flash 独立 MLA 实现，并支持 MLA NextN/MTP（多步推测解码）。
- **[#26211](https://github.com/sgl-project/sglang/pull/26211)** FP8 vision attention via FlashAttention-3：视觉 attention 路径的 FP8 量化，通过 FA3 kernel 实现。
- **[#26203](https://github.com/sgl-project/sglang/pull/26203)** 修复 YARN RoPE scaling 禁用时 MLA scaling 系数计算错误。
- **[#23515](https://github.com/sgl-project/sglang/pull/23515)** [Disagg] Layer-pipelined KV transfer：将 RDMA 传输与 GPU 计算重叠，是 disaggregated prefill 场景 KV transfer 延迟隐藏的重要优化。
- **[#26046](https://github.com/sgl-project/sglang/pull/26046)** [P/D disagg] 新增 HiRadixCache + prefix cache 命中率感知的 DP 路由，为 decode 侧分离提供更智能的请求调度策略。
- **[#26218](https://github.com/sgl-project/sglang/pull/26218)** [WIP] 为 SWA hybrid 模型实现 decode 侧 radix cache，将 RadixCache 机制扩展到滑窗注意力场景。
- **[#22921](https://github.com/sgl-project/sglang/pull/22921)** [NVIDIA GDN] 为 SM100+（Blackwell）新增 FlashInfer prefill 支持。
- **[#22851](https://github.com/sgl-project/sglang/pull/22851)** 集成 FlashInfer v0.6.10，新增 `--dsa-topk-backend` 开关，整合 DSA/GLM-5/DeepSeek-V3.2 topk 后端。
- **[#26228](https://github.com/sgl-project/sglang/pull/26228)** SM90 GDN linear attention 默认切换至 FlashInfer 后端，提升 Hopper 架构下线性 attention 性能。

### Issues 值得关注

- **[#22359](https://github.com/sgl-project/sglang/issues/22359)** GLM-5.1-FP8 + EAGLE 在 H200x8/TP=8 下，`flash_mla_with_kvcache`（NSA 后端）因 `h_q=8` 不受支持而 CUDA graph capture 失败，影响 GLM-5 多 GPU 部署。

---

## TensorRT-LLM

### Merged PRs

- **[#14412](https://github.com/NVIDIA/TensorRT-LLM/pull/14412)** SWA scratch reuse rewind：为滑窗注意力 scratch buffer 实现 rewind 机制，减少 KV cache 相关内存重分配。
- **[#14443](https://github.com/NVIDIA/TensorRT-LLM/pull/14443)** DSv4 indexer：修复推测解码参数更新时 MLA radix aux scratch buffer 尺寸不足的崩溃。
- **[#13985](https://github.com/NVIDIA/TensorRT-LLM/pull/13985)** LTX-2 模型所有 attention 路径融合 RMSNorm+RoPE，并对 position embedding 做预分片，降低 prefill 延迟。

### Open PRs 值得关注

- **[#13428](https://github.com/NVIDIA/TensorRT-LLM/pull/13428)** [大 PR] 新增 FlashInfer MLA attention backend，支持 PagedAttention 模式下的 MLA 推理，是 TRTLLM 对 FlashInfer MLA 路径的系统性集成，持续审查中。
- **[#13713](https://github.com/NVIDIA/TensorRT-LLM/pull/13713)** Disaggregated KV transfer 全链路加固：lifecycle 管理、cancellation 逻辑、quiescence 等待均有改进，prefix-cache 场景稳定性相关。
- **[#14275](https://github.com/NVIDIA/TensorRT-LLM/pull/14275)** 从 PyTorch attention 接口移除已废弃的 `sink_token_length`，清理 MLA/KV cache 接口层。
- **[#14478](https://github.com/NVIDIA/TensorRT-LLM/pull/14478)** 修复 KVCache `_commit_block` 后 stale-range holder 未释放，避免 KV cache 内存泄漏。

### Issues 值得关注

- **[#14500](https://github.com/NVIDIA/TensorRT-LLM/issues/14500)** TensorRT-LLM 1.3.0rc15 在 GB10/sm_121（Blackwell 统一内存架构）上加载 NVFP4 MoE 模型时永久挂起，1.3.0rc12 正常；怀疑 rc15 在 unified memory + NVFP4 fused-MoE 量化流程存在回归，已有用户确认复现。

---

## Blogs & 长文

- **vLLM x Novita AI：PegaFlow 生产级外部 KV Cache**（2026-05-18）— 以独立 Rust 进程作为 vLLM 外部 KV cache 服务，通过 KV Connector 接口集成，专注高并发 prefix sharing 场景的吞吐提升。([blog.vllm.ai](https://blog.vllm.ai/))
- **SGLang DeepSeek-V4 Day-0 支持**（2026-04-25）— lmsys 博客介绍 SGLang 与 Miles 联合作为首个开源栈服务 DeepSeek-V4，重点覆盖其 hybrid sparse-attention 架构的推理优化策略。([lmsys.org](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/))

---

## 横向观察

今日最显著的跨框架趋势是 **MLA 的全线深化**：vLLM 有 5+ 个 MLA 相关 PR（覆盖 XPU、GLM-5 维度扩展、FP8 量化、SM120 平台），SGLang 推出 GLM-4.7 standalone MLA + FlashMLA DSA sparse prefill，TensorRT-LLM 的 FlashInfer MLA backend（#13428）持续在审、DSv4 MLA scratch 修复已合并。三家同日均有实质性 MLA 推进，是近期少见的高度同步。

另一个横向趋势是 **Blackwell 新架构快速适配**：SGLang 为 SM100+ 新增 FlashInfer prefill，TensorRT-LLM rc15 在 GB10/sm_121 上暴露 NVFP4 路径回归，vLLM 修复 SM_121a 的 CUDA 架构识别。新硬件适配的"最后一公里"问题在三家同时显现。
