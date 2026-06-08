# Attention Daily — 2026-06-08

## TL;DR

- **vLLM KV-Cache 布局大重构正式启动**：第 1/N PR（#44454）今日合并，目标是统一所有 attention backend 的 KV cache 存储格式；DSV4 Sparse MLA 元数据解耦（#44699）同步落地，开放中的第 2-4/N 重构 PR（#44455/#44456/#44458）密集 review 中 [→](https://github.com/vllm-project/vllm/pull/44458)
- **SGLang 修复关键 MLA bug**：aiter MLA verify 路径中 `kv_indices` 缓冲区欠分配今日合并修复（#27485）；新 PR #27455 正为 SM120（RTX PRO 6000）引入 FlashInfer CUTLASS sparse MLA decode 内核，是 #24633 bug 的根本解法方向 [→](https://github.com/sgl-project/sglang/pull/27455)
- **TensorRT-LLM 合并 AutoDeploy AllToAll 有状态缓存优化**（#13723）：DeepSeek-R1 在 attention DP 路径下 MoE all-to-all 的 Python 调用开销从每步 30+ 次降至首次初始化后缓存复用；#14618 提议将 FlashInferTrtllmGenAttention 设为 Blackwell+ 默认 attention 后端 [→](https://github.com/NVIDIA/TensorRT-LLM/pull/14618)
- **SGLang HiCache 两 bug 值得紧急关注**：Mooncake L3 KV cache 加载后输出持续乱码（#27504）；PD 分离模式 Python GC 最长停顿 70s 阻塞全部 TP rank（#27476）
- **三框架均密集落地 DeepSeek MLA 相关进展**，MLA + sparse attention + 多卡 attention DP 协同是今日最集中的技术热点

---

## vLLM

### Merged PRs（今日直推 main）

- **#44454** KV-Cache 布局重构第 1/N 步：重构 DeepSeek-V4 KV cache 配置构造逻辑，将 DSV4 的 latent/kv_lora 维度参数集中管理，为后续跨 backend 布局标准化打基础 [link](https://github.com/vllm-project/vllm/commit/4dcd10eb0d223a3ec4b2c96deaf3a48a96c8dcaa)

- **#44699** 将 DeepSeek-V4 Sparse MLA（DSA）的 `SparseMlaMetadata` 从 DSV3.2 代码路径完全解耦，两代模型各自维护独立 attention 元数据，避免共享状态污染 [link](https://github.com/vllm-project/vllm/commit/2a983c79acdbe78fa62e67eaa87ed4bbb7c8257e)

- **#44420** 为 DSA MTP speculative decoding 新增 index share 功能：草稿 token 与目标 token 共享 sparse attention 的索引计算，减少重复开销 [link](https://github.com/vllm-project/vllm/commit/32f34d393524d18c7ec9c4add0be7731cde372dc)

- **#44103** 修复 Mooncake KV 事件中 per-group `block_size/block_hash` 及 `group_idx` 的计算错误，影响 disaggregated prefill 场景 KV cache 块正确路由 [link](https://github.com/vllm-project/vllm/commit/51ef6888315ad242e137fa02fb6500bcf643924c)

### Open PRs / Issues 值得关注

- **#44455 / #44456 / #44458** KV-Cache 布局重构第 2-4/N 步：依次将所有 attention backend 的 K/V 张量打包进 content 维度、标准化 Mamba cache 布局、完成全局 KV cache 格式统一（关联 RFC #42082）[link](https://github.com/vllm-project/vllm/pull/44458)

- **#44389** Triton 软件实现 NVFP4 KV cache 支持（`--kv-cache-dtype nvfp4`），以 E2M1 + E4M3 block scales 格式存储，不依赖原生 FP4 硬件指令 [link](https://github.com/vllm-project/vllm/pull/44389)

- **#44044** MLA decode 路径支持 DCP + FP8 KV cache 组合，解除之前硬性拒绝该配置的限制，允许 FP8 query 张量经 all-gather 传递 [link](https://github.com/vllm-project/vllm/pull/44044)

- **#44583** NIXL connector 新增按区域区分的 KV 传输类，在同一 KV-cache group 内同时支持 GQA（head-sharded，SPLIT 策略）和 MLA（latent KV 全副本，REPLICATE 策略）层的正确传输 [link](https://github.com/vllm-project/vllm/pull/44583)

- **#42175** 为 Gemma4 在 Hopper/Blackwell 上启用 FlashAttention 4（FA4）作为默认 backend，并为 FlashAttention 新增多模态双向注意力（PrefixLM/mm_prefix）支持 [link](https://github.com/vllm-project/vllm/pull/42175)

- **#44193** KV cache 多层 offloading 新增异步批量查询接口，提升文件系统/对象存储等二级存储层的查找性能 [link](https://github.com/vllm-project/vllm/pull/44193)

---

## SGLang

### Merged PRs（今日直推 main）

- **#27485** 修复 aiter MLA `target_verify` 中 `cuda_graph_kv_indices` 缓冲区因 draft token 数导致的欠分配，并新增统一的 `assert_buffer_fits` 越界断言 [link](https://github.com/sgl-project/sglang/commit/303757ccd8f91b3385cadff5c887221b76f3d728)

- **#22299** 在 AMD/ROCm + aiter 后端上启用 Piecewise CUDA Graph，修复超出 `piecewise_cuda_graph_max_tokens` 时的 Dynamo 重编译 crash [link](https://github.com/sgl-project/sglang/commit/10d33bd77ea8168cee4678fe43c976f88100d4ab)

- **#27459** 为 `set_kv_buffer` / `set_mla_kv_buffer` slot id 新增越界探测断言，防止 MLA KV buffer 写入越界导致静默内存损坏 [link](https://github.com/sgl-project/sglang/commit/066b4a2180f1d7aacd90275140b4dace221e968b)

- **#27391** 修复 SWA（Sliding Window Attention）admission budget 未计入 HiCache load-back 消耗，导致分层 KV cache 内存管理低估占用 [link](https://github.com/sgl-project/sglang/commit/fe548f36b057f231e452bc8bf5736a9d61740d16)

- **#27191** 修复 DeepSeek-V4 在 attention DP + MoE TP 组合下 reduce scatter 算法错误，导致多 DP rank 间梯度/激活不一致 [link](https://github.com/sgl-project/sglang/commit/4c8a022f38e386731d2e7026618a491e7fa6f0c2)

### Open PRs 值得关注

- **#27455** 为 SM120 架构（RTX PRO 6000，Blackwell 工作站）引入 FlashInfer CUTLASS sparse MLA decode 内核，替换 Triton 实现，根本解决 #24633 中该卡 MLA prefill 路由至不支持 TllmGenFmhaRunner 的 bug [link](https://github.com/sgl-project/sglang/pull/27455)

- **#27510** 同时启用 DP attention + Two-Batch Overlap + shared experts fusion，修复多 DP attention rank 下 padding 导致的 rids 断言失败 [link](https://github.com/sgl-project/sglang/pull/27510)

- **#27402** 在 chunked prefill 期间主动释放已滑出滑动窗口的 SWA KV slots，限制长上下文场景下 KV cache 池的过度占用 [link](https://github.com/sgl-project/sglang/pull/27402)

- **#26719** AMD ROCm/aiter 路径将 Qwen3.5 的 QKV split、qk-norm、RoPE、量化和 paged KV-cache write 融合为单一内核以降低 decode 延迟 [link](https://github.com/sgl-project/sglang/pull/26719)

- **#27197** 修复 MI355X 上 FlashMLA fallback 模块缺失、radix backend FP4 indexer 属性缺失及 HIP radix attention 多项运行时错误 [link](https://github.com/sgl-project/sglang/pull/27197)

### Issues 值得关注

- **#27476** ⚠️ PD 分离模式下 Python GC（gen-2 full collection）在 KV cache transfer worker 持有 GIL 长达 70s，阻塞全部 TP rank 推理，是长期运行的严重稳定性隐患 [link](https://github.com/sgl-project/sglang/issues/27476)

- **#27504** ⚠️ HiCache + Mooncake RDMA 后端 L3 KV cache 命中加载后模型输出持续乱码，且具有传染性，后续请求也受影响 [link](https://github.com/sgl-project/sglang/issues/27504)

---

## TensorRT-LLM

### Merged PRs（今日直推 main）

- **#13723** AutoDeploy MoE all-to-all 有状态缓存：引入 `_GlobalMoeA2ACache` 单例缓存 MoeAlltoAll 实例（99.7% 缓存命中率），同时用每步 `tp_allgather` 动态 max-tokens 替代静态上限以减少 NVLink 带宽浪费，DeepSeek-R1 attention DP 路径的关键性能优化 [link](https://github.com/NVIDIA/TensorRT-LLM/commit/47666de06c81ea0dca29928b85835de202b5e409)

### Open PRs 值得关注

- **#14618** 将 FlashInferTrtllmGenAttention 设为 Blackwell+ 架构（SM90+）decode 阶段的默认 attention 后端，替代原有 opt-in 方式 [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14618)

- **#14983** 新增 ConversationAwareADPRouter，将同一会话请求绑定到固定 attention DP rank，最大化 KV cache prefix 块复用，减少跨 rank 迁移开销 [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14983)

- **#14986** 修复 attention DP + CUDA graph 捕获时跨 rank batch 不对称导致的永久性分布式死锁 [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14986)

- **#14911** AutoDeploy trtllm attention 后端支持多 KV cache 内存池，使非均匀滑动窗口模型（如 gpt-oss）可在 trtllm 后端正常运行 [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14911)

- **#14961** 在 attn2d 分布式后端启用 GQA 和 cross-attention 支持，增加维度/shape 运行时校验及多 GPU 测试覆盖 [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14961)

- **#14898** 扩展 `fused_qk_norm_rope` 内核支持 Gemma RMSNorm 和交错式 mRoPE，Qwen3.5/Qwen3-Next 的 QK norm + RoPE 可融合为单次内核调用 [link](https://github.com/NVIDIA/TensorRT-LLM/pull/14898)

---

## Blogs & 长文

*2026-06-08 未检索到三方团队的新博客文章。以下为近期最相关参考：*

- **The State of FP8 KV-Cache and Attention Quantization in vLLM**（vLLM，2026-04-22）— FP8 KV cache 在 128k+ 长上下文场景下的内存节省、Flash MLA + FlashAttention-3 online softmax rescaling 实现细节，FP8 相较 BF16 decode 延迟斜率减半 [link](https://vllm.ai/blog/2026-04-22-fp8-kvcache)

- **DeepSeek V4 in vLLM: Efficient Long-context Attention**（vLLM，2026-04-24）— DSV4 MLA + Sparse Attention 在 vLLM 中的工程实现，含 MLA KV cache 格式（每 token 656 字节）及 chunked prefill 兼容性 [link](https://vllm.ai/blog/2026-04-24-deepseek-v4)

- **Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT LLM**（NVIDIA，近期）— TRT-LLM 中 Skip Softmax 硬件友好稀疏 attention 方案，兼容 MHA/GQA/MLA，TTFT/TPOT 最高提升 1.4x，无需重训练 [link](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)

---

## 横向观察

今日三框架在 **DeepSeek MLA + sparse attention 工程化** 方向上高度聚焦：vLLM 解耦 DSV4 Sparse MLA 元数据并推进 KV cache 布局统一；SGLang 修复 aiter MLA 缓冲区 bug 并新增 SM120 FlashInfer sparse MLA 内核；TRT-LLM 优化 MLA 2-CTA kernel 依赖的 attention DP + AllToAll 路径。三框架同时面临 **attention DP（数据并行注意力）** 与 KV cache 管理的协同挑战——SGLang 的 DP attention + TBO 融合（#27510）、TRT-LLM 的 ConversationAwareADPRouter（#14983）和 CUDA graph ADP 死锁修复（#14986），均指向同一工程难点：多 rank 间 KV cache 状态同步与 prefix 复用的正确性边界。
