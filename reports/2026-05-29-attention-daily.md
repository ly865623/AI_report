# Attention Daily — 2026-05-29

## TL;DR

- **SGLang 合并 FlashInfer Cute-DSL MLA attention**（#24737）：基于 FlashInfer 的 CuTe-DSL 内核实现 MLA absorb 路径，是 DeepSeek 系列模型解码性能的重要里程碑。[链接](https://github.com/sgl-project/sglang/commit/50e0b3b77f2779f526a8c8d7b4054f314d5c1936)
- **TensorRT-LLM 将 FlashInferTrtllmGenAttention 设为默认后端**（#14618）：attention 后端从 legacy 路径切换到基于 FlashInfer 的生产路径，标志着 TRT-LLM 的 attention 栈进入新阶段。[链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14618)
- **vLLM 为 MLA 引入 Prefill Context Parallelism（PCP）支持**（#43917）：Q 分片、KV 全量跨 PCP rank 的 DualChunkSwap 策略，打通长上下文 MLA 的分布式 prefill 路径。[链接](https://github.com/vllm-project/vllm/pull/43917)
- **vLLM 修复 DCP + FlashInfer MLA decode 的 LSE 对数底不匹配**（#43919）：FlashInfer trtllm-gen MLA 内核返回 log₂ LSE，而其他后端返回自然对数，修复前会导致分段 prefill 时注意力值损坏。[链接](https://github.com/vllm-project/vllm/pull/43919)
- **SGLang 修复 FlashInfer SWA 扩展路径正确性**（commit #26513）：`merge_state` 路径中 EXTEND-with-prefix 场景下 SWA 窗口计算错误导致注意力结果不正确，已合并修复。[链接](https://github.com/sgl-project/sglang/commit/12e28bdf0c6583bea96e3ac5aace84588df26a12)

---

## vLLM

### Merged PRs

- **#43660** [Attention][AMD] 将 AMD KV 内存布局统一为 blocks-first — 标准化 ROCm 上的 KV cache 内存排列，消除 AMD 特有的布局分歧 [链接](https://github.com/vllm-project/vllm/commit/5b115bb8a33d72820075450ecefcd292607bfe57)
- **#43330** 允许 Triton cache update 内核使用原生 KV dtype — 移除对 fp32 中间转换的强制要求，减少 KV 写入开销 [链接](https://github.com/vllm-project/vllm/commit/53a20886752bdf8f26c4c5121458c514096da107)

### Open PRs 值得关注

- **#43919** 修复 FlashInfer MLA decode 中 LSE log₂ 与自然对数不匹配导致的 DCP 精度损坏（bugfix，高优先级）[链接](https://github.com/vllm-project/vllm/pull/43919)
- **#43917** 为 MLA 实现 Prefill Context Parallelism：Q 分片跨 PCP rank，KV 全量复制，采用 DualChunkSwap 策略 [链接](https://github.com/vllm-project/vllm/pull/43917)
- **#43232** 在 Hopper（SM90）上启用 FlashInfer XQA decode 路径：prefill 保留 FlashInfer native，decode 切换到 `trtllm_batch_decode_with_kv_cache` [链接](https://github.com/vllm-project/vllm/pull/43232)
- **#43483** 为 DP 负载均衡添加 prefix-cache 感知路由（`--data-parallel-prefix-cache-lb`），将请求导向最可能命中前缀缓存的 DP rank [链接](https://github.com/vllm-project/vllm/pull/43483)
- **#43327** ROCm 稀疏 MLA 索引器新增 per-call decode 内存预算，避免长上下文大 batch 场景下每调用分配数 GiB 的 fp32 logits [链接](https://github.com/vllm-project/vllm/pull/43327)
- **#43257** 针对 `head_dim>=512`（Gemma 4 全局 attention 层）调优 Triton unified_attention，在 H100 上实现 1.49–1.69× 端到端加速 [链接](https://github.com/vllm-project/vllm/pull/43257)
- **#42175** Gemma4：将 FlashAttention 4（FA4）设为 Hopper/Blackwell 所有层的默认后端，并为 FA 后端新增 `mm_prefix` 双向 attention 支持 [链接](https://github.com/vllm-project/vllm/pull/42175)
- **#42971** 修复 DFlash 中因 lookahead block 缺失导致 KV cache 前缀块被推测解码写入污染的问题 [链接](https://github.com/vllm-project/vllm/pull/42971)
- **#43468** 修复 OffloadingConnector 的 `BlockStored` 事件缺少完整元数据（parent_block_hash、token_ids、block_size）的问题 [链接](https://github.com/vllm-project/vllm/pull/43468)
- **#43556** Mamba 线性 attention 模块重构：将 `BailingMoELinearAttention` 和 `MiniMaxText01LinearAttention` 合并至统一目录 [链接](https://github.com/vllm-project/vllm/pull/43556)

### Issues 值得关注

- **#43559** 启用 prefix caching 与 MTP 投机解码（Qwen3.6 35B-A3B）组合时分类精度下降约 20%，原因待查 [链接](https://github.com/vllm-project/vllm/issues/43559)
- **#43308**（已关闭）Gemma 4 在 v0.21.0 中 KV cache 容量暴增约 10×，由 sliding-window/global 混合 attention + shared KV 层导致 [链接](https://github.com/vllm-project/vllm/issues/43308)

---

## SGLang

### Merged PRs / Commits 直推 main

- **#24737** 合并 FlashInfer Cute-DSL MLA attention：基于 CuTe-DSL 的 FlashInfer 内核实现 MLA 的 absorb 路径，DeepSeek 系列推理关键优化 [链接](https://github.com/sgl-project/sglang/commit/50e0b3b77f2779f526a8c8d7b4054f314d5c1936)
- **#26513** 修复 FlashInfer SWA 在 `merge_state` 路径中 EXTEND-with-prefix 时窗口计算不正确的问题 [链接](https://github.com/sgl-project/sglang/commit/12e28bdf0c6583bea96e3ac5aace84588df26a12)
- **#26515** 修复 `unified_attention_with_output` split-op 中 MLA absorb 路径的 Optional K/V 处理 [链接](https://github.com/sgl-project/sglang/commit/8ca09a30f18d8461169b84163ef9210dbf597972)
- **#26514** 将 Flex attention causal/decode mask 暴露为静态方法，便于外部复用 [链接](https://github.com/sgl-project/sglang/commit/b429a30428b03783a542c2d34e6e20301c56575c)
- **#26412** 修复 FlashInfer 后端 SWA 及 cross-attention 路径中 `fixed_split_size` 未正确传递的问题 [链接](https://github.com/sgl-project/sglang/commit/770c51b1272e293124c61ad86d080835f51757fd)
- **#26517** 新增 attention 后端单元测试矩阵，覆盖所有 `(backend × method × forward-mode × shape × runner-mode × layout)` 组合 [链接](https://github.com/sgl-project/sglang/commit/f66f56c6bd1a3dd168bf40866f5b03ab3aa79041)
- **#26378** bench_serving 新增 Zipfian 共享前缀采样，用于测量不同分布下 prefix cache 命中率 [链接](https://github.com/sgl-project/sglang/pull/26378)

### Open PRs 值得关注

- **#26615** SWA prefix cache LRU 驱逐新增窗口感知：正确驱逐超出滑动窗口的节点，显著提升长多轮 SWA 前缀缓存命中率 [链接](https://github.com/sgl-project/sglang/pull/26615)
- **#26607** 修复 DeepSeek V4 PD prefill 被 SWA 池大小错误截断的问题 [链接](https://github.com/sgl-project/sglang/pull/26607)
- **#26274** 为 DeepSeek V4 启用 top-k index 缓存（KV index cache），256K 输入场景吞吐提升约 17% [链接](https://github.com/sgl-project/sglang/pull/26274)
- **#25957**（draft）Context Parallelism 重构：将 zigzag 和 interleave 两种 CP 策略统一至 `ContextParallelStrategy` 抽象，修复 CLI flag 扩散和 attention mask 正确性问题 [链接](https://github.com/sgl-project/sglang/pull/25957)
- **#26602** 为 FP8 MoE 模型新增支持 LoRA 的 `sgl_flashinfer_trtllm` 后端，使用双流重叠将 LoRA decode 吞吐从约 45% 提升至 65–67% [链接](https://github.com/sgl-project/sglang/pull/26602)
- **#25909** 修复 AMD/ROCm 上 Kimi K2.5 使用 aiter attention 后端时 PCG/BCG CUDA graph 捕获失败 [链接](https://github.com/sgl-project/sglang/pull/25909)

### Issues 值得关注

- **#26629** FlashInfer MIS（Multi-Item Scoring）使用 `uint16` 存储位置，超过 65535 token 的条目会静默整数溢出，导致 MIS 分数完全错误 [链接](https://github.com/sgl-project/sglang/issues/26629)
- **#26618** MIS 与 radix cache 联合使用时，FlashInfer 接收到的是全序列 delimiter 索引而非 prefix-hit 后的残差索引，产生错误 attention 分数 [链接](https://github.com/sgl-project/sglang/issues/26618)
- **#26611** RFC：DP Attention 缺乏 prefix 感知路由，导致共享前缀请求每 `dp_size` 次才命中一次缓存；提议新增 `prefix_match` 路由模式 [链接](https://github.com/sgl-project/sglang/issues/26611)

---

## TensorRT-LLM

### Merged Commits 直推 main

- **#14635** 改进 attention 后端自动选择逻辑，使框架能更精确地挑选最优 backend [链接](https://github.com/NVIDIA/TensorRT-LLM/commit/f6ba936179b19e9dc8d3dcc05eefa0039cfdbe56)
- **#14279** 为 `thop.attention` 调用点添加派生属性，减少散落在各处的手动参数计算 [链接](https://github.com/NVIDIA/TensorRT-LLM/commit/09bad734e1972452e33fd62936b0444b361bb7b4)
- **#13498** 修复 NVFP4 引擎大小估算及 trtllm-bench 中 attention DP batch size 计算错误 [链接](https://github.com/NVIDIA/TensorRT-LLM/commit/7443f1d05f0f75fa53241b0e80561424345788ae)

### Open PRs 值得关注

- **#14618** 将 FlashInferTrtllmGenAttention 设为默认 attention 后端，重构 `thop.attention` 调用为显式 kwargs 以便后端切换 [链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14618)
- **#14057** AutoDeploy 新增 disaggregated 服务支持（prefill/decode 分离），含 KV cache 传输和 MLA 支持 [链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14057)
- **#13719** 修复 V2 KV cache 中 SWA 窗口大小未传入 FMHA kernel 的问题：调度层正确失效了超窗口 block，但 kernel 层从未获知窗口尺寸，导致注意力计算错误 [链接](https://github.com/NVIDIA/TensorRT-LLM/pull/13719)
- **#12544** 为 trtllm-gen attention 路径新增 NVFP4 KV cache 量化支持，含 buffer 构建和量化 scale 处理 [链接](https://github.com/NVIDIA/TensorRT-LLM/pull/12544)
- **#14231** 修复多模态模型中 KV cache prefix block reuse 被错误启用的问题：自动禁用未嵌入多模态信息的 block 哈希 [链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14231)
- **#14569** 重构 `thop.attention` API：将 sequence-typed kwargs 展开为标量/tensor 形式，并将 `rotary_embedding_*` 统一重命名为 `rope_*` [链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14569)
- **#13713** 加固 disaggregated KV cache 传输管线：改进取消处理、生命周期管理和静默终止语义 [链接](https://github.com/NVIDIA/TensorRT-LLM/pull/13713)
- **#14194** 弃用 AutoDeploy 中的 legacy Triton attention 后端，改用新版 triton paged attention [链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14194)

---

## Blogs & 长文

- **Accelerating Long-Context Inference with Skip Softmax in NVIDIA TensorRT LLM**（2026-03-16）— Skip Softmax 作为稀疏 attention 算法集成进 FlashAttention kernel，对 exp 值约为 0 的 attention block 跳过计算，Llama 3.3 70B 在 50% sparsity 下 TTFT/TPOT 最高加速 1.4×，近无损精度 [链接](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)
- **DeepSeek-V4 on Day 0: From Fast Inference to Verified RL with SGLang and Miles**（2026-04-25）— SGLang Day-0 部署 DeepSeek-V4，涵盖 ShadowRadix prefix cache、HiSparse CPU KV 扩展、FlashMLA / FlashInfer 内核整合 [链接](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)

---

## 横向观察

今日三个框架均在加速 **FlashInfer 深度集成**：TensorRT-LLM 将 `FlashInferTrtllmGenAttention` 设为默认后端，SGLang 合并了 FlashInfer Cute-DSL MLA 内核，vLLM 同时推进 FlashInfer XQA decode 路径（#43232）并修复了 FlashInfer MLA decode 的关键 LSE bug（#43919）。FlashInfer 正在成为三大框架的共同底层 attention 内核层。

与此同时，**MLA（Multi-head Latent Attention）支持的纵深化**是另一条主线：vLLM 在为 MLA 实现 Prefill Context Parallelism，SGLang 为 MLA 引入 Cute-DSL 内核并修复 absorb 路径，TensorRT-LLM 的 AutoDeploy disaggregated 服务也已纳入 MLA 支持。三家在 MLA 上的竞争态势从"有没有"转向"有多快、有多并行"。
