# Attention Daily — 2026-06-15

## TL;DR

- **TRT-LLM #14396**：新提实验性 cascade attention 内核，在 decoder MMHA 场景报告 **4.6× 加速**，通过 `TRTLLM_ENABLE_CASCADE_MMHA` 环境变量 opt-in。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14396))
- **SGLang #28027**：SharedMLA 共享内存 L2 KV cache 池，MLA 系模型（DeepSeek V2/V3、Kimi、GLM-4）在 TP8 下 host DRAM 降低 **87.5%**，延迟无回归。([链接](https://github.com/sgl-project/sglang/pull/28027))
- **vLLM #43050**：MLA prefill 启用 FlashAttention-4 静态 FP8 融合输出，H100/B200 精度已验证。([链接](https://github.com/vllm-project/vllm/pull/43050))
- **Blackwell SM12x 全面推进**：vLLM #41834 为 DeepSeek V4 Flash 稀疏 MLA 打通 RTX 5090/GB10（SM120/SM121）支持；TRT-LLM #15347 修复 SM121 上 MLA chunked prefill 与 KV cache reuse 被意外禁用的 bug。([vLLM](https://github.com/vllm-project/vllm/pull/41834) · [TRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/pull/15347))
- **SGLang #27469（已合入）**：DFlash speculative decoding 路径新增 sliding window attention draft 层支持。([链接](https://github.com/sgl-project/sglang/commit/8c5320b37e99816ea000b3ecb34a0a89b3fa608d))

---

## vLLM

### Merged PRs

（今日无明确合入记录）

### Open PRs 值得关注

- **#43050** MLA prefill 启用 FA4 FP8 融合输出：FlashAttention-4 后端为 MLA prefill 开启静态 FP8 输出，省去后续单独转换步骤，H100 与 B200 精度验证通过。([链接](https://github.com/vllm-project/vllm/pull/43050))
- **#41834** DeepSeek V4 Flash 稀疏 MLA 支持 SM120/SM121：为消费级 Blackwell（RTX 5090、DGX Spark GB10）打通 FlashInfer 稀疏 MLA attention 后端，含 FP8 KV cache、prefix cache 及 MTP speculative decoding 修复。([链接](https://github.com/vllm-project/vllm/pull/41834))
- **#40835** Triton 后端 INT4 per-token-head KV cache 量化：在 Triton attention 后端新增 INT4 KV cache 量化，GSM8K 精度约 91%，进一步压缩显存。([链接](https://github.com/vllm-project/vllm/pull/40835))
- **#35703** `--attn-pack-size N` 多 FullAttention 层共享单 KV 页：针对大型混合 Mamba 模型（如 Qwen3.5-397B）因 Mamba state 尺寸迫使大 block_size 而压低 prefix cache 命中率的问题，将 N 个 FullAttention 层的 KV 打包到同一 page。([链接](https://github.com/vllm-project/vllm/pull/35703))
- **#44409** 混合模型跨 KV cache group prefix 命中的两阶段分配：修复 Gemma-4 等混合模型中 local 命中与 external KV 同时触发时重复分配同一物理 block 的竞态，先完成全部 group 的 local touch，再统一分配 external blocks。([链接](https://github.com/vllm-project/vllm/pull/44409))
- **#45614** 修复混合 Mamba 模型在 EAGLE 推测解码下的 prefix cache 边界错误：Mamba recurrent state 无法安全回滚到的位置被错误视为可复用 prefix，修复 clamp 逻辑后 unsafe reuse 消除。([链接](https://github.com/vllm-project/vllm/pull/45614))
- **#45357** 异步调度 + PD KV consumer 场景的 KV block 提前释放竞态修复：在飞行中 step 完成前延迟归还 KV block，防止 RDMA/NIC 写入操作访问已被复用的 block。([链接](https://github.com/vllm-project/vllm/pull/45357))
- **#45617** 恢复 FP8-KV scales 睡眠唤醒后被重置为 1.0 的 bug：`init_fp8_kv_scales()` 唤醒时无条件覆盖 checkpoint 校准值，修复后同时适用于 `Attention` 与 `MLAAttention`。([链接](https://github.com/vllm-project/vllm/pull/45617))
- **#44857** Mamba attention 模块重构（最终部分）：mamba2 attention 并入统一模块，ShortConv 从 CustomOp 改为 PluggableLayer。([链接](https://github.com/vllm-project/vllm/pull/44857))

### Open Issues 值得关注

- **#45562** ROCm MI300X MiniMax-M3-MXFP8 FP8 KV cache 精度严重下降（gsm8k ≈ 0.0），根因为 `fp8e4m3fn` 与 `fp8e4m3fnuz` dtype 混用，对应修复为 #45563。([链接](https://github.com/vllm-project/vllm/issues/45562))
- **#40420** TurboQuant INT4 KV cache 在 chunked prefill 路径下 ~185K tokens 时 OOM 崩溃整个 engine。([链接](https://github.com/vllm-project/vllm/issues/40420))

---

## SGLang

### Merged PRs

- **#28192** 恢复 EAGLE V2 draft worker 中 `index_share_for_mtp_iteration` 优化：NSA/DSA 模型在第一次 MTP draft 步中可复用 `topk_indices`，避免 N+1 次冗余计算（已合入 2026-06-15）。([链接](https://github.com/sgl-project/sglang/pull/28192))
- **#27469（commit）** DFlash 新增 sliding window attention draft 层支持：speculative decoding 路径下 DFlash 可服务带 SWA 的模型（已合入 2026-06-14）。([链接](https://github.com/sgl-project/sglang/commit/8c5320b37e99816ea000b3ecb34a0a89b3fa608d))

### Open PRs / Issues 值得关注

- **#28027** SharedMLA L2 KV cache 共享池：MLA 模型所有 TP rank 产出相同 compressed KV，POSIX 共享内存只保存一份，TP8 下 host DRAM 降低 87.5%，延迟无回归。([链接](https://github.com/sgl-project/sglang/pull/28027))
- **#28161** SWA leaf-lock 早释放优化接入 Unified Cache：`SGLANG_OPT_SWA_RELEASE_LEAF_LOCK_AFTER_WINDOW` 在 UnifiedRadixCache 上之前静默失效，PR 补全接入并修复触发的 cascade-evict 崩溃。([链接](https://github.com/sgl-project/sglang/pull/28161))
- **#28144** 修复 TRTLLM MHA 路径 FP8 KV cache scale 传递错误：Q 未经动态量化直接传入 FlashInfer BMM scale，修复后正确传入 `q_scale * k_scale * layer.scaling` 与 `v_scale`。([链接](https://github.com/sgl-project/sglang/pull/28144))
- **#27868** 修复 Qwen3.5 CUDA 双流 overlap 回归：PR #25885 AMD 适配代码意外将 CUDA GPU 的 attention `alt_stream` 重叠也锁入 HIP 分支，此 PR 还原 CUDA 路径。([链接](https://github.com/sgl-project/sglang/pull/27868))
- **#28185** 线性注意力 prefix cache 的 int8 checkpoint 池：为 Mamba/GDN/KDA 的 MambaRadixCache 新增 int8 状态池，显存占用减半，可缓存 prefix 数量翻倍，精度影响约 1%。([链接](https://github.com/sgl-project/sglang/pull/28185))
- **#27563** HiSparse 支持 NIXL DRAM KV 目标：扩展 disaggregated prefill/decode 路径，HiSparse decode 可将 KV buffer 注册到 host DRAM 而非仅限 VRAM。([链接](https://github.com/sgl-project/sglang/pull/27563))
- **#28138** CI kernel 性能回归门控（Draft）：为 attention/MLA/RoPE/decode/CUTLASS kernel 建立 nightly baseline，每 PR ±5% 容差检测静默性能回归。([链接](https://github.com/sgl-project/sglang/pull/28138))
- **#19637（Issue）** SM120 性能优化路线图跟踪：覆盖 MLA prefill（fmha_v2_prefill_deepseek）、MLA decode（XQA）、GDN 线性注意力及 DeepSeek V4/Qwen3.5 NVFP4 的注意力调优计划，今日持续更新。([链接](https://github.com/sgl-project/sglang/issues/19637))

---

## TensorRT-LLM

### Merged PRs

（今日无明确合入记录）

### Open PRs / Issues 值得关注

- **#14396** 实验性 cascade attention 内核，4.6× MMHA 加速：为 decoder MMHA 引入 cascade attention，底层参考 FlashInfer 与 GQA 实现，通过 `TRTLLM_ENABLE_CASCADE_MMHA` 环境变量启用。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14396))
- **#15347** 修复 SM121 上 MLA chunked prefill 与 KV cache reuse 被误禁：`py_executor_creator.py` validator 未将 SM121 加入 `enable_block_reuse` 与 `enable_chunked_context` 白名单，此 PR 修补缺口。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15347))
- **#15149** 可配置预取数的 `prefetch_reuse_blocks`：调度前预探 radix tree 并将磁盘 KV 页预热到 host 内存，Kimi-K2.5 260K ISL 场景测试有吞吐提升。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15149))
- **#15106** KV cache 压缩管理器框架（仅框架）：基于 `BaseResourceManager` 建立独立 KV cache 压缩/驱逐框架，与 KVCacheManager 并行运行，具体算法由后续 PR 实现。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15106))
- **#15265** 修复 DSv4 MLA 多流 Prologue 的 `record_stream` 缺失：`TRTLLM_MLA_EXTRA_OVERLAP` 路径跨 CUDA stream 传递的权重与 KV tensor 未调用 `record_stream()`，导致偶发 `CUDA_ERROR_ILLEGAL_ADDR`。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15265))
- **#14687** Skip Softmax Attention 接口重构：将稀疏/skip-softmax attention 的公共用户配置与后端运行时 `SparseParams` 解耦，集中校准公式、调度器状态和 kernel 参数，改为 `to_sparse_params()` 下推构建。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14687))
- **#15222** Disaggregated KV cache transceiver 从 DSv4 分支大规模集成：含线程安全 shared lock、显式 shutdown/cleanup、shared-pointer agent 所有权，MLA 相关路径同步更新。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/15222))
- **#14852** 修复 FP8 MLA KV reuse workspace 尺寸计算错误：FP8 attention op 在 MLA KV reuse 开启时 workspace 大小计算有误，修复并重启被豁免的测试变体。([链接](https://github.com/NVIDIA/TensorRT-LLM/pull/14852))
- **#11799（Issue，今日活跃）** 请求为 SM120/SM121 编译 trtllm-gen FMHA cubins：consumer Blackwell 无 SM12x 专用 FMHA cubin，SM120 ISA 使用 `mma.sync.aligned.block_scale` 而非 `tcgen05`，与 SM100 cubin 不兼容，需 NVIDIA 侧适配。([链接](https://github.com/NVIDIA/TensorRT-LLM/issues/11799))

---

## Blogs & 长文

（今日 blog.vllm.ai、lmsys.org/blog、developer.nvidia.com/blog 均未检测到与 attention 相关的新文章发布。）

---

## 横向观察

**Blackwell SM12x 成为本日最大公约数**：vLLM（#41834）推进 FlashInfer 稀疏 MLA 在 RTX 5090/GB10 上运行，TRT-LLM（#15347）修复 SM121 MLA chunked prefill 白名单遗漏，SGLang（Issue #19637）持续更新 SM120 MLA prefill/decode 优化路线图，FlashInfer 侧的 FMHA cubin 缺失（TRT-LLM #11799）同时阻塞三个框架的 SM12x 支持。三家正在同一硬件窗口期密集推进 Blackwell 适配。

**MLA + FP8 正确性补丁密集落地**：vLLM 修复 FP8-KV scales 唤醒后被覆盖（#45617）、ROCm FP8 dtype 混用（#45563），SGLang 修复 FP8 Q-scale 传递缺失（#28144），TRT-LLM 修复 FP8 MLA workspace 计算错误（#14852）与 MLA 多流 `record_stream` 遗漏（#15265）——MLA FP8 路径在三个框架均处于密集正确性修复阶段，尚未进入稳定期。
