# Attention Daily — 2026-06-17

## TL;DR

- **TRT-LLM DSv4 attention 管道已 merged**：DSv4 attention op plumbing (#15384) 今日合入主线，同批的 sparse MLA backend (#15409)、attention fusion op (#15390)、runtime cache 基础架构 (#15378) 同步开放，DeepSeek-V4 完整推理栈在 TRT-LLM 中加速成型。([PR #15384](https://github.com/NVIDIA/TensorRT-LLM/pull/15384))
- **TRT-LLM SM121 MLA bug 当日发现、当日提 fix**：代码审查发现 Blackwell SM121 被 MLA block-reuse 和 chunked-prefill SM 白名单遗漏，bug report ([#15344](https://github.com/NVIDIA/TensorRT-LLM/issues/15344)) 与修复 PR ([#15434](https://github.com/NVIDIA/TensorRT-LLM/pull/15434)) 同日出现。
- **TRT-LLM KV cache manager v2 即将默认启用**：PR #15407 准备将 v2 设为默认，同步新增 KV-cache 压缩管理框架 (#15106)，标志着 KV cache 架构重构接近落地。([PR #15407](https://github.com/NVIDIA/TensorRT-LLM/pull/15407))
- **SGLang AMD 侧 DeepSeek-V4 prefill context-parallel 已 merged**：prefill CP 支持直推 main，同日还有 SharedMLA L2 KV cache pool (#28027) 与 SM90 FP8 Sparse MLA prefill JIT kernel (#25751) 持续推进。([commit](https://github.com/sgl-project/sglang/commit/a362ba9da37ef84d7c4a5ece47a94d328f6deb0b))
- **vLLM FlashAttention-4 与混合模型 prefix cache 双线并进**：FA4 FP8 KV cache (#42569) 与 SM100 headdim 256 (#42669) 两 PR 活跃开放，同时提出面向混合模型的细粒度 prefix cache RFC (#45702)。

---

## vLLM

### Merged PRs
- 无核心 attention 路径的 PR 合入。仅 [commit 040df8f](https://github.com/vllm-project/vllm/commit/040df8f2eadf164775d82a9972148070c8f48207) 修复了 attention benchmark smoke test 的 CI 脚本 (#45728)。

### Open PRs 值得关注

**FlashAttention-4**
- [#42569](https://github.com/vllm-project/vllm/pull/42569) FlashAttention-4 FP8 KV cache 支持 — FA4 路径下引入 FP8 量化 KV cache，覆盖 SM100 Blackwell
- [#42669](https://github.com/vllm-project/vllm/pull/42669) FA4 SM100 headdim 256 集成 — 扩展 Blackwell 上 FA4 支持的注意力头维度

**MLA + ROCm**
- [#45798](https://github.com/vllm-project/vllm/pull/45798) [ROCm/MLA] 通过 AITER Triton kernel 融合 RoPE + MLA KV-cache 写入
- [#45573](https://github.com/vllm-project/vllm/pull/45573) MLARoPEKVCacheCatFusionPass 改为手动融合，提升可控性
- [#45324](https://github.com/vllm-project/vllm/pull/45324) [ROCm] 修复 sparse-MLA 中无效 token kernel 返回值（应为 -1 而非 0）
- [#44544](https://github.com/vllm-project/vllm/pull/44544) [ROCm/MLA] AITER FP8 ASM prefill backend

**KV Cache**
- [#44455](https://github.com/vllm-project/vllm/pull/44455) KV-cache layout refactor 2/N：跨 attention backend 统一 K/V packing 到 content dim
- [#44389](https://github.com/vllm-project/vllm/pull/44389) Triton 软件 NVFP4 KV cache 支持
- [#45181](https://github.com/vllm-project/vllm/pull/45181) DFlash speculative decoding 支持混合 KV page size

**Prefix Cache / 混合模型**
- [#45804](https://github.com/vllm-project/vllm/pull/45804) PD disaggregation 中混合模型的 partial prefix caching
- [#45845](https://github.com/vllm-project/vllm/pull/45845) 为 Mamba/linear attention 模型正确执行 prefix-cache 保留策略
- [#45744](https://github.com/vllm-project/vllm/pull/45744) [M3] FP8 sparse GQA 支持（MiniMax-M3）

### Issues 值得关注
- [#45702](https://github.com/vllm-project/vllm/issues/45702) [RFC] 混合模型细粒度 prefix cache 命中 — 提出对 Mamba/SWA 混合模型分层追踪 prefix cache 的方案
- [#45856](https://github.com/vllm-project/vllm/issues/45856) 混合 SWA 模型并发下 EngineCore 崩溃：`Cannot get N free blocks from pool`
- [#45760](https://github.com/vllm-project/vllm/issues/45760) Kimi-K2.6 Eagle 推测解码中 MLA 对齐失败（`kimi_k2` model_type 未加白名单）
- [#45330](https://github.com/vllm-project/vllm/issues/45330) [NIXL] 异构 TP 下 GQA replication 断言失败（tp > num_kv_heads）

---

## SGLang

### Merged PRs（直推 main）
- [commit a362ba9](https://github.com/sgl-project/sglang/commit/a362ba9da37ef84d7c4a5ece47a94d328f6deb0b) **[AMD] DeepSeek-V4 unified KV attention prefill context-parallel 支持** (#27928) — AMD ROCm 上 DeepSeek-V4 prefill 侧 context parallel，支持 Qwen3.5
- [commit 800aaef](https://github.com/sgl-project/sglang/commit/800aaefc9e9e4007149074943e20a8d463e4d4b7) [AMD] 为导入的 DeepSeek-V4 unified attention kernels 添加 ATOM 来源注释 (#28392)

### Open PRs 值得关注

**MLA + KV Cache**
- [#28027](https://github.com/sgl-project/sglang/pull/28027) [HiCache] SharedMLA — 为 MLA 模型建立共享 L2 KV cache pool，减少重复 KV 存储开销
- [#28033](https://github.com/sgl-project/sglang/pull/28033) DeepSeek-V4 BF16 KV cache decode 路径支持
- [#28339](https://github.com/sgl-project/sglang/pull/28339) 预计算 FP8 KV cache inverse scale，消除逐 forward 的 reciprocal kernel 开销（B200 验证）
- [#28455](https://github.com/sgl-project/sglang/pull/28455) [AMD] 修复 DeepSeek-V4 在 gfx942（MI300X）上 FP8 KV 路径（e4m3fnuz 格式）

**Sparse Attention / MLA**
- [#25751](https://github.com/sgl-project/sglang/pull/25751) SM90 Q8KV8 FP8 Sparse MLA prefill JIT kernel（含测试与基准）
- [#27455](https://github.com/sgl-project/sglang/pull/27455) [SM120] FlashInfer sparse MLA decode for DSv4-Flash — Blackwell SM120 上 FlashInfer 稀疏 MLA 解码
- [#26639](https://github.com/sgl-project/sglang/pull/26639) [AMD] ROCm 启用 HiSparse（原生稀疏注意力）
- [#27563](https://github.com/sgl-project/sglang/pull/27563) HiSparse 支持 NIXL DRAM KV 目标（disaggregated 场景）

**Context Parallel**
- [#28463](https://github.com/sgl-project/sglang/pull/28463) [WIP][DSA] Blackwell sm100 prefill context-parallel，全局 RoPE position 轮转策略
- [#28421](https://github.com/sgl-project/sglang/pull/28421) [CP 3/N] 实现 zigzag context-parallel 策略

**Radix Cache / 混合模型**
- [#27770](https://github.com/sgl-project/sglang/pull/27770) [P/D disagg] SWA 混合模型 decode 侧 radix cache

### Issues 值得关注
- [#28420](https://github.com/sgl-project/sglang/issues/28420) [RFC] 将 UnifiedRadixCache 逻辑骨干迁移至 Rust — 预示 RadixAttention 缓存层的下一代重构
- [#28429](https://github.com/sgl-project/sglang/issues/28429)（已关闭）HiRadixCache.writing_check 导致 TP 死锁：write_backup/load_back 入队决策分歧

---

## TensorRT-LLM

### Merged PRs
- [#15384](https://github.com/NVIDIA/TensorRT-LLM/pull/15384) **[feat] DSv4 prep: attention op plumbing** — DSv4 attention 算子管道基础设施，为 sparse MLA backend、注意力融合等后续 PR 铺路，今日 **merged** ([commit](https://github.com/NVIDIA/TensorRT-LLM/commit/18cb08e10434ede6d1b2633af3bfcfa5af3ddf46))
- [#15345](https://github.com/NVIDIA/TensorRT-LLM/commit/2ef2ea57ad22e15c038914f4ceb7392ea6619250) **[feat] 启用 TRTLLM cross attention backend** — TRTLLM-Gen 内核正式支持 cross-attention（encoder-decoder 架构）

### Open PRs 值得关注

**MLA**
- [#15138](https://github.com/NVIDIA/TensorRT-LLM/pull/15138) [feat] 基于 CuteDSL 的 FP8/FP16 MLA decode attention backend
- [#15409](https://github.com/NVIDIA/TensorRT-LLM/pull/15409) [feat] DSv4 sparse MLA attention backend — DeepSeek-V4 专用稀疏 MLA 后端
- [#15434](https://github.com/NVIDIA/TensorRT-LLM/pull/15434) [fix] 将 SM121 加入 MLA SM 白名单 — 修复 issue #15344 报告的 Blackwell B300 遗漏
- [#15251](https://github.com/NVIDIA/TensorRT-LLM/pull/15251) [fix] 刷新 speculative decoding 场景下 FlashMLA 的 draft KV cache metadata

**KV Cache 架构**
- [#15407](https://github.com/NVIDIA/TensorRT-LLM/pull/15407) [chore] 默认启用 KV cache manager v2
- [#15106](https://github.com/NVIDIA/TensorRT-LLM/pull/15106) [feat] 基于 BaseResourceManager 的 KV-cache 压缩管理框架
- [#15252](https://github.com/NVIDIA/TensorRT-LLM/pull/15252) [fix] KV cache v2 recompute pause 路径修复

**Attention 通用**
- [#15204](https://github.com/NVIDIA/TensorRT-LLM/pull/15204) [feat] TRTLLM attention backend 多 FMHA 库支持，允许灵活切换底层 kernel
- [#14396](https://github.com/NVIDIA/TensorRT-LLM/pull/14396) [perf] Cascade attention 实现，声称比 MMHA 快 4.6x
- [#15429](https://github.com/NVIDIA/TensorRT-LLM/pull/15429) [feat] Blackwell 上 FlashInfer TRTLLM-Gen cross-attention 支持

### Issues 值得关注
- [#15344](https://github.com/NVIDIA/TensorRT-LLM/issues/15344) [Bug] SM121 被 MLA block-reuse 和 chunked-prefill SM 白名单（`[90, 100, 103, 120]`）遗漏；XQA JIT 内核已注释 SM121 复用 SM120 的 cubin，而 executor 层未同步，逻辑不一致

---

## Blogs & 长文

当日时间窗口内无新发布博文。最近可参考的相关长文：
- [SGLang DeepSeek-V4 Day-0 支持](https://www.lmsys.org/blog/2026-04-25-deepseek-v4/)（2026-04，SGLang 团队）— FlashMLA、HiSparse、disaggregated prefill 全链路说明
- [Build with DeepSeek V4 Using NVIDIA Blackwell](https://developer.nvidia.com/blog/build-with-deepseek-v4-using-nvidia-blackwell-and-gpu-accelerated-endpoints/)（2026-04，NVIDIA）— Blackwell + TRT-LLM 上 DSv4 性能与 MLA attention 优化

---

## 横向观察

三个框架今日均高度会聚于 **DeepSeek-V4 + MLA + 稀疏注意力** 方向：

- **TRT-LLM** 推进最激进：sparse MLA backend、CuteDSL MLA decode、attention op plumbing（已合并）三条线同时活跃；KV cache manager v2 即将成为默认，整体架构变动幅度最大。
- **SGLang** 深耕 AMD/ROCm 侧 context parallel 和 HiSparse，同时以 SharedMLA L2 pool 和 SM90 FP8 sparse MLA JIT kernel 拓展性能上限；UnifiedRadixCache 迁移 Rust 的 RFC 预示 RadixAttention 缓存层将迎来重构。
- **vLLM** MLA + ROCm 上的 AITER 融合算子最密集，FlashAttention-4 FP8+SM100 两 PR 静待合并；混合模型（SWA/Mamba）的 prefix cache 和 KV connector 问题正成为新的 bug 聚集地。

三家同日均出现 SM120/SM121（Blackwell 消费级 / B300）适配问题，提示 Blackwell 生态的兼容性工作量仍较大。
