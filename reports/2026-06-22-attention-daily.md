# Attention Daily — 2026-06-22

## TL;DR

- **vLLM 稀疏 MLA 全面铺开**：同日三 PR 并发，#46326 新增 HiSparse MLA decode 后端，#38476 为 SM80/SM121 提供 Triton sparse MLA 路径，#46275 在 AMD gfx942 上开启 split sparse decode，从 A100 到 Blackwell Spark 实现全覆盖。([#46326](https://github.com/vllm-project/vllm/pull/46326) / [#38476](https://github.com/vllm-project/vllm/pull/38476) / [#46275](https://github.com/vllm-project/vllm/pull/46275))
- **SGLang EAGLE 推测解码借 FlashInfer CUDA graph 提速 ~10%**：PR #28782 把 FlashInferAttnBackend 纳入 draft-extend CUDA graph，配合 #28854 的 sync-free prefill plan 进一步降低延迟。([#28782](https://github.com/sgl-project/sglang/pull/28782) / [#28854](https://github.com/sgl-project/sglang/pull/28854))
- **TensorRT-LLM 修复 sparse attention 致 MTP 全拒 bug**：DeepSeek-V4 sparse attention + MegaMoE DeepGEMM fast-math 组合导致 MTP 接受率从 ~2.8 崩塌至 1.02，修复后恢复正常。([#15062](https://github.com/NVIDIA/TensorRT-LLM/pull/15062))
- **TensorRT-LLM disaggregated KV transfer 集中整治**：5 个 PR 堆叠修复 NIXL transceiver 超时、in-flight 取消、V2 polling 等问题，表明 prefill-decode 分离已进入生产落地阶段。([#15181](https://github.com/NVIDIA/TensorRT-LLM/pull/15181) / [#15222](https://github.com/NVIDIA/TensorRT-LLM/pull/15222) / [#15238](https://github.com/NVIDIA/TensorRT-LLM/pull/15238))
- **vLLM KV offloading 路径系统性漏洞浮现**：Issue #46283（NixlPushConnector KV block 泄漏）与 #46027（on_request_finished 语义不一致）同日打开，指向 KV offloading 的稳定性缺口。([#46283](https://github.com/vllm-project/vllm/issues/46283) / [#46027](https://github.com/vllm-project/vllm/issues/46027))

---

## vLLM

### Merged PRs
- [#45955](https://github.com/vllm-project/vllm/pull/45955) **[ROCm] Enable kv_connector unit tests on ROCm** — 重新开启 KV connector / KV offloading 测试，此前因 MRV2 默认启用后 cross-layer KV cache 支持缺失导致测试组失败。

### Open PRs 值得关注

**稀疏 MLA 硬件矩阵补全**
- [#46326](https://github.com/vllm-project/vllm/pull/46326) **Add HiSparse MLA decode** — 新增 HiSparse 稀疏 MLA decode 后端，与 SGLang HiSparse 生态对接。
- [#38476](https://github.com/vllm-project/vllm/pull/38476) **TRITON_MLA_SPARSE backend (SM80/SM121)** — 为不支持 FlashMLA-Sparse / FlashInfer-MLA-Sparse 的 A100、DGX Spark（GB10）提供 Triton 路径，支持 GLM-5 和 DeepSeek-V3.2。
- [#46275](https://github.com/vllm-project/vllm/pull/46275) **[ROCm][DSV4] Enable split sparse decode on gfx942** — AMD gfx942（MI300X）现可使用与 gfx950 相同的 split partial/reduce Triton sparse decode 路径。
- [#46172](https://github.com/vllm-project/vllm/pull/46172) **[ROCm] Optimize rocm aiter sparse MLA indexer** — 对 topk-token=2048 的 sparse indexer 做 speed-of-light 级别优化。

**MLA 与解码并行**
- [#44573](https://github.com/vllm-project/vllm/pull/44573) **DeepSeek-V4 DCP decode support** — 为 DeepSeek-V4 Flash 添加 decode context parallel（DCP），包含 DCP-aware FlashMLA decode output/LSE merge。
- [#45227](https://github.com/vllm-project/vllm/pull/45227) **[ROCm] MLA MTP decode bug fix** — 修复 ROCm AITER MLA verification decode 的 metadata 尺寸计算和 CUDA graph padding 问题。

**前缀缓存与 KV offloading**
- [#45939](https://github.com/vllm-project/vllm/pull/45939) **Partial prefix cache primitives [1/N]** — 为 attention+Mamba 混合模型引入细粒度 prefix cache 基础设施（对应 RFC #45702）。
- [#43081](https://github.com/vllm-project/vllm/pull/43081) **DFlash 推测解码 + FlashInfer** — RTX 4090 FP8 KV cache 需 DFlash + FlashInfer 组合，此 PR 打通该路径。
- [#44389](https://github.com/vllm-project/vllm/pull/44389) **Triton NVFP4 KV cache** — 为 `--kv-cache-dtype nvfp4` 添加 Triton 路径（E2M1 FP4 打包/解包）。

**Disaggregated KV transfer**
- [#45228](https://github.com/vllm-project/vllm/pull/45228) / [#45230](https://github.com/vllm-project/vllm/pull/45230) **MoRIIO multi-node TP KV dispatch 稳定性修复** — 修复多节点 TP prefill→decode KV dispatch（涉及 MLA prefix cache 路径）及 READ-mode 稳定性问题。

### Issues 值得关注
- [#46283](https://github.com/vllm-project/vllm/issues/46283) **NixlPushConnector KV block 泄漏** — decode 侧 request 中止后 KV block 不回收，正在分析修复路径。
- [#45702](https://github.com/vllm-project/vllm/issues/45702) **[RFC] 混合模型细粒度 prefix cache** — 为 attention+Mamba 混合模型设计细粒度 prefix cache 方案，PR #45939 是第一步实现。
- [#15503-TRT类比于 vLLM] [#46027](https://github.com/vllm-project/vllm/issues/46027) **KV offloading on_request_finished 语义不一致** — 不同 offloading 层接口保证不同，可能导致 in-flight transfer 未排干即释放资源。

---

## SGLang

### Merged PRs
- [#28459](https://github.com/sgl-project/sglang/pull/28459) **FlashInfer TRTLLM MXFP8 MLA QKV 布局修复** (2026-06-17 merged) — 修复 fused MLA QKV projection 中 MXFP8 权重 scale layout 不满足 FlashInfer `M % 128 == 0` 要求的问题。

### Open PRs 值得关注

**推测解码 + FlashInfer CUDA graph**
- [#28782](https://github.com/sgl-project/sglang/pull/28782) **FlashInfer CUDA graph for EAGLE draft-extend** — 将 FlashInferAttnBackend 纳入 draft-extend CUDA graph 白名单，在线中位 E2E 延迟降低 ~10%。
- [#28854](https://github.com/sgl-project/sglang/pull/28854) **Sync-free fast_prefill_plan for EAGLE CUDA graph** — 消除 graph replay 时 device-to-host copy，叠加在 #28782 之上进一步降低延迟。
- [#28855](https://github.com/sgl-project/sglang/pull/28855) **Split init_backends + 推测解码 KV budget** — 将 speculative draft 权重正确计入 `--mem-fraction-static`，KV budget guard 新增最小可行值报告。

**Sliding Window Attention & KV 预算管理**
- [#28755](https://github.com/sgl-project/sglang/pull/28755) **Cap SWA pool sizing with chunk cache** — 启用 chunk cache 时按最大并发请求数比例收紧 SWA pool，将多余 KV budget 重定向至 full-attention pool。

**MLA & RoPE**
- [#28783](https://github.com/sgl-project/sglang/pull/28783) **[AMD] DeepSeek-V4 RoPE Triton kernel 优化** — 调整 ATOM-style GPT-J RoPE kernel launch config，HBM 带宽从 ~1.9 TB/s 提升至 ~5.3 TB/s。
- [#28865](https://github.com/sgl-project/sglang/pull/28865) **[NPU] DeepSeek-V4 chunked prefill 支持** — 为 NPU 路径添加 chunked prefill 支持。
- [#28843](https://github.com/sgl-project/sglang/pull/28843) **Fine-grained overlap WAR barrier** — attention backend 在 init_forward_metadata 预取 req_to_token/seq_lens，以 metadata-read-done event 替换全 forward barrier，提升 overlap-schedule 利用率。

### Issues 值得关注
- [#27574](https://github.com/sgl-project/sglang/issues/27574) **[RFC] Programmatic KV Cache for Agentic Workloads（高优先级）** — 提案暴露 router-initiated KV block 标记/pin 接口，使 session LRU 对 agentic 负载可感知。
- [#28659](https://github.com/sgl-project/sglang/issues/28659) **GLM-5.2 MLA + RadixAttention pipeline parallel crash** — 堆栈经过 forward_mla.py + radix_attention.py，MLA absorb core 在 PP 模式下崩溃，仍在排查中。

---

## TensorRT-LLM

### Open PRs 值得关注

**关键 Bug 修复**
- [#15062](https://github.com/NVIDIA/TensorRT-LLM/pull/15062) **Disable MegaMoE DeepGEMM fast-math under sparse attention** — DeepSeek-V4 sparse attention + MegaMoE DeepGEMM fast-math 组合使 MTP 推测解码 acceptance rate 从正常 ~2.8 崩塌至 1.02（全拒）。根因：fast-math 非结合性使 draft pass 与 verify pass token layout 不同，导致 sparse indexer hard top-k 选出不同的 KV 集合。
- [#15467](https://github.com/NVIDIA/TensorRT-LLM/pull/15467) **Sync enable_chunked_prefill 与 FlashInfer/MLA fallback gate** — 修复 chunked prefill 经 FLASHINFER_STAR_ATTENTION 或 MLA 不支持 SM 降级后 `llm_args.enable_chunked_prefill` 状态不同步问题（对应 Issue [#15463](https://github.com/NVIDIA/TensorRT-LLM/issues/15463)）。
- [#15187](https://github.com/NVIDIA/TensorRT-LLM/pull/15187) **chunked prefill + KV cache reuse token budget 修复** — chunked prefill + KV reuse 共用时，micro-batch scheduler 的 token budget 估算与实际 materialized token 数可能偏差，触发 assert。

**MLA 优化**
- [#14810](https://github.com/NVIDIA/TensorRT-LLM/pull/14810) **AutoDeploy DeepSeek-R1 MLA 多流优化** — Multi-stream MLA 并行 q_b/kv_b 计算，融合 MLA q_a + kv_a_with_mqa 为 DSV3 fused_a_gemm，面向低并发场景优化。

**Disaggregated KV Transfer（集中整治，5 PR 堆叠）**
- [#15222](https://github.com/NVIDIA/TensorRT-LLM/pull/15222) DSV4 NIXL transceiver 整合（线程安全 + lifecycle 管理） / [#15181](https://github.com/NVIDIA/TensorRT-LLM/pull/15181) / [#15356](https://github.com/NVIDIA/TensorRT-LLM/pull/15356) Disagg transfer polling 超时绑定 / [#15238](https://github.com/NVIDIA/TensorRT-LLM/pull/15238) In-flight KV transfer 取消 / [#15422](https://github.com/NVIDIA/TensorRT-LLM/pull/15422) KV transceiver teardown 死锁修复

### Issues 值得关注
- [#15503](https://github.com/NVIDIA/TensorRT-LLM/issues/15503) **KV block reuse 导致首次请求 logit 偏移** — 发现 fresh prefill 与 cache-reload 两条 attention 路径在 BF16 精度下存在 ~1 ULP 误差（max_abs ≈ 0.1），影响 golden test / 分类探针等需要跨请求 logit 一致性的场景。默认启用的 `enable_block_reuse=True` 会触发此问题。

---

## Blogs & 长文

过去 24 小时内三个团队均无新博文。近期值得补读的相关文章：

- [SGLang HiSparse: Turbocharging Sparse Attention with Hierarchical Memory](https://www.lmsys.org/blog/2026-04-10-sglang-hisparse/)（2026-04）— 通过层次化内存突破 KV cache 瓶颈，256 并发下吞吐达基线 3× 以上。
- [NVIDIA: Accelerating Long-Context Inference with Skip Softmax in TensorRT-LLM](https://developer.nvidia.com/blog/accelerating-long-context-inference-with-skip-softmax-in-nvidia-tensorrt-llm/)（2026-03）— 无需重训练的稀疏 attention 方法，TTFT + TPOT 最高加速 1.4×。
- [vLLM Triton Attention Backend Deep Dive](https://blog.vllm.ai/2026/03/04/vllm-triton-backend-deep-dive.html)（2026-03）— Triton 后端在 H100 上达到 FlashAttention-3 的 100.7% 性能，在 MI300 上实现 5.8× 加速。

---

## 横向观察

今日三家均在 **sparse MLA** 方向密集发力，但分工清晰：vLLM 补全硬件矩阵（A100 / MI300X / DGX Spark 全覆盖），SGLang 深化系统集成（HiSparse + EAGLE CUDA graph），TensorRT-LLM 则聚焦修复 sparse attention 与 MoE / speculative decoding 的组合 bug。**Disaggregated KV transfer** 同样是三家共同的稳定性战场——vLLM MoRIIO 稳定性修复、SGLang KV bootstrap race condition、TRT-LLM NIXL transceiver 整体整治同时进行，说明 prefill-decode 分离已进入生产落地阶段，各类边缘情况正在集中浮现。
