# inference_scaling

自回归语言模型的 **training-free 推理期扩展**框架。主线采用**精确推演条件重要性采样（Exact-Rollout Conditional IS）**，无需更新权重即可在数学、代码与科学推理任务上稳定放大基座模型能力；算法管道（`arllm/pipeline.py`）统一驱动 CLI 评测与 OpenAI / Anthropic 双协议流式 HTTP 服务，原生支持 NVIDIA CUDA vLLM、昇腾 `vllm-ascend`、Hugging Face Transformers 与远程 OpenAI `/v1/completions`。

<a id="安装"></a>
## 安装与快速开始

```bash
# 安装：NVIDIA vLLM 用 .[vllm,serve,evaluation]；昇腾用 .[serve,evaluation]；Transformers 用 .[gpu,evaluation]；开发测试用 .[dev]
python -m pip install -e ".[vllm,serve,evaluation]"

# 启动 OpenAI / Anthropic 兼容推理服务（按硬件切换 settings/presets/*.json）
python -m inference_scaling.serve --settings settings/presets/cuda_gpu_bf16.json

# 运行离线基准评测（支持 --dataset gsm8k|math500、--algorithm、--reward）
INFERENCE_SCALING_SETTINGS=settings/presets/cuda_gpu_bf16.json python -m inference_scaling --dataset math500 --reward self_certainty

# 运行单元测试（267 项）与配对延迟/奖励评测（--study latency|rewards）
python -m pytest
python scripts/benchmark_is_gpu.py --settings settings/presets/cuda_gpu_bf16.json --study latency
```

## 默认配置与硬件预设

- **IS 规模默认**：[`settings/inference.json`](settings/inference.json) 与全部预设统一默认 **`candidate_count = 4, rollout_count = 1, stages = 2`**（`W=4, S=2`，约 `4×` 词元槽位 / `2.55×` 延迟）；HTTP 请求 `scaling` 字段可按次覆盖（极简高性价比 `W=2, S=4`；重型冲榜 `W=8, S=4`）。内部采用首轮全并行完整推演、自然终止优先过滤、校准 ESS 分类采样与观测长度自适应多阶段后缀精炼（零中途强杀）。
- **采样与上下文**：默认 `temperature = 0.7, top_p = 0.95, top_k = 20, token_penalty = null`，`max_new_tokens = null`（使用原生上下文无截断），`sampling_scope = "thinking"`，支持零额外前向的标量统计 `scalar_self_certainty = true`（vLLM `0.25–0.35+`）。
- **奖励默认与选型**：默认配置及 BF16/FP8/昇腾/远程预设当前为 `run.reward = "consilience"`，24GB `mxfp4` 预设为 `"self_certainty"`。**全量实测建议**：短中答及非思考 / 低中思考场景选 `--reward self_certainty`，32K 原生长 CoT 选 `--reward consilience`；亦可切 `--reward verifier`（离线裁判或 `vote` 多数投票）。

| 硬件预设（`settings/presets/`） | 后端 / 量化 | `TP` / 显存占比 | `context_window` | 默认思考档位 | 默认 `run.reward` |
| --- | --- | :---: | :---: | :---: | :---: |
| [`cuda_gpu_bf16.json`](settings/presets/cuda_gpu_bf16.json) | `vllm` CUDA BF16 | `1` / `0.90` | 原生（`null`） | `xhigh` (131072) | `consilience` |
| [`cuda_gpu_fp8.json`](settings/presets/cuda_gpu_fp8.json) | `vllm` CUDA FP8 | `1` / `0.90` | `16384` | `xhigh` (131072) | `consilience` |
| [`cuda_gpu_24g_mxfp4.json`](settings/presets/cuda_gpu_24g_mxfp4.json) | `vllm` CUDA mxfp4 | `1` / `0.92` | `8192` | `low` (4096) | `self_certainty` |
| [`ascend_910b3_tp2.json`](settings/presets/ascend_910b3_tp2.json) | `vllm` Ascend BF16 | `2` / `0.88` | 原生（`null`） | `xhigh` (131072) | `consilience` |
| [`openai_remote.json`](settings/presets/openai_remote.json) | `openai` Remote | — | `32768` | `xhigh` (131072) | `consilience` |

同时内置对比算法 `sample`、`greedy`、`beam`（默认 8）、`best_of_n`（默认 8）、`mh` 与 `mh_power`。完整字段与预算规则见 [设置说明](docs/SETTINGS.md)。

## 核心实测结果（Exp 1–10，原生无截断）

- **全量五任务（每模型 2,281 题）**：`Qwen3-1.7B` 在 5/5 基准全面击败 `BoN-8 (Self-Certainty)`（均分 `50.32% → 53.27%`）；`Qwen3-8B` 默认档 `W=4, S=2` 以少 44% 词元槽位胜出总题数，重型档 `W=8, S=4` 在 `MATH-500` 达 **`89.60%`**（零额外显存、快 43% 反超 7B PRM），`W=2, S=4` 以 1/6 算力反超 `BoN-16`。
- **相对领域 RL 对照**：5 组对齐 SFT–RL 的 9 个子基准上，验证器 IS 在 8/9 胜或平最强 RL；在 32K 原生长 CoT `DeepSeek-R1-1.5B` 上，零验证器 `IS (Consilience)` 达 **`90.80%`** 直接反超 GRPO `DeepScaleR-1.5B`（`90.40%`），并免训练自动压缩思考长度 **`-27.3%`**。
- **规模放大与前沿 MoE（AIME 24+25 / HMMT）**：`med8k` 下 IS 净增益随参数量严格放大（`4B → 8B → 14B → 30B-A3B` 达 **`+18.33 pp`**，`51.67% → 70.00%`，胜 `BoN-8 +8.33 pp`）；`Qwen4-35B-A3B-FP8` 关闭思考亦拉升 **`+13.33 pp`**（`63.33% → 76.67%`），双信号 18 臂对决 `Self-Certainty` 以 `6W–2T–0L` 锁定非思考与低/中思考主信号。

完整十组实验分析与 14 组无损矢量图见 **[全量 GPU 实验报告](docs/reports/FULL_GPU_SCALING_EXPERIMENTS.md)**，全部精确数值与统计检验见 **[`PAPER_DATA_PACKAGE.json`](docs/reports/PAPER_DATA_PACKAGE.json)**。

## 代码结构与文档导航

- **源码分层**（`src/inference_scaling/`）：`app/`（CLI 入口、配置校验与可复现计量）、`arllm/`（IS/MH 算法、多后端与统一管道）、`serve/`（OpenAI / Anthropic 流式 HTTP 服务）、`datasets/`（`gsm8k` / `math500`）、`shared/`（模型无关概率核与思考切分）。
- **核心文档**：[全量 GPU 实测报告](docs/reports/FULL_GPU_SCALING_EXPERIMENTS.md) · [算法原理与实现](docs/methods/ALGORITHMS.md) · [配置与预算说明](docs/SETTINGS.md) · [Rollout 调度](docs/methods/ROLLOUT_SCHEDULING.md) · [HTTP 服务部署](src/inference_scaling/serve/README.md)。
- **归档与独立分支**：早期报告与历史评测归档于 `archive/legacy-reports-202611`，早期 dLLM/训练代码归档于 [`archive/legacy-dllm-training-is`](https://github.com/xchang1121/inference_scaling/tree/archive/legacy-dllm-training-is)，`online-speculation` 独立维护于 [`codex/online-speculation`](https://github.com/xchang1121/inference_scaling/tree/codex/online-speculation)。
