# inference_scaling

自回归语言模型的 training-free 推理扩展。当前主线为 **精确推演条件重要性采样（Exact-Rollout Conditional IS）**，统一支持 NVIDIA CUDA vLLM、昇腾 `vllm-ascend`、Hugging Face Transformers 与远程 OpenAI `/v1/completions` 引擎。
算法侧（`arllm/pipeline.py`）与服务侧（`serve/reasoner.py`、`serve/server.py`）完全收敛分层；CLI、HTTP 服务和性能评测共用 [`settings/inference.json`](settings/inference.json) 或 `settings/presets/*.json` 硬件预设。

## 快速开始

在已安装兼容 vLLM（昇腾 `vllm-ascend` 或 NVIDIA CUDA `vllm`）的环境中：

```bash
python -m pip install -e ".[serve,evaluation]"
python -m inference_scaling.serve                                                     # 读取默认 settings/inference.json
python -m inference_scaling.serve --settings settings/presets/ascend_910b3_tp2.json   # 昇腾 910B3 TP=2 BF16 开箱预设
python -m inference_scaling.serve --settings settings/presets/cuda_gpu_bf16.json      # 80–96GB NVIDIA GPU BF16 开箱预设
python -m inference_scaling.serve --settings settings/presets/cuda_gpu_fp8.json       # 40–96GB NVIDIA GPU 在线 FP8 预设
python -m inference_scaling.serve --settings settings/presets/cuda_gpu_24g_mxfp4.json # 24GB 单卡 L4/4090 在线 mxfp4 预设
python -m inference_scaling.serve --settings settings/presets/openai_remote.json      # 远程 OpenAI /v1/completions 引擎预设
INFERENCE_SCALING_SETTINGS=settings/presets/cuda_gpu_bf16.json python -m inference_scaling --dataset math500 --reward self_certainty
INFERENCE_SCALING_SETTINGS=settings/presets/ascend_910b3_tp2.json python -m inference_scaling --dataset math500
```

启动前设置权重路径和 `ar.engine.vllm.tensor_parallel_size`（或直接使用 `settings/presets/` 中对应硬件预设）。卡数、上下文与并发需满足设备内存容量，
部署步骤见[服务文档](src/inference_scaling/serve/README.md)，完整十组无截断 GPU 推理期扩展实测与 14 组矢量配图见[全量 GPU 实测报告](docs/reports/FULL_GPU_SCALING_EXPERIMENTS.md)（机器可读真值数据见 [`PAPER_DATA_PACKAGE.json`](docs/reports/PAPER_DATA_PACKAGE.json)）。

### 通用默认与硬件预设对照

| 通用默认（`settings/inference.json`） | 当前默认值与推荐用法 |
| --- | --- |
| 默认模型与引擎 | `Qwen/Qwen3.8-27B`；`backend = "vllm"`、`device = "npu"`、`dtype = "bfloat16"`、`tensor_parallel_size = 1`（GPU / 远程部署请选用下表对应 preset） |
| 奖励信号（`run.reward`） | 默认配置与 BF16/FP8/昇腾/远程预设当前为 `"consilience"`（`initial_penalty=1.5, incomplete_penalty=2.0`），24GB `mxfp4` 预设为 `"self_certainty"`（温度归一化全词表 KL 均值 + `incomplete_penalty=1.5`）。**实测选型**：短中答及非思考/低中思考推荐 `--reward self_certainty`；32K 原生长 CoT 推荐 `--reward consilience` |
| 奖励温度 / 评分温度 | `self_certainty`: `0.25 / 0.7`；`consilience`: `2.0 / 0.7`；`verifier`: `0.1`（`source="dataset"` 或 `"vote"`，`pool_size=8`） |
| 外部 IS 规模参数 `(W, S)`<br>（`candidate_count / rollout_count / stages`） | 全部预设统一默认生产档 **`candidate_count = 4, rollout_count = 1, stages = 2`**（约 `4×` 词元槽位 / `2.55×` 延迟）；HTTP 请求 `scaling` 字段可按次覆盖：极简高性价比档 `{"candidate_count": 2, "stages": 4}`（约 `2.6×` 槽位）、重型冲榜档 `{"candidate_count": 8, "stages": 4}`（约 `8–13×` 槽位） |
| 内部自动调度 | 单路完整推演条件重要性采样（Exact-Rollout CIS）：首轮全并行完整推演（零串行试探、零中途强杀）+ 奖励无关的自然终止优先过滤 + 尺度安全置换不变分类采样（校准 ESS）+ 观测长度自适应多阶段前缀锁定与后缀精炼（KV 页自动对齐：昇腾 `1536` / GPU `1024` / 24GB mxfp4 `832`） |
| 概率统计 | 跨平台预掩码标量统计 `scalar_self_certainty = true`（昇腾与 NVIDIA vLLM `0.25–0.35+` 均零额外评分前向；远程 OpenAI 预设自动关闭） |
| 全局采样与基线默认 | `temperature = 0.7`、`top_p = 0.95`、`top_k = 20`、`token_penalty = null`；对比基线默认 `beam.num_beams = 8`、`best_of_n.samples = 8`、`run.seed = 20260808`、`run.draws = 1` |
| 引擎与服务默认 | `gpu_memory_utilization = 0.88`（GPU 预设 `0.90–0.92`）、`stream_interval = 8`、`enforce_eager = false`、`enable_prefix_caching = true`、`max_concurrent_requests = 2` |

| 硬件预设（`settings/presets/`） | 后端 / 设备 / 量化 | `TP` / 显存占比 | `context_window` | 默认思考档位 | 默认 `run.reward` | IS 默认 `(W, K, S)` |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| [`ascend_910b3_tp2.json`](settings/presets/ascend_910b3_tp2.json) | `vllm` / `npu` / BF16 | `2` / `0.88` | 原生（`null`） | `xhigh` (131072) | `consilience` | `(4, 1, 2)` |
| [`cuda_gpu_bf16.json`](settings/presets/cuda_gpu_bf16.json) | `vllm` / `cuda` / BF16 | `1` / `0.90` | 原生（`null`） | `xhigh` (131072) | `consilience` | `(4, 1, 2)` |
| [`cuda_gpu_fp8.json`](settings/presets/cuda_gpu_fp8.json) | `vllm` / `cuda` / FP8 | `1` / `0.90` | `16384` | `xhigh` (131072) | `consilience` | `(4, 1, 2)` |
| [`cuda_gpu_24g_mxfp4.json`](settings/presets/cuda_gpu_24g_mxfp4.json) | `vllm` / `cuda` / `mxfp4` | `1` / `0.92` | `8192` | `low` (4096) | `self_certainty` | `(4, 1, 2)` |
| [`openai_remote.json`](settings/presets/openai_remote.json) | `openai` / `remote` | — | `32768` | `xhigh` (131072) | `consilience` | `(4, 1, 2)` |

其他对比算法（`sample`、`greedy`、`beam`、`best_of_n`、`mh`、`mh_power`）保持可用。[算法与适用条件](docs/methods/ALGORITHMS.md#alg-conditional-is)

### 长度与采样配置

| 字段 | 含义与默认值 |
| --- | --- |
| `ar.max_new_tokens` | 单条输出总长，含思考与最终内容；`null` 表示使用剩余原生上下文（无人工截断） |
| `ar.engine.context_window` | 输入与输出合计容量；`null` 自动读取模型配置（如 `Qwen3.8-27B` 为 `262144`、`Qwen3/Qwen4` 为 `40960`、`DS-R1-1.5B` 为 `32768`）；受限显存预设显式收紧（FP8 `16384` / 24GB `8192` / Remote `32768`） |
| `ar.thinking` | 默认档位为 `xhigh`（默认思考预算 `131072` tokens）；24GB `mxfp4` 预设默认 `low`（`4096` tokens） |
| `ar.output.sampling_scope` | `thinking`：IS/MH 选定思考段后，由基模型续写最终内容（可选 `finish_sampling` 解耦正文采样温度） |

显式档位映射为 `low → 4096`、`medium → 16384`、`xhigh → 262144`；`none` 关闭思考。
也可单独指定 `thinking_budget`。思考预算耗尽后关闭思考段，继续生成最终内容；客户端 `max_tokens` /
`max_completion_tokens` 进一步限制生成总长。这些上限针对单条序列，全部候选的计算量另行累计。
[完整预算规则](docs/SETTINGS.md#arthinking)

## 目标分布

给定提示 $`x`$、基础分布 $`p(y\mid x)`$、奖励 $`r(x,y)`$ 和温度 $`\tau>0`$，考虑 KL 正则化目标：

```math
\max_{\pi(\cdot\mid x)}
\left\{\sum_y\pi(y\mid x)r(x,y)
-\tau D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\,\|\,p(\cdot\mid x)\right)\right\},
\qquad \sum_y\pi(y\mid x)=1.
```

加入归一化约束后，一阶条件给出闭式解：

```math
\pi_r(y\mid x)=
\frac{p(y\mid x)\exp\{r(x,y)/\tau\}}
{\sum_{y'}p(y'\mid x)\exp\{r(x,y')/\tau\}}.
```

IS 与奖励 MH 以此为目标；有限候选宽度 `W` 与有限精炼阶段/更新轮次分别产生近似误差。
奖励只参与选择，模型参数保持固定。

<a id="算法"></a>
<a id="奖励"></a>
## 算法与奖励

| `--algorithm` | 行为 |
| --- | --- |
| `sample` | 按共用采样策略生成一次，作为 Base |
| `greedy` / `beam` | 逐 token 贪心 / beam search（默认 `num_beams = 8`） |
| `best_of_n` | 生成 N 条完整序列，选择奖励最高者（默认 `samples = 8`） |
| `is` | 精确推演条件 IS（Exact-Rollout CIS）：首轮全并行完整推演 + 自然终止优先 + 校准 ESS 分类采样 + 观测长度自适应多阶段后缀精炼（默认 `W=4, S=2, rollout_count=1`） |
| `mh` | 奖励目标的后缀 MH，可选完整候选池和冻结历史 proposal |
| `mh_power` | 以幂分布 $`p(y\mid x)^\alpha`$ 为目标的后缀 MH |

| `--reward` | 序列评分 |
| --- | --- |
| `self_certainty` | 评分段上全词表 $`D_{\mathrm{KL}}(U\Vert p_t)`$ 的均值，默认评思考段 |
| `consilience` | 末段 top-K 置信度均值减去加权首段均值，默认评思考段 |
| `verifier` | `source=dataset` 对照参考答案；`source=vote` 使用答案一致比例。IS/MH 的投票参照池在搜索前冻结 |

CLI 还接受 `--dataset gsm8k|math500`、`--model ar` 和 `--output`。默认算法为 `is`、数据集为 `gsm8k`，
未指定奖励时读取 `run.reward`。`sample`、`greedy`、`beam` 和 `mh_power` 不使用奖励。
参数定义见[设置说明](docs/SETTINGS.md)；公式、算法步骤、关键代码与限制集中在[算法文档](docs/methods/ALGORITHMS.md)。

<a id="推理服务"></a>
<a id="执行优化"></a>
## 推理服务与执行优化

[推理服务](src/inference_scaling/serve/README.md)提供 OpenAI Chat Completions 与 Anthropic Messages 接口，
支持思考与内容流式交付、工具调用和请求级预算。服务读取同一默认奖励与 IS 配置。

执行层提供跨请求连续批处理、前缀 KV 复用、共享准入控制、长尾老化保护与死循环检测；
`Self-Certainty` 与 `Consilience` 直接复用生成期的预掩码标量概率统计（零额外评分前向）。具体实现见[rollout 调度](docs/methods/ROLLOUT_SCHEDULING.md)
及[后端与计量](docs/methods/ALGORITHMS.md#11-共同执行实现)。

## 质量与性能结果

| 报告 / 数据 | 主要结果 |
| --- | --- |
| [精确推演条件重要性采样：全量 GPU 推理期扩展实验报告](docs/reports/FULL_GPU_SCALING_EXPERIMENTS.md) | 覆盖 **Exp 1–10 全部无截断实测**（每模型 2,281 题官方五任务全集、5 组对齐 SFT–RL 基准、29,104 条配对样本奖励判别力剖析、超参/温度/长度敏感性、多阶段因果救活与 P95 尾延迟 SLA、以及 4B–35B-MoE 跨尺寸多思考档位前沿实测），含 **14 组无损矢量图表**：`Qwen3-1.7B` 5/5 全面击败 `BoN-8 (Self-Certainty)`（`50.32% → 53.27%`）；`Qwen3-8B MATH-500` 达 **`89.60%`**（零显存、快 43% 反超 `PRM-7B`，`W=2, 4-stg` 以 1/6 词元槽位反超 `BoN-16`）；32K 长思维链 `DS-R1-1.5B` 零验证器 `IS (Consilience)` 达 **`90.80%`** 直接反超 GRPO `DeepScaleR-1.5B`（`90.40%`）并自动压缩思考长度 `-27.3%`；`AIME 24+25 (med8k)` 上 `Qwen3-30B-A3B` 暴涨 **`+18.33 pp`**（`51.67% → 70.00%`，胜 `BoN-8` `+8.33 pp`），`Qwen4-35B-A3B-FP8` 无思考亦拉升 **`+13.33 pp`**（`63.33% → 76.67%`） |
| [机器可读全量实验数据包](docs/reports/PAPER_DATA_PACKAGE.json) | 收录 Exp 1–10 全部精确指标、难度分层、7 学科、P50/P90/P95 延迟、32K 压缩、精确 McNemar `p` 值、多阶段翻盘案例及跨领域雷达图数据 |

默认配置依据质量与成本对照选定，通用长度预算保持独立。配对性能与质量入口为
[`scripts/benchmark_is_gpu.py`](scripts/benchmark_is_gpu.py)，默认运行 `--study latency`（同题对照 `Base` 与配置中的 `IS`），
亦支持 `--study rewards`（同题对照 `base / is / bon-consilience / is-self-certainty`）。
[指标与命令](docs/SETTINGS.md#性能评测)

## 输出

结果位于 `<output>/<dataset>/ar/<algorithm>[-<reward>]/<fingerprint>/`：

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 生效设置、源码/模型/数据身份与运行环境 |
| `records.jsonl` | 逐题输出、答案判分、奖励、算法摘要、分阶段成本与耗时 |
| `executions.json` | 各次执行的状态、运行级计算量与墙钟时间 |
| `summary.json` | 准确率及区间、pass@k、长度、失败和成本汇总 |

同一指纹续跑缺失记录；增加 `run.draws` 可追加重复次数。FLOPs 以 `2 × 参数量 × 前向 token 位置数` 估算，
包括全部候选、补全、评分与最终内容生成。取消或抢占后的不完整计量显式标记，输出 TPS 与内部生成 TPS 分开报告。

<a id="安装"></a>
<a id="测试与目录"></a>
## 安装与测试

默认昇腾环境沿用已安装的 PyTorch、vLLM 和 vllm-ascend，安装本仓库时使用 `.[serve,evaluation]`。
NVIDIA vLLM 使用 `.[vllm,serve,evaluation]`，Transformers 使用 `.[gpu,evaluation]`；
替换后端时需按[概率统计与流式能力](docs/SETTINGS.md#arengine)调整相应设置。

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

源码分为 `app/`（CLI 入口、严格配置与计量）、`datasets/`（内置基准与判题）、`arllm/`（算法、多后端、奖励与收敛管道）、`serve/`（OpenAI / Anthropic 双协议流式 HTTP 服务）与 `shared/`（模型无关概率核与基础原语），全量 267 项单元测试通过。
`online-speculation` 已完整移至[独立分支 `codex/online-speculation`](https://github.com/xchang1121/inference_scaling/tree/codex/online-speculation)，保留原项目文件及提交历史。
日常运行数据保存在 Git 忽略的 `results/` 中，全量实测报告与数据位于 `docs/reports/`。

<a id="历史实现"></a>
<a id="历史结果"></a>
## 历史实现与结果

- dLLM、训练及早期 IS 组合保存在[归档分支 `archive/legacy-dllm-training-is`](https://github.com/xchang1121/inference_scaling/tree/archive/legacy-dllm-training-is)。
- 2026 年 11 月早期小规模评测报告、昇腾早期工程日志及 `experiments/qwen38-20261106/` 归档材料完整保留于归档分支 `archive/legacy-reports-202611`。
