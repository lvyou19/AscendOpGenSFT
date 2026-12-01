# Dataset Distillation 使用指南

用于批量生成 AscendC 算子、采集 Claude API 轨迹，并清洗为 SFT 训练数据。

- **批跑**：`run_benchmark_ascendc.sh`，默认自动采集并清洗；加 `--no-trace` 可关闭。
- **交互采集**：`trace_claude.sh`，启动带轨迹采集的交互式 Claude，退出后自动清理。

仓库已包含所需内容，无需下载其他 benchmark 仓库：

- 工具：`AscendOpGenSFT/dataset_distillation/`
- 数据：`AscendOpGenSFT/benchmark/NPUKernelBench/`

## 1. 运行前准备

准备 CANN 环境：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

批跑会启动 `claude -p`，因此需要确保 Claude 能加载 AscendC 相关配置：

| 配置方式 | 配置位置 | 运行目录 |
|----------|----------|----------|
| 项目级 | 项目的 `.claude/`、`CLAUDE.md` | 在项目根目录运行 |
| 全局级 | `~/.claude/` | 可在其他目录运行，但脚本和数据路径要写对 |

推荐统一在项目根目录运行，并为脚本、benchmark 和输出目录使用绝对路径。相对路径均以当前工作目录为基准。

### 认证配置

默认沿用现有 Claude 配置：

- 已在 `settings.json` 配置 `ANTHROPIC_AUTH_TOKEN`：无需额外操作，proxy 使用 `passthrough` 模式透传认证。
- 使用环境变量时，proxy 使用 `override` 模式：

```bash
export ANTHROPIC_API_KEY=sk-xxx
export ANTHROPIC_BASE_URL=https://...
export ANTHROPIC_MODEL=<实际模型名>
```

也可以将 `proxy/claude-code-proxy/.env.example` 复制为同目录下的 `.env` 集中配置；同名环境变量优先。启动日志中的 `[auth] mode=...` 会显示实际认证模式。

## 2. 批量运行

以下示例从包含 `AscendOpGenSFT` 的项目根目录执行：

```bash
cd /path/to/tilelang2ascendc-ops-generator

bash AscendOpGenSFT/dataset_distillation/run_benchmark_ascendc.sh \
    --benchmark-dir /path/to/AscendOpGenSFT/benchmark/NPUKernelBench \
    --level 1 \
    --ids "3,4" \
    --npu-list "4,5" \
    --output ./output/level_1
```

| 参数 | 说明 |
|------|------|
| `--benchmark-dir` | 必填，包含 `level<N>/` 的 benchmark 根目录 |
| `--level` | 必填，Level 编号 |
| `--ids "3,4"` | 指定逗号分隔的算子 ID |
| `--range 1-30` | 指定连续 ID 范围；与 `--ids` 至少提供一个，同时提供时优先使用 `--range` |
| `--npu 0` | 单 NPU，默认 `0` |
| `--npu-list "4,5"` | 多 NPU 并行；指定后忽略 `--npu` |
| `--output` | 必填，算子和批跑报告输出目录 |
| `--no-trace` | 不启动 proxy，也不执行清洗 |
| `--proxy-port=N` | 固定 proxy 端口；默认自动探测，与 `--no-trace` 互斥 |

多 NPU 模式下，NPU 之间并行、单个 NPU 内串行。多窗口运行时，请分配不重叠的算子 ID，并使用不同的 `--output` 目录；各窗口可分别设置自己的 API Key 和上游地址，端口默认自动错开。

## 3. 查看产出

### 算子与批跑报告

位于 `--output` 目录：

```text
output/level_1/
├── 3_Add/                 # kernel、设计文档、trace.md、performance.json 等
├── 4_Abs/
├── batch_report.md        # 每个算子的状态与耗时
└── npu_<id>.log           # 多 NPU 模式日志
```

### API 轨迹与 SFT 数据

每次批跑创建独立目录，不会覆盖历史轨迹：

```text
AscendOpGenSFT/dataset_distillation/proxy/claude-code-proxy/cc_traces/batch_<时间戳>/
├── <算子名>.db            # 每个算子的 API 轨迹，不同于算子目录中的 trace.md
└── cleaned/
    ├── pass/              # 合格的 SFT 样本
    ├── fail/              # 未通过样本
    ├── eval_report.json   # NPU 精度评测结果
    ├── check_report.json  # 数据集检查结果
    └── clean.log          # 清洗日志
```

## 4. 只重新清洗

已有轨迹 DB 时，无需重新生成算子：

```bash
TRACE_DIR=AscendOpGenSFT/dataset_distillation/proxy/claude-code-proxy/cc_traces/batch_xxxx
export EVAL_NPU_LIST="4,5"
export CLEAN_JOBS=4          # 可选，默认 4
export CLEAN_TIMEOUT=1800    # 可选，单算子超时秒数，默认 1800

bash AscendOpGenSFT/dataset_distillation/proxy/clean_pipeline.sh \
    "$TRACE_DIR" ./output/level_1 "$TRACE_DIR/cleaned/"
```

精度验证脚本已内置。慢算子出现 TIMEOUT 时可调大 `CLEAN_TIMEOUT`。

## 5. 交互式轨迹采集（可选）

```bash
bash AscendOpGenSFT/dataset_distillation/trace_claude.sh
```

启动后进入正常交互式 Claude，退出时自动停止 proxy 并打印轨迹位置。实时查看地址为启动日志中的 `http://127.0.0.1:<port>/trace`。

常用选项：

- `--keep`：退出 Claude 后保留 proxy。
- `--print-base-url`：只打印上游地址。
- `-- <参数>`：将后续参数传给 Claude，例如：

```bash
bash AscendOpGenSFT/dataset_distillation/trace_claude.sh -- -p "回复:ok" --model <模型名>
```

注意：该入口使用 `--dangerously-skip-permissions` 启动 Claude，仅适用于可信的内部开发环境。

## 6. 常见问题

| 问题 | 处理方式 |
|------|----------|
| proxy 启动失败 | 检查依赖：`pip install uvicorn fastapi litellm` |
| 上游返回 401 | 配置 `ANTHROPIC_API_KEY`，或在 Claude settings 中配置 `ANTHROPIC_AUTH_TOKEN` |
| 未采集到算子轨迹 | 确认日志中有 `[trace] 本次采集端口: N`，并检查 `http://127.0.0.1:N/` |
| 一直等待 worker | 算子仍在执行，查看终端进度或 `npu_<id>.log` |
| 清洗失败或 0 PASS | 查看 `cleaned/clean.log`、`eval_report.json` 和 `check_report.json` |
| 评测大量 TIMEOUT | 调大 `CLEAN_TIMEOUT`，建议不低于 900 秒 |

完整参数可随时查看：

```bash
bash AscendOpGenSFT/dataset_distillation/run_benchmark_ascendc.sh --help
```
