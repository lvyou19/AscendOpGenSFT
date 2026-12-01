# 快速上手 · 从零部署到跑通

> **一句话**：两种用法，配置同一套（key/上游/模型用你已有的，零新增）——
> ① **批跑**：直接跑 `run_benchmark_ascendc.sh`，自动完成批量生成算子 + 采集轨迹 + 清洗成训练数据（端口自动探测，无需传参；不想采集加 `--no-trace`）；
> ② **交互模式**：`trace_claude.sh` 一条命令启动带轨迹采集的交互式 claude，退出自动收摊（见下文专节）。

---

## 第一步：准备项目和 benchmark 数据

以下示例均以 **CANNBot 项目根目录**为工作目录。批跑工具随项目提供，位于 `AscendOpGenSFT/dataset_distillation/`，不在 benchmark 仓库中。

```bash
cd /path/to/tilelang2ascendc-ops-generator

# 已有 benchmark 数据时可跳过 clone
git clone -b br_data_distribution_update https://gitcode.com/sijiaali/ascendc-kernelgen-data.git /path/to/ascendc-kernelgen-data
```

> **注意**：批跑脚本会调用 `claude -p` 生成算子，claude 需要加载 AscendC 相关 skill。如果使用项目级 skills（`.claude/skills/`），必须在包含该 `.claude` 目录的项目根目录下运行；如果使用全局 skills（`~/.claude/skills/`），可在其他目录运行，但要相应调整脚本路径。

### 项目级配置与全局配置

批跑脚本会在**当前工作目录**启动 `claude -p` 子进程，因此配置安装位置会影响运行目录的选择：

| 配置方式 | 配置位置 | 运行目录要求 |
|----------|----------|--------------|
| 项目级配置 | 项目根目录下的 `.claude/skills/`、`.claude/agents/`、`.claude/settings*.json`、`.claude/hooks/`，以及 `CLAUDE.md` | 在包含这些配置的项目根目录运行，确保子进程加载完整项目配置 |
| 全局配置 | `~/.claude/skills/`、`~/.claude/agents/`、`~/.claude/settings.json` 等 | 所需依赖均已全局安装时，可在其他目录运行；脚本路径需改为绝对路径或正确的相对路径 |

**无论使用哪种配置，都推荐统一在项目根目录运行。** 当前脚本仍有一些路径以当前工作目录为基准：

- `--output ./output/...` 等相对路径会写到当前工作目录下，建议直接使用绝对路径；
- Shell 脚本会根据当前工作目录定位 Claude 项目的 `.jsonl` 轨迹目录；
- 最后的 `generate_report_dynamic.py` 使用 `.claude/skills/...` 相对路径，不在项目根目录运行时可能跳过 `final_batch_report.md`，但不影响各算子的 `trace.md`、基础批跑报告和轨迹清洗；
- proxy 启停和清洗脚本基于批跑脚本自身目录定位，不受当前工作目录影响。

全局配置下从其他目录运行的示例：

```bash
bash /absolute/path/to/AscendOpGenSFT/dataset_distillation/run_benchmark_ascendc.sh \
    --benchmark-dir /absolute/path/to/ascendc-kernelgen-data/npu_benchmark \
    --level 1 \
    --ids "3,4" \
    --npu 0 \
    --output /absolute/path/to/output/level_1
```

工具目录结构如下：

```
AscendOpGenSFT/dataset_distillation/
├── run_benchmark_ascendc.sh     ← 批跑入口（批量生成算子，默认采集+清洗）
├── trace_claude.sh              ← 交互模式入口（单个 claude 窗口采集轨迹）
└── proxy/                        ← 所有支撑脚本（不用手动跑）
    ├── trace_proxy.sh              proxy 启停（端口自动探测）
    ├── clean_pipeline.sh            一键清洗（shell 串联 5 步，不依赖 claude）
    ├── clean/                       清洗脚本（含内置精度验证）
    │   ├── export_training.py
    │   ├── prepare_for_training.py
    │   ├── batch_evaluate.py
    │   ├── check_dataset.py
    │   └── eval/                    内置精度验证（无需外部 skill）
    │       ├── evaluate_ascendc.sh
    │       ├── verification_ascendc.py
    │       └── msprof_perf_summary.py
    └── claude-code-proxy/           proxy 程序
        ├── server.py                   FastAPI 主程序
        ├── trace_db.py                 实时分库引擎
        ├── .env.example                配置模板（仅覆盖模式需要）
        └── static/trace.html           轨迹查看页
```

---

## 第二步：配置（按方式 A / B 二选一）

### 方式 A · 声明环境变量（推荐）

声明三个环境变量就行了（就是你平时跑 claude 的那套配置，通常已经配好）：

```bash
export ANTHROPIC_API_KEY=sk-xxx           # ① key
export ANTHROPIC_BASE_URL=https://...     # ② 上游地址
export ANTHROPIC_MODEL=glm-5.2            # ③ 模型名
```

- proxy `.env` 不需要创建；环境变量优先于 `.env` 同名项；
- key 配一处即可：批跑/换 key 用环境变量 `ANTHROPIC_API_KEY`；已配在 claude `settings.json` 里的 token 变量名是 `ANTHROPIC_AUTH_TOKEN`（配了它就什么都不用 export，proxy 自动透传）；
- 换 key 就重新声明 `ANTHROPIC_API_KEY`；多窗口各声明各的 key，天然隔离，不用改任何共享文件；
- **注意**：模型名必须是具体名字（如 `glm-5.2`），不要用 `claude-*`/sonnet/haiku 类名——那类名会被 proxy 按 `BIG_MODEL` 映射重写（默认 gpt-4.1，发到上游就错了）；想用 claude 系名可同时设 `BIG_MODEL`/`SMALL_MODEL` 指到真实模型名。

### 方式 B · 覆盖模式（原方式）

在 proxy 侧集中配 key，转发时替换客户端认证（适合"key 统一放服务端管理"的用法）：

```bash
cd AscendOpGenSFT/dataset_distillation/proxy/claude-code-proxy/
cp .env.example .env
```

编辑 `.env`（示例：Kimi 上游；**只有 `ANTHROPIC_API_KEY` 必填**，其余按需）：

```bash
ANTHROPIC_API_KEY="sk-xxx"                        # ⭐ 必填：proxy 统一使用的 key（方式 B 的定义）
ANTHROPIC_BASE_URL="https://api.kimi.com/coding/" # 上游；默认官方 api，shell 已 export 同名变量时可省
PREFERRED_PROVIDER="anthropic"                    # 可省：批跑脚本未检测到配置时自动注入 anthropic
BIG_MODEL="k3"                                    # 可省：仅当 claude 用 claude 系模型名（如 claude-sonnet-*）
SMALL_MODEL="k3"                                  #       时才需要映射到真实模型；具体模型名则原样透传
```

> **同名环境变量优先于 `.env`**。`.env` 配好后，临时换 key / 多窗口分 key 不用再改文件：
>
> ```bash
> ANTHROPIC_API_KEY=sk-窗口2的key bash AscendOpGenSFT/dataset_distillation/run_benchmark_ascendc.sh ...
> ```
>
> 只覆盖你 export 的那一项，`.env` 其余配置（上游、模型映射等）继续生效。

### 两种模式怎么判定

启动时 proxy 会打印一行 banner（如 `[auth] mode=passthrough (auto: ...) | upstream=...`）：

| 场景 | 生效模式 |
|------|----------|
| 配了 `ANTHROPIC_API_KEY`（环境变量或 .env，环境变量优先） | override（覆盖，=原方式） |
| 没配 `ANTHROPIC_API_KEY` | passthrough（透传 claude settings.json 里 `ANTHROPIC_AUTH_TOKEN` 的认证） |
| 想强制指定 | `export CC_AUTH_MODE=override` 或 `passthrough` |

### 其他配置

CANN 环境：

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

claude 的 `settings.json` 不需要配 `ANTHROPIC_BASE_URL`（批跑脚本自动注入 proxy 地址，跑完即恢复直连）。

---

## 第三步：跑命令 ⭐

```bash
cd /path/to/tilelang2ascendc-ops-generator

bash AscendOpGenSFT/dataset_distillation/run_benchmark_ascendc.sh \
    --benchmark-dir /path/to/ascendc-kernelgen-data/npu_benchmark \
    --level 1 \
    --ids "3,4" \
    --npu-list "4,5" \
    --output ./output/level_1
```

**参数说明**：

| 参数 | 必填 | 含义 |
|------|:---:|------|
| `--benchmark-dir` | ✅ | 算子描述文件根目录，脚本会读取其中的 `level<N>/` 子目录 |
| `--level` | ✅ | Level 编号（1/2/3/4） |
| `--ids "3,4"` | ✅* | 指定算子编号列表，使用英文逗号分隔 |
| `--range 1-30` | ✅* | 指定连续算子编号范围 |
| `--npu-list "4,5"` | | 多 NPU 列表；指定后进入多卡并行模式，并忽略 `--npu` |
| `--npu 0` | | 单 NPU 设备 ID，默认 `0`；仅在未指定 `--npu-list` 时生效 |
| `--output` | ✅ | 算子产出目录 |
| `--no-trace` | | 禁用轨迹采集和清洗（默认采集并清洗）；与 `--proxy-port=N` 互斥 |
| `--proxy-port=N` | | 固定 proxy 端口为 N（默认自动探测空闲端口，多窗口无需错开） |

> `--ids` 和 `--range` **至少指定一个**；如果同时指定，脚本优先使用 `--range` 并忽略 `--ids`。NPU 参数均可省略，此时等价于 `--npu 0`。

---

## 多窗口并行（多个 API Key）

当算子量大、一个 key 不够用时，开多个窗口各跑一部分算子——典型场景是**同一上游/模型、多个 key 分摊**（也可以每窗口不同上游）。**端口自动错开，key 各自隔离，无需改任何共享文件**：

**窗口 1**（Kimi key）：
```bash
export ANTHROPIC_API_KEY=sk-kimi
export ANTHROPIC_BASE_URL=https://api.moonshot.cn/anthropic
bash AscendOpGenSFT/dataset_distillation/run_benchmark_ascendc.sh \
    --benchmark-dir /path/to/ascendc-kernelgen-data/npu_benchmark \
    --level 1 --range 1-30 --npu-list "0,1,2,3" \
    --output ./output/level_1
```

**窗口 2**（GLM key）：
```bash
export ANTHROPIC_API_KEY=sk-glm
export ANTHROPIC_BASE_URL=https://open.bigmodel.cn/api/anthropic
bash AscendOpGenSFT/dataset_distillation/run_benchmark_ascendc.sh \
    --benchmark-dir /path/to/ascendc-kernelgen-data/npu_benchmark \
    --level 1 --range 31-60 --npu-list "4,5,6,7" \
    --output ./output/level_1_window2
```

**关键点**：
- 每个窗口 export 自己的 key/上游即可，互不干扰（透传模式下 key 跟着各自进程走）
- 算子 ID 不要重叠（窗口 1 跑 1-30，窗口 2 跑 31-60）
- **不同窗口建议使用不同的 `--output` 目录**，避免 `batch_report.md`、NPU 日志和锁文件互相覆盖或竞争
- 旧用法仍兼容：想固定端口传 `--proxy-port=8799`（占用即报错，不自动跳换）；想用共享 `.env` 的 key 走方式 B

---

## 交互模式：单独开 claude 窗口采集（可选）

不跑批跑，只想在**交互式 claude** 里干活（如打磨单个算子）并记录轨迹：

```bash
bash AscendOpGenSFT/dataset_distillation/trace_claude.sh
```

自动起 proxy → 进入正常交互 claude（和平时无差别）→ 退出时自动收摊并打印轨迹位置。claude 以 `IS_SANDBOX=1` + `--dangerously-skip-permissions` 启动，**免权限确认**（内部算子生成环境）。**配置与批跑同一套，零新增**；上游地址自动从环境变量 / 项目 `.claude/settings.*.json` / 全局 `~/.claude/settings.json` 取（优先级从高到低），key 和模型由 claude 自己带。

| 变体 | 作用 |
|------|------|
| `--keep` | 退出 claude 后保留 proxy，继续看轨迹 UI（手动 `kill -- -<pgid>` 停） |
| `-- -p "hi" --model glm-5.2` | `--` 之后的参数原样透传给 claude |
| `--print-base-url` | 只打印将使用的上游地址（排查配置用） |
| `ANTHROPIC_API_KEY=sk-x bash AscendOpGenSFT/dataset_distillation/trace_claude.sh` | 换 key（同批跑姿势） |

- 实时轨迹 UI：启动 banner 里的 `http://127.0.0.1:<port>/trace`；
- 轨迹落 `cc_traces/session_<时间戳>/`（与批跑的 `batch_` 目录区分），**每个会话一个 `sess_<短id>.db`**（`/clear` 换新话题自动拆新库，`--continue` 恢复续写原库）；
- 多窗口：每个窗口各跑一条命令即可（端口自动错开）；与批跑同时开互不影响；
- 不采集就照旧直接敲 `claude`。

---

## 第四步：看产出（3 类）

### ① 算子 kernel 代码 → `--output` 目录

```
output/level_1/
├── 3_Add/
│   ├── model_new_ascendc.py    ← 生成的 AscendC kernel
│   ├── design/ docs/           （设计 / 开发文档）
│   └── perf_report.md          （性能报告）
├── 4_Abs/
└── batch_report.md             （批量执行报告）
```

### ② 算子轨迹 db（每算子独立） → proxy 目录下

```
AscendOpGenSFT/dataset_distillation/proxy/claude-code-proxy/cc_traces/batch_20260721_145351/
├── 3_Add.db         ← 算子 3 的完整 API 轨迹
├── 4_Abs.db         ← 算子 4 的完整 API 轨迹
└── trace.db         ← fallback（非算子请求，可忽略）
```

> 每次批跑生成独立目录（`batch_年月日_时分秒`），**重跑不覆盖**。

### ③ SFT 训练集（最终目标） → batch 目录里的 `cleaned/`

```
AscendOpGenSFT/dataset_distillation/proxy/claude-code-proxy/cc_traces/batch_20260721_145351/cleaned/
├── check_report.json （检测报告：多少 PASS / FAIL）
├── eval_report.json  （NPU 评测报告）
├── pass/             ← ⭐ 通过的样本（SFT 训练数据）
└── fail/             （失败的样本）
```

---

## 跑通后的终端输出

```
[trace] proxy ready (port=51923)
[auth] mode=passthrough (auto: ANTHROPIC_API_KEY 无值) | upstream=https://... | provider=anthropic | ...
[trace] 本次采集端口: 51923
[14:53:54] 所有 worker 已启动，准备 wait
[15:35:07] [NPU 12] ✅ 算子 4: 4_Abs.py 完成 (2473s)
[15:43:47] [NPU 11] ✅ 算子 3: 3_Add.py 完成 (2993s)
[15:43:47] ✅ wait 返回
[15:43:47] 清洗使用 NPU: 11,12
[clean] 清洗启动（2 个算子，NPU=11,12，jobs=4）
[clean] ① export_training...        ✅ 2/2
[clean] ② prepare...                ✅
[clean] ③ batch_evaluate...         ✅ PASS=1 FAIL=0 ERROR=1
[clean] ④ check_dataset...          ✅ pass=0, fail=12
[clean] 清洗完成：PASS=0, FAIL=12（合格数据在 cleaned/pass/）
[15:44:07] 批跑完成
```

> 清洗的详细日志在 `cleaned/clean.log`（python 完整输出）。

---

## 跑不通怎么办

| 问题 | 原因 | 解决 |
|------|------|------|
| `proxy 启动失败` | uvicorn 没装 | `pip install uvicorn fastapi litellm` |
| `[auth] mode=...` 怎么读 | banner 显示实际生效的认证模式/上游/模型映射 | `override`=用 proxy key；`passthrough`=透传你的 token |
| 上游 401 | 哪都没配 key（环境变量/`.env` 无 `ANTHROPIC_API_KEY`，settings.json 也没配 `ANTHROPIC_AUTH_TOKEN`） | `export ANTHROPIC_API_KEY=sk-xxx` 再跑，或配 proxy `.env`，或在 settings.json 配 `ANTHROPIC_AUTH_TOKEN` |
| `CC_AUTH_MODE=...` 启动即报错 | override 没配 key / passthrough 配了非 anthropic provider | 按 banner/报错提示修，或 unset 让它自动判定 |
| 端口探测失败 | 自动重试 5 次均失败 | 极少见；可 `--proxy-port=N` 手动指定 |
| 批跑结束提示"未采集到任何算子轨迹" | claude 没走 proxy（罕见；`--settings` 注入已实测优先于环境变量和 settings.json） | 检查 claude 版本是否过旧；确认终端里 `[trace] 本次采集端口: N` 后手动 `curl http://127.0.0.1:N/` 验证 proxy 在 |
| 卡在 `准备 wait` | 某个算子还没跑完 | 正常等（看 ✅ 日志判断进度） |
| `wait 返回` 后卡住 | 清洗阶段报错 | 看 `cleaned/clean.log` |
| 清洗 0 PASS | 算子精度不达标或 JSON 格式不对 | 看 `cleaned/eval_report.json` 和 `check_report.json` |
| 评测全 ERROR（`ModuleNotFoundError: msprof_perf_summary`） | skill 迁到 `community/ops` 后 `verification_ascendc.py` 的相对路径落空 | 更新到最新 `batch_evaluate.py`（自动注入 PYTHONPATH）；旧版可手动 `export PYTHONPATH=<cannbot-skills>/ops/ops-profiling/scripts` |
| 评测大量 TIMEOUT | `--timeout` 太小，慢算子 clean build + 全量用例可达 400–600s | 用 `CLEAN_TIMEOUT` 调大（默认已为 1800s，建议不低于 900s） |

### 不重跑算子，只重新清洗

算子轨迹 db 已经在 batch 目录里了，直接调清洗脚本：

```bash
export EVAL_NPU_LIST="4,5"
export CLEAN_JOBS=4            # 可选：并发数（默认 4）
export CLEAN_TIMEOUT=1800      # 可选：单算子评测超时秒数（默认 1800）
bash AscendOpGenSFT/dataset_distillation/proxy/clean_pipeline.sh \
    AscendOpGenSFT/dataset_distillation/proxy/claude-code-proxy/cc_traces/batch_xxxx/ \
    ./output/level_1 \
    AscendOpGenSFT/dataset_distillation/proxy/claude-code-proxy/cc_traces/batch_xxxx/cleaned/
```

> 慢算子（cholesky 等）clean build + 全量用例实测需 400–600s，`CLEAN_TIMEOUT` 建议不低于 900s，否则真通过的算子会被误判为 TIMEOUT（TIMEOUT 与 ERROR 一样强制整组进入 `fail/`）。

> **精度验证脚本已内置**：`proxy/clean/eval/` 随工具一起分发，`batch_evaluate.py` 只使用内置的 `evaluate_ascendc.sh`，**不再搜索 `.claude/skills/` 或 `~/.claude/skills/`**。需要临时换版本时用 `--eval-script` 或 `EVAL_ASCENDC_SH` 显式覆盖；`OPS_PROFILING_SCRIPTS` 可覆盖 `msprof_perf_summary.py` 的位置（默认与验证脚本同目录）。

---

## 附：冒烟测试

**批跑**：跑 2 个小算子验证全流程：

```bash
bash AscendOpGenSFT/dataset_distillation/run_benchmark_ascendc.sh \
    --benchmark-dir /path/to/ascendc-kernelgen-data/npu_benchmark \
    --level 1 --ids "3,4" --npu-list "4,5" \
    --output ./smoke_test
```

跑通后应该看到：算子目录 ✓ → 算子 db ✓ → `cleaned/pass/` 有合格样本 ✓。

**交互模式**：一条命令快速验证（不进交互界面，`-p` 模式问一句就退）：

```bash
bash AscendOpGenSFT/dataset_distillation/trace_claude.sh -- -p "回复:ok" --model <你的模型名>
```

跑通后应该看到：`[trace] proxy ready` + `[auth] mode=...` banner ✓ → claude 正常回复 ✓ → 退出后自动杀 proxy 并打印轨迹路径 ✓（该路径下 `trace.db` 存在）。
