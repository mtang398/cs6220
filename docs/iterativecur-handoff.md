# 在另一台机器继续实验

所有本机实验已停止，研究 goal 已暂停。**默认运行队列为空，Bayer01 也不自动安排。** 本文中的命令是可选入口，不是需要全部执行的任务清单。

## 已完成与未完成

- c-67：三种原论文方法各十次，以及两个候选各十次，已归档。两个候选未体现实质收益。
- Bayer01：目标秩 500、1000 的三种方法各五次，已归档；全部未达到相对误差 2e-7。
- Bayer01 秩 1500：按用户要求中断，未产生完整 CSV，没有可续算的 checkpoint。
- Bayer01 其余秩，以及论文其他矩阵/实验：未执行。当前没有经过验证的新方法，slides/report 仍为未完成稿。

完整范围、调用次数与本机耗时估计见 [耗时清单](iterativecur-runtime-estimates.md)。源代码与论文设置的差异见 [来源核对](iterativecur-source-audit.md) 和 [实验设置](iterativecur-experiment-plan.md)。

## 环境与数据

需要 Python 3.10 或更高版本，以及可运行 `svdsketch` 的 MATLAB。移交脚本仅使用 Python 标准库。本机实测为 MATLAB R2023b Update 6；论文使用 R2025a。更换版本时需记录差异。

仓库包含固定版本的作者源码、许可证和 c-67、Bayer01、G7Jac200 数据文件，不需要另行下载这三份数据。`literature/IterativeCUR_code/provenance.json` 和 `dataset-provenance.json` 记录来源及校验和。MAWI 数据不在仓库中。

## 查看任务，不运行

在 clone 后的仓库根目录执行：

```bash
python scripts/run_iterativecur_tasks.py
```

不会启动 MATLAB，也不会创建运行目录。可选任务为 `c67`、`c67-candidate`、`c67-joint-candidate`，以及 `bayer-500` 到 `bayer-4000`（步长 500）。已完成任务不需要重新跑；保留入口是为了可重复执行。

论文其他实验的源码已保留，但尚未全部整理为经过核对的独立运行入口。尤其 §5.3 和 Low-Rank PD 存在未解决的设置差异，不能将原仓库默认 shell 脚本当作已经核对过的论文配置直接批量启动。

## 选择任务

例如，只准备 Bayer01 秩 2000，不运行：

```bash
python scripts/run_iterativecur_tasks.py --task bayer-2000 --output results/transfer/preparation-check
```

确实决定运行后，使用一个新的输出目录并显式添加 `--execute`：

```bash
python scripts/run_iterativecur_tasks.py --task bayer-2000 --output results/transfer/hostA-run01 --execute --matlab matlab
```

Windows 下可把最后的 `matlab` 换成带引号的完整路径，例如 `"C:\Program Files\MATLAB\R2023b\bin\matlab.exe"`。建议使用新机器原生的 Python 和 MATLAB；脚本不依赖原机器的绝对目录。

重复 `--task` 可串行运行多个明确选择的任务，例如 `--task bayer-2000 --task bayer-4000`。没有时间上限；失败时停止该队列。已有输出目录会被拒绝，以免覆盖实验记录。中断后采用新目录重新开始该任务；没有逐次试验续算功能。

运行入口从已冻结的 manifest 重建作者源码和 driver，逐文件检查 SHA-256。算法、计时范围、重复次数、误差评测和停止规则保持对应 manifest 的设置。R2023b 所需的局部函数位置调整也按原 manifest 重建并核对。

## 输出与结果解释

每个任务在新的输出目录中保存：

- `environment.json`：机器、Python 和任务来源；MATLAB 版本同时写入日志。
- `execution-state.json`：启动/结束状态、退出码、整批经过时间。
- `launcher.log`：MATLAB 原始输出。
- `raw/*.csv` 和 `results.json`：完整原始结果与哈希。
- `build/author`：本次实际运行的源码副本，Git 默认忽略。

MATLAB 原始 harness 在整组结束时才写出 CSV。长时间没有新日志不等于无计算；每次构建后的完整误差评测可能远慢于构建本身。不要把整批经过时间与 CSV 的 `time`（构建时间）混用。

**新机器的数据单独保留。** 若要在新机器比较候选与 baseline，应在同一机器运行对应的完整比较；不要把本机 baseline 时间与新机器候选时间拼成加速比。固定秩比较需要报告实际返回行列数、实际误差和是否达到目标精度。

本机历史结果位于 `results/iterativecur/paper/` 下的 `raw/` 子目录及两个 comparison JSON。可在不运行 MATLAB 的情况下重新读取：

```bash
python scripts/analyze_iterativecur_paper_c67.py
python scripts/analyze_iterativecur_paper_bayer01.py
```

这些分析器读取本机历史目录；新机器的独立运行由移交入口生成各自的 `results.json`，不会混入历史汇总。

## 移交验证范围

移交入口用所有 11 个已准备配置验证了源码、数据和 driver 的重建与哈希一致性。没有为验证入口重新执行大规模 MATLAB 实验。原始 driver 已用于之前完成的实验或准备好的 Bayer 网格；新机器的 MATLAB 兼容性须以实际运行日志为准。
