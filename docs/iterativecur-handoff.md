# 实验与复现入口

当前方法为 Connected-Component CUR（CC-CUR），实现在 `research/iterativecur/component_core_cur.m`。正式实验已经完成：c-67、G7Jac200、Bayer01 上的新方法各五次；原始基线在 c-67 上各十次，另外两个矩阵上各五次。结果见 [正式汇总](../results/iterativecur/formal-comparison/component-formal-summary.json)。默认任务队列为空。

## 环境与数据

本机实验使用 MATLAB R2023b Update 6、八个计算线程，每个批次从 `rng(3, 'twister')` 开始。论文环境为 R2025a；具体设置保存在各批次的 `preparation-manifest.json`。新方法是确定性的，五次调用用于观察运行时间变化。

执行入口只需要 Python 标准库及 MATLAB。分析和绘图需要 `requirements-course-project.txt` 中的 Python 依赖，文档构建使用 Tectonic。仓库保留作者源码、许可证、来源校验和及 c-67、Bayer01、G7Jac200 数据，无须重新下载这三份矩阵。

## 当前比较使用的任务

| 任务 | 内容 |
|---|---|
| `c67` | c-67 三种原始基线，各十次 |
| `g7jac200-500-baselines-five` | G7Jac200，输出大小 500，三种原始基线各五次 |
| `bayer-500` | Bayer01，输出大小 500，三种原始基线各五次 |
| `c67-component-five` | 当前方法，c-67，五次 |
| `g7jac200-500-component-five` | 当前方法，G7Jac200，输出大小 500，五次 |
| `bayer01-500-component-five` | 当前方法，Bayer01，输出大小 500，五次 |

在项目目录执行下列命令，只列出任务：

```bash
python scripts/run_iterativecur_tasks.py
```

准备一组 G7 比较，不启动 MATLAB：

```bash
python scripts/run_iterativecur_tasks.py \
  --task g7jac200-500-baselines-five \
  --task g7jac200-500-component-five \
  --output results/transfer/preparation-check
```

实际运行时指定另一个新目录，并添加 `--execute`：

```bash
python scripts/run_iterativecur_tasks.py \
  --task g7jac200-500-baselines-five \
  --task g7jac200-500-component-five \
  --output results/transfer/hostA-run01 \
  --execute --matlab matlab
```

`--matlab` 可替换为带引号的 MATLAB 可执行文件完整路径。任务串行执行，没有运行时间上限。已有输出目录会被拒绝，以保留实验记录。新机器上的比较应同时重跑对应基线和新方法，不能把不同机器的构造时间拼成加速比。

## 输出和计时

每个任务保存环境、准备配置、启动日志、退出状态、原始 CSV 和结果校验信息。`build/author` 是执行用的源码及数据副本，Git 忽略该临时目录；正式比较的归档材料保存在 `raw/`。

CSV 中的 `time` 是完整构造时间，包括新方法的排序、选点、QR 更新、停止检查、因子提取和构造记录保存。矩阵加载及作者原始误差评测在构造计时之外。整批经过时间与构造时间不同；完整误差评测可能占据大部分运行时间。

作者的基线程序在整批结束后写出 CSV。长时间没有新日志不能单独说明进程停止。达到输出大小上限的结果同时报告实际误差及目标精度是否达到。

## 复查现有正式结果

```bash
python scripts/analyze_component_formal.py
CS6220_PYTHON=python CS6220_TECTONIC=tectonic bash scripts/build-iterativecur.sh
```

正式汇总使用 G7 新五次基线、三个新方法五次批次，以及已有 c-67 十次和 Bayer01 五次基线，不混入初步试跑。分析器固定这一历史比较的来源；新机器运行结果应保存在独立目录并另行比较。

旧的运行耗时清单和其他候选入口保留作历史记录，不构成待执行任务。当前没有安排更高秩的 Bayer01 实验。
