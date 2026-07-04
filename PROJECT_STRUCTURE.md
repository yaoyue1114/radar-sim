# Radar Sim — 项目结构详解

## 1. 整体架构

```
radar-sim/                        # 项目根目录
│
├── lib/                          # 核心工具库（底层原子能力）
├── simulator/                    # 仿真引擎（组合 lib + demo 构建端到端流程）
├── visualization/                # 可视化模块（教学+展示）
├── tutorials/                    # 教程脚本（一键运行可视化）
├── scenarios/                    # 场景配置数据（YAML）
├── data/                         # 数据存储（开发中）
├── processing/                   # 信号处理算法（开发中）
├── ml/                           # 机器学习框架（开发中）
└── demo/                         # 理论验证 Demo（7 个阶段，已验证通过）
```

**设计分层：**

| 层次 | 目录 | 定位 | 状态 |
|------|------|------|------|
| **基础层** | `lib/` | 原子功能：参数、信号生成、目标模型、验证 | ✅ 完成 |
| **仿真层** | `simulator/` | 端到端仿真：发射→回波→处理→检测 | ✅ 完成 |
| **教学层** | `visualization/`, `tutorials/` | 交互式教学：原理动画、时频域对比 | ✅ 完成 |
| **算法层** | `processing/` | 信号处理算法重构 | 🚧 规划中 |
| **优化层** | `ml/` | ML 训练与优化 | 🚧 规划中 |
| **知识库** | `demo/` | 19 个理论验证 Demo（学习参考） | ✅ 完成 |
| **配置** | `scenarios/configs/` | YAML 场景配置 | ✅ 完成 |
| **数据** | `data/raw/`, `data/processed/` | 仿真数据存储 | 🚧 规划中 |

---

## 2. 模块详细说明

### 2.1 lib/ — 核心工具库

每个文件是一个独立的原子能力，可被任何上层模块复用。

| 文件 | 命名解释 | 核心能力 | 依赖 |
|------|---------|---------|------|
| `radar_params.py` | 雷达系统参数 | 封装所有物理参数常量与计算属性 | numpy |
| `signal_utils.py` | 信号处理工具 | LFM 波形、匹配滤波、窗函数、dB 转换 | numpy, scipy |
| `validation.py` | 验证工具 | PASS/FAIL 判定、理论值对比 | — |
| `target_model.py` | 目标运动与 RCS 模型 | CV/CA/CT 轨迹、Swerling 0-4 RCS、扩展目标 | numpy |
| `scene_manager.py` | 场景编排器 | 随机多目标场景、批量生成、YAML 导出 | target_model, radar_params |

**浏览建议：**
1. 从 `radar_params.py` 开始 —— 它是所有雷达参数的入口
2. `signal_utils.py` 是最常用的工具集（波形、FFT、dB）
3. `target_model.py` 和 `scene_manager.py` 是新增的仿真核心

---

### 2.2 simulator/ — 仿真引擎

| 文件 | 核心能力 |
|------|---------|
| `__init__.py` | 包初始化 |
| `radar_simulator.py` | **端到端仿真器**：场景→波形→回波→MTD→CFAR→检测 |

**仿真流程：**
```
场景生成 (scene_manager)
    ↓
波形生成 (signal_utils.generate_lfm)
    ↓
回波叠加 (目标延迟 + 多普勒 + RCS + 路径损耗 + 噪声)
    ↓
脉冲压缩 (matched_filter)
    ↓
MTD / MTD-FFT → RDM (距离-多普勒矩阵)
    ↓
峰值检测 (CFAR-like)
    ↓
输出: IQ数据 + RDM + 检测结果 + 真值标签
```

---

### 2.3 visualization/ — 可视化模块

每个模块对应一类雷达概念，生成教学图片。

| 文件 | 覆盖范围 | 生成图片 |
|------|---------|---------|
| `antenna_viz.py` | 天线方向图、阵列干涉、栅瓣、波束扫描 | v01~v06 |
| `waveform_viz.py` | LFM 时域/频域/时频图、脉冲压缩前后 | v07~v11 |
| `workflow_viz.py` | 雷达工作流程框图、信号流转、RDM 形成 | v12~v14 |
| `concepts_viz.py` | SNR 分解、脉压增益、模糊效应、CFAR | v15~v19 |

---

### 2.4 tutorials/ — 教程脚本

按认知顺序排列，从简单到复杂。

| 文件 | 内容 | 前置知识 |
|------|------|---------|
| `run_all.py` | 一键运行全部 19 张图片 | — |
| `01_antenna_basics.py` | 天线与相控阵原理 | — |
| `02_waveform_pulse.py` | 波形与脉冲压缩 | 01 |
| `03_workflow.py` | 完整雷达工作流 | 01, 02 |
| `04_key_concepts.py` | SNR/模糊/CFAR 专题 | 01, 02, 03 |

**推荐顺序：** `python tutorials/run_all.py`（全部） 或逐个运行理解原理。

---

### 2.5 demo/ — 理论验证知识库

保留的历史模块，共 7 个阶段、19 个文件、81/81 验证项通过。这些是雷达理论知识的具体实现，适合作为学习参考。

| 阶段 | 目录 | 主题 | 模块数 |
|------|------|------|--------|
| 一 | `01_signal_chain/` | 基础信号链 | 5 |
| 二 | `02_distributed_coherent/` | 分布式相参 | 2 |
| 三 | `03_software_engineering/` | 软件工程 | 2 |
| 四 | `04_phased_array/` | 相控阵 | 3 |
| 五 | `05_clutter_stap/` | 杂波与 STAP | 2 |
| 六 | `06_mimo_waveform/` | MIMO 雷达 | 2 |
| 七 | `07_distributed_deep/` | 分布式深化 | 3 |

---

## 3. 命名规范

项目统一使用英文驼峰式命名（snake_case），确保语义清晰、可读性强。

| 类型 | 规范 | 示例 |
|------|------|------|
| 模块名 | `snake_case.py` | `target_model.py`, `scene_manager.py` |
| 类名 | `PascalCase` | `RadarSimulator`, `TargetState` |
| 函数/方法 | `snake_case()` | `generate_lfm()`, `matched_filter()` |
| 变量 | `snake_case` | `waveform`, `n_elements` |
| 常量 | `UPPER_CASE` | `SPEED_OF_LIGHT`, `BOLTZMANN` |
| 私有属性 | `_single_leading_underscore` | `_template`, `_rng` |
| 时间序列 | `*_axis_*` | `range_axis_m`, `velocity_axis_ms` |
| 可视化 | `*_viz.py` | `antenna_viz.py`, `workflow_viz.py` |
| 教程编号 | `NN_name.py` | `01_antenna_basics.py`, `04_key_concepts.py` |

**避免的命名模式：**
- ❌ 单字母/缩写无注释（如 `s01_xxx.py` → 改为 `radar_equation.py`）
- ❌ 中英混用文件名
- ❌ 冗长描述性文件名（不超过 40 字符）

---

## 4. 如何快速上手

### 新手入门路径（推荐）

```bash
# Step 1: 运行可视化教程，建立直观认知
python tutorials/run_all.py        # 生成 19 张教学图片
open output/tutorials/             # 查看图片

# Step 2: 逐个教程深入学习
python tutorials/01_antenna_basics.py   # 天线原理
python tutorials/02_waveform_pulse.py   # 波形与脉压
python tutorials/03_workflow.py         # 完整流程
python tutorials/04_key_concepts.py     # 关键概念

# Step 3: 阅读 lib/ 源码理解实现
cat lib/radar_params.py      # 从参数定义开始
cat lib/signal_utils.py      # 信号处理工具
cat lib/target_model.py      # 目标模型

# Step 4: 运行仿真引擎
python simulator/radar_simulator.py

# Step 5: 对照 demo/ 验证理论知识
cd demo && python 01_signal_chain/s05_single_pulse_chain.py
```

### 开发者路径

```bash
# 修改 lib/ 中的原子函数
# 修改 simulator/ 中的仿真参数
# 添加新的 visualization/ 模块
# 编写自己的场景配置
```

---

## 5. 验证体系

每个模块都有 `validate()` 函数，输出 PASS/FAIL 结果。

```bash
python lib/radar_params.py          # 自测（无需调用）
python lib/target_model.py           # ✅ 10/10 PASS
python lib/scene_manager.py          # ✅ 5/5 PASS
python simulator/radar_simulator.py  # ✅ 5/5 PASS
python demos/s05_single_pulse_chain.py # ✅ 4/4 PASS
```

**验证标准：**
- PASS = 仿真值与理论值的误差在容忍范围内
- FAIL = 需要检查理论假设和代码实现

---

## 6. 开发路线图

| 阶段 | 目标 | 预计耗时 |
|------|------|---------|
| ✅ 第一阶段 | 可视化教学层 + 目标模型 + 仿真引擎 | 已完成 |
| 🚧 第二阶段 | 信号处理算法重构 + 批量数据生成 | 规划中 |
| 🚧 第三阶段 | ML 训练框架（PyTorch CNN 检测器） | 规划中 |
| 🚧 第四阶段 | 杂波环境仿真 + STAP 处理 | 规划中 |
| 🚧 第五阶段 | 目标跟踪（KF/EKF）+ 端到端闭环 | 规划中 |
