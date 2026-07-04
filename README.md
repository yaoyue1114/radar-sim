# Radar Sim — 雷达信号处理仿真平台

从零搭建的雷达信号处理仿真环境，包含：
- **可视化教学层**（19 张原理图解）
- **目标模型 + 场景编排器**（批量仿真数据生成）
- **端到端仿真引擎**（发射→回波→处理→检测→真值）
- **理论验证知识库**（19 个 demo 模块，81 项验证全通过）

最终目标：用仿真数据训练 ML 算法，优化雷达检测性能。

## 快速开始

### ① 可视化教程（建立直观认知）

```bash
pip install -r requirements.txt pyyaml
python tutorials/run_all.py                # 一键生成 19 张教学图片
python tutorials/01_antenna_basics.py      # 天线方向图、栅瓣、波束扫描
python tutorials/02_waveform_pulse.py      # LFM 波形时频域、脉冲压缩
python tutorials/03_workflow.py            # 完整雷达工作流程
python tutorials/04_key_concepts.py        # SNR/模糊/CFAR 概念专题
```

图片输出到 `output/tutorials/` 目录。

### ② 运行仿真引擎

```bash
python lib/target_model.py                 # 目标运动模型验证 (10/10 PASS)
python lib/scene_manager.py                # 场景编排器验证 (5/5 PASS)
python simulator/radar_simulator.py        # 端到端仿真器验证 (5/5 PASS)
```

### ③ 理论学习（对照 demo）

```bash
python demo/01_signal_chain/s05_single_pulse_chain.py   # 基础信号链
python demo/04_phased_array/s10_array_beamforming.py    # 阵列波束形成
python demo/05_clutter_stap/s14_stap_processing.py      # STAP 处理
python demo/06_mimo_waveform/s15_mimo_virtual_array.py  # MIMO 虚拟阵列
```

## 项目结构

```
radar-sim/
├── lib/                    # 核心工具库
│   ├── radar_params.py     # 雷达参数（物理常量、计算属性）
│   ├── signal_utils.py     # 信号工具（LFM波形、匹配滤波、窗函数）
│   ├── validation.py       # 验证框架（理论值 vs 仿真值）
│   ├── target_model.py     # 目标模型（CV/CA/CT运动、Swerling RCS）
│   └── scene_manager.py    # 场景编排器（随机多目标场景生成）
├── simulator/              # 仿真引擎
│   └── radar_simulator.py  # 端到端仿真器（场景→回波→处理→检测）
├── visualization/          # 可视化教学模块
│   ├── antenna_viz.py      # 天线方向图、阵列干涉、栅瓣、波束扫描 (v01~v06)
│   ├── waveform_viz.py     # LFM波形时频域、脉冲压缩对比 (v07~v11)
│   ├── workflow_viz.py     # 雷达工作流程、信号流转 (v12~v14)
│   └── concepts_viz.py     # SNR分解、脉压增益、模糊效应、CFAR (v15~v19)
├── tutorials/              # 交互式教程（按认知顺序排列）
│   ├── 01_antenna_basics.py
│   ├── 02_waveform_pulse.py
│   ├── 03_workflow.py
│   ├── 04_key_concepts.py
│   └── run_all.py
├── scenarios/              # 场景配置（YAML）
── demo/                   # 理论验证知识库（7阶段、19文件、81项PASS）
│   ├── 01_signal_chain/    # 基础信号链（雷达方程/脉压/多普勒/CFAR）
│   ├── 02_distributed_coherent/  # 分布式相参
│   ├── 03_software_engineering/  # 软件工程（流水线/中间件）
│   ├── 04_phased_array/    # 相控阵（波束形成/自适应/DOA）
│   ├── 05_clutter_stap/    # 杂波与STAP
│   ├── 06_mimo_waveform/   # MIMO雷达与波形分集
│   └── 07_distributed_deep/    # 分布式深化（准相参/多站融合/PTP）
├── processing/             # 信号处理算法（开发中）
├── ml/                     # ML训练框架（开发中）
└── output/                 # 输出图片/数据
    └── tutorials/          # 19张教学图片
```

## 命名规范

| 类型 | 规范 | 示例 |
|------|------|------|
| 模块 | `snake_case.py` | `scene_manager.py` |
| 类 | `PascalCase` | `RadarSimulator` |
| 函数 | `snake_case()` | `generate_lfm()` |
| 常量 | `UPPER_CASE` | `SPEED_OF_LIGHT` |
| 私有 | `_leading_underscore` | `_waveform` |
| 可视化 | `*_viz.py` | `antenna_viz.py` |
| 教程 | `NN_topic.py` | `01_antenna_basics.py` |

## 验证体系

每个模块都有 `validate()` 函数，输出 PASS/FAIL：

```
=== 雷达仿真器 验证 ===
[PASS] 单场景-输出结构完整: 理论 1.0000, 仿真 1.0000
[PASS] 单场景-IQ 数据维度: 理论 4266688.0000 元素, 仿真 4266688.0000 元素
[PASS] 单场景-检测到目标: 理论 1.0000, 仿真 1.0000
[PASS] 批量仿真-场景数量: 理论 3.0000 个, 仿真 3.0000 个
[PASS] 批量仿真-场景独立性: 理论 10.0000 m², 仿真 6.8594 m²
=== 全部通过 ===
```

## 详细文档

完整的项目架构说明、模块依赖关系、浏览指南见 [PROJECT_STRUCTURE.md](./PROJECT_STRUCTURE.md)。

## 开发路线

- [x] 第一阶段：可视化教学层 + 目标模型 + 仿真引擎
- [ ] 第二阶段：信号处理算法重构 + 批量数据生成
- [ ] 第三阶段：ML 训练框架（PyTorch CNN 检测器）
- [ ] 第四阶段：杂波环境仿真 + STAP
- [ ] 第五阶段：目标跟踪（KF/EKF）+ 端到端闭环
