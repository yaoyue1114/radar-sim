"""运行所有可视化教程。

本脚本运行所有教程，生成完整的可视化教学材料。

运行方式：
    python tutorials/run_all.py

输出：
    output/tutorials/ 目录中的所有可视化图片（v01~v19）
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from visualization.antenna_viz import run_all_tutorials as run_antenna
from visualization.waveform_viz import run_all_tutorials as run_waveform
from visualization.workflow_viz import run_all_tutorials as run_workflow
from visualization.concepts_viz import run_all_tutorials as run_concepts
from lib.paths import TUTORIALS_OUTPUT


def main():
    """运行所有可视化教程。"""
    print("=" * 70)
    print("雷达仿真系统 - 可视化教学模块")
    print("=" * 70)
    print()
    print("本教程将生成 19 张可视化图片，帮助理解雷达原理：")
    print()
    print("模块 1：天线与相控阵（v01~v06）")
    print("  - 单天线方向图")
    print("  - 二元阵干涉效应")
    print("  - 栅瓣演示")
    print("  - 阵列增益与阵元数关系")
    print("  - 相控阵波束扫描")
    print("  - 波束宽度与阵元数关系曲线")
    print()
    print("模块 2：波形与脉冲压缩（v07~v11）")
    print("  - LFM 时域波形")
    print("  - LFM 频谱特性")
    print("  - LFM 时频图")
    print("  - 脉冲压缩前后对比")
    print("  - TB 增益对比")
    print()
    print("模块 3：雷达工作流程（v12~v14）")
    print("  - 雷达工作流程框图")
    print("  - 详细信号流转图")
    print("  - 距离-多普勒图形成过程")
    print()
    print("模块 4：关键概念专题（v15~v19）")
    print("  - SNR 计算分解图")
    print("  - 脉冲压缩增益物理含义")
    print("  - 多普勒模糊示意图")
    print("  - 距离模糊示意图")
    print("  - CFAR 检测原理")
    print()

    output_dir = TUTORIALS_OUTPUT

    print("=" * 70)
    print("模块 1：天线与相控阵")
    print("=" * 70)
    run_antenna(output_dir)

    print()
    print("=" * 70)
    print("模块 2：波形与脉冲压缩")
    print("=" * 70)
    run_waveform(output_dir)

    print()
    print("=" * 70)
    print("模块 3：雷达工作流程")
    print("=" * 70)
    run_workflow(output_dir)

    print()
    print("=" * 70)
    print("模块 4：关键概念专题")
    print("=" * 70)
    run_concepts(output_dir)

    print()
    print("=" * 70)
    print("所有教程完成！")
    print("=" * 70)
    print()
    print(f"输出目录: {output_dir}")
    print()
    print("生成的图片列表：")
    print("  v01 - 单天线方向图")
    print("  v02 - 二元阵干涉效应")
    print("  v03 - 栅瓣演示")
    print("  v04 - 阵列增益与阵元数关系")
    print("  v05 - 相控阵波束扫描")
    print("  v06 - 波束宽度与阵元数关系曲线")
    print("  v07 - LFM 时域波形")
    print("  v08 - LFM 频谱特性")
    print("  v09 - LFM 时频图")
    print("  v10 - 脉冲压缩前后对比")
    print("  v11 - TB 增益对比")
    print("  v12 - 雷达工作流程框图")
    print("  v13 - 详细信号流转图")
    print("  v14 - 距离-多普勒图形成过程")
    print("  v15 - SNR 计算分解图")
    print("  v16 - 脉冲压缩增益物理含义")
    print("  v17 - 多普勒模糊示意图")
    print("  v18 - 距离模糊示意图")
    print("  v19 - CFAR 检测原理")
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
