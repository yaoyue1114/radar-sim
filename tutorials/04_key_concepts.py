"""教程 04：雷达关键概念专题

本教程通过可视化深入理解容易混淆的概念：
1. SNR 计算与雷达方程分解
2. 脉冲压缩增益的物理含义
3. 多普勒模糊与速度折叠
4. 距离模糊与 PRF 限制
5. CFAR 检测原理

运行方式：
    python tutorials/04_key_concepts.py

输出：
    output/tutorials/v15~v19 概念专题可视化图片
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from visualization.concepts_viz import run_all_tutorials
from lib.paths import TUTORIALS_OUTPUT


def main():
    """运行关键概念专题教程。"""
    print("=" * 60)
    print("教程 04：雷达关键概念专题")
    print("=" * 60)
    print()
    print("本教程将生成以下可视化图片：")
    print("  v15 - SNR 计算分解图")
    print("  v16 - 脉冲压缩增益物理含义")
    print("  v17 - 多普勒模糊示意图")
    print("  v18 - 距离模糊示意图")
    print("  v19 - CFAR 检测原理")
    print()
    print("常见误区澄清：")
    print("  ❌ SNR 是简单的功率比")
    print("  ✅ SNR 是多个因子的综合结果（雷达方程）")
    print()
    print("  ❌ 脉压增益是“放大”信号")
    print("  ✅ 脉压增益是“压缩”噪声（匹配滤波最优性）")
    print()
    print("  ❌ 速度可以无限大")
    print("  ✅ PRF 限制了最大可测速度（多普勒模糊）")
    print()
    print("  ❌ 距离可以无限远")
    print("  ✅ PRF 限制了最大不模糊距离（距离模糊）")
    print()
    print("  ❌ 固定门限就能检测目标")
    print("  ✅ 需要自适应门限（CFAR）应对杂波变化")
    print()

    output_dir = TUTORIALS_OUTPUT
    run_all_tutorials(output_dir)

    print()
    print("=" * 60)
    print("教程完成！")
    print(f"请查看 {output_dir} 目录中的图片")
    print("=" * 60)


if __name__ == "__main__":
    main()
