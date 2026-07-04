"""教程 01：天线基础与相控阵原理

本教程通过可视化帮助理解：
1. 单天线的全向辐射特性
2. 二元阵的干涉效应
3. N 元线阵的方向性增强
4. 栅瓣的形成条件
5. 相控阵的波束扫描原理
6. 波束宽度与阵元数的关系

运行方式：
    python tutorials/01_antenna_basics.py

输出：
    output/tutorials/v01~v06 天线相关可视化图片
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from visualization.antenna_viz import run_all_tutorials
from lib.paths import TUTORIALS_OUTPUT


def main():
    """运行天线基础教程。"""
    print("=" * 60)
    print("教程 01：天线基础与相控阵原理")
    print("=" * 60)
    print()
    print("本教程将生成以下可视化图片：")
    print("  v01 - 单天线方向图（各向同性辐射器）")
    print("  v02 - 二元阵干涉效应（不同间距）")
    print("  v03 - 栅瓣演示（d=λ/2 vs d=λ）")
    print("  v04 - 阵列增益与阵元数关系")
    print("  v05 - 相控阵波束扫描")
    print("  v06 - 波束宽度与阵元数关系曲线")
    print()
    print("关键概念：")
    print("  • 单天线：全向辐射，无方向性")
    print("  • 二元阵：两波源干涉，形成方向性")
    print("  • N 元阵：N 越大，主瓣越窄，方向性越强")
    print("  • 栅瓣：d > λ/2 时出现，导致测角模糊")
    print("  • 相控阵：通过相位加权实现电子扫描")
    print("  • 波束宽度：Δθ ≈ 0.886 / (N × d/λ)")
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
