"""教程 03：雷达完整工作流程

本教程通过可视化帮助理解：
1. 雷达工作流程框图
2. 信号流转详细过程
3. 距离-多普勒图的形成

运行方式：
    python tutorials/03_workflow.py

输出：
    output/tutorials/v12~v14 工作流程相关可视化图片
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from visualization.workflow_viz import run_all_tutorials
from lib.paths import TUTORIALS_OUTPUT


def main():
    """运行雷达工作流程教程。"""
    print("=" * 60)
    print("教程 03：雷达完整工作流程")
    print("=" * 60)
    print()
    print("本教程将生成以下可视化图片：")
    print("  v12 - 雷达工作流程框图")
    print("  v13 - 详细信号流转图（6 步处理）")
    print("  v14 - 距离-多普勒图形成过程")
    print()
    print("关键概念：")
    print("  • 发射：波形生成 → 功率放大 → 天线辐射")
    print("  • 传播：球面波扩展，路径损耗 ∝ 1/R²")
    print("  • 散射：目标 RCS 决定回波强度")
    print("  • 接收：回波延迟 = 2R/c，多普勒频移 = 2v/λ")
    print("  • 处理：脉压 → MTD → CFAR → 检测")
    print("  • RDM：距离-多普勒图，检测的基础")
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
