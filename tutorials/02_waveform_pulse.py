"""教程 02：波形与脉冲压缩

本教程通过可视化帮助理解：
1. LFM 脉冲的 I/Q 波形
2. LFM 信号的频谱特性
3. 时频图（短时傅里叶变换）
4. 脉冲压缩前后对比
5. 时宽带宽积（TB）的物理含义

运行方式：
    python tutorials/02_waveform_pulse.py

输出：
    output/tutorials/v07~v11 波形相关可视化图片
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from visualization.waveform_viz import run_all_tutorials
from lib.paths import TUTORIALS_OUTPUT


def main():
    """运行波形与脉冲压缩教程。"""
    print("=" * 60)
    print("教程 02：波形与脉冲压缩")
    print("=" * 60)
    print()
    print("本教程将生成以下可视化图片：")
    print("  v07 - LFM 时域波形（I/Q 两路）")
    print("  v08 - LFM 频谱特性")
    print("  v09 - LFM 时频图（STFT）")
    print("  v10 - 脉冲压缩前后对比")
    print("  v11 - 不同 TB 增益对比")
    print()
    print("关键概念：")
    print("  • LFM：频率随时间线性变化的波形")
    print("  • I/Q 两路：复基带信号的实部和虚部")
    print("  • 频谱：LFM 信号占据带宽 B")
    print("  • 时频图：展示频率随时间的变化")
    print("  • 脉冲压缩：匹配滤波，主瓣宽度从 T 变为 1/B")
    print("  • TB 增益：SNR 提高 TB 倍（不是放大信号，是压缩噪声）")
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
