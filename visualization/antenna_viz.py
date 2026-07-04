"""天线与相控阵可视化模块。

展示从单天线到相控阵的演进过程，帮助理解：
- 单天线的全向辐射特性
- 二元阵的干涉效应
- N 元线阵的方向性增强
- 栅瓣的形成条件
- 相控阵的波束扫描原理

可视化输出：
- 2D 极坐标方向图
- 直角坐标方向图（dB 刻度）
- 波束宽度与阵元数的关系曲线
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from typing import Optional

from lib.paths import TUTORIALS_OUTPUT, ensure_dir

# 中文字体设置
rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


def single_antenna_pattern(theta_rad: np.ndarray) -> np.ndarray:
    """计算单天线方向图（各向同性辐射器）。

    各向同性辐射器在所有方向上均匀辐射，方向图为常数。
    这是最简单的天线模型，实际天线都有方向性。

    Args:
        theta_rad: 角度数组（弧度）

    Returns:
        归一化方向图（幅度），全为 1
    """
    return np.ones_like(theta_rad)


def two_element_array_pattern(
    theta_rad: np.ndarray,
    d_lambda: float,
    phase_diff_rad: float = 0.0,
) -> np.ndarray:
    """计算二元阵方向图。

    二元阵是理解阵列天线的基础。两个天线单元的信号在空间中干涉，
    形成方向性。通过改变单元间的相位差，可以控制波束指向。

    阵列因子：
      AF(θ) = 1 + exp(j * (2π * d/λ * sin(θ) + φ))
      |AF(θ)| = 2 * |cos(π * d/λ * sin(θ) + φ/2)|

    Args:
        theta_rad: 角度数组（弧度）
        d_lambda: 阵元间距与波长之比 d/λ
        phase_diff_rad: 两阵元间的相位差（弧度）

    Returns:
        归一化方向图（幅度），最大值为 1
    """
    # 相位差 = 空间相位差 + 馈电相位差
    total_phase = 2 * np.pi * d_lambda * np.sin(theta_rad) + phase_diff_rad
    # 二元阵因子：|1 + exp(jφ)| = 2|cos(φ/2)|
    pattern = np.abs(2 * np.cos(total_phase / 2))
    return pattern / np.max(pattern)


def ula_pattern(
    theta_rad: np.ndarray,
    n_elements: int,
    d_lambda: float,
    weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """计算均匀线阵（ULA）方向图。

    ULA 是最常用的阵列构型。N 个等间距排列的单元，通过加权求和
    形成方向性波束。N 越大，主瓣越窄，方向性越强。

    阵列因子：
      AF(θ) = Σ_{n=0}^{N-1} w_n * exp(j * 2π * n * d/λ * sin(θ))

    Args:
        theta_rad: 角度数组（弧度）
        n_elements: 阵元数 N
        d_lambda: 阵元间距与波长之比 d/λ
        weights: 复数权值数组 (N,)，None 表示均匀加权

    Returns:
        归一化方向图（幅度），最大值为 1
    """
    n = np.arange(n_elements)
    # 导向矢量矩阵：sv[θ, n] = exp(j * 2π * n * d/λ * sin(θ))
    sv = np.exp(1j * 2 * np.pi * d_lambda * np.outer(np.sin(theta_rad), n))

    if weights is None:
        weights = np.ones(n_elements, dtype=np.complex128) / n_elements

    # 阵列因子：AF = sv @ w
    af = sv @ weights
    pattern = np.abs(af)
    return pattern / np.max(pattern)


def steering_weights(
    n_elements: int,
    d_lambda: float,
    theta_steer_rad: float,
) -> np.ndarray:
    """计算相控阵指向权值。

    通过在各阵元施加相位延迟，将波束指向目标方向：
      w_n = (1/N) * exp(-j * 2π * n * d/λ * sin(θ_steer))

    Args:
        n_elements: 阵元数
        d_lambda: 阵元间距/波长
        theta_steer_rad: 指向角（弧度）

    Returns:
        复数权值数组 (N,)
    """
    n = np.arange(n_elements)
    phase = -2 * np.pi * d_lambda * n * np.sin(theta_steer_rad)
    return np.exp(1j * phase) / n_elements


def plot_single_antenna(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """绘制单天线方向图。

    展示各向同性辐射器的全向辐射特性。
    """
    ensure_dir(output_dir)

    theta = np.linspace(-np.pi, np.pi, 361)
    theta_deg = np.rad2deg(theta)
    pattern = single_antenna_pattern(theta)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 极坐标图
    ax1 = plt.subplot(121, projection='polar')
    ax1.plot(theta, pattern, 'b-', linewidth=2)
    ax1.set_title("单天线方向图（极坐标）", pad=20, fontsize=14)
    ax1.set_ylim(0, 1.2)

    # 直角坐标图
    ax2.plot(theta_deg, pattern, 'b-', linewidth=2)
    ax2.set_xlabel("角度 (°)", fontsize=12)
    ax2.set_ylabel("归一化幅度", fontsize=12)
    ax2.set_title("单天线方向图（直角坐标）", fontsize=14)
    ax2.set_xlim(-180, 180)
    ax2.set_ylim(0, 1.2)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        "各向同性辐射器：在所有方向均匀辐射\n"
        "（实际天线都有方向性，这是最简单的参考模型）",
        fontsize=12, y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v01_single_antenna.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v01_single_antenna.png'}")
    plt.close(fig)


def plot_two_element_interference(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """绘制二元阵干涉效应。

    展示两个天线单元的信号如何在空间中干涉形成方向性。
    """
    ensure_dir(output_dir)

    theta = np.linspace(-np.pi, np.pi, 361)
    theta_deg = np.rad2deg(theta)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # 不同间距的二元阵
    d_lambda_list = [0.25, 0.5, 0.75, 1.0]
    titles = ["d = λ/4", "d = λ/2", "d = 3λ/4", "d = λ"]

    for idx, (d_lambda, title) in enumerate(zip(d_lambda_list, titles)):
        ax = axes[idx // 2, idx % 2]
        pattern = two_element_array_pattern(theta, d_lambda)

        # 极坐标
        ax_polar = fig.add_subplot(2, 2, idx + 1, projection='polar')
        ax_polar.plot(theta, pattern, 'b-', linewidth=2)
        ax_polar.set_title(title, pad=20, fontsize=13)
        ax_polar.set_ylim(0, 1.2)

        # 关闭原 axes
        ax.set_visible(False)

    fig.suptitle(
        "二元阵干涉效应：不同间距下的方向图\n"
        "（d = λ/2 时无栅瓣，d = λ 时出现栅瓣）",
        fontsize=14, y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v02_two_element_interference.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v02_two_element_interference.png'}")
    plt.close(fig)


def plot_grating_lobe_demo(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """绘制栅瓣演示：d=λ/2 vs d=λ 对比。

    栅瓣是阵列天线的重要概念。当阵元间距 d > λ/2 时，
    除了主瓣外，还会出现与主瓣增益相同的栅瓣。

    栅瓣条件：sin(θ_g) = sin(θ_s) ± kλ/d, k = ±1, ±2, ...
    当 d = λ/2 时，|sin(θ_g)| > 1，无栅瓣
    当 d = λ 时，存在 sin(θ_g) = sin(θ_s) ± 1，可能出现栅瓣
    """
    ensure_dir(output_dir)

    theta = np.linspace(-np.pi/2, np.pi/2, 1001)
    theta_deg = np.rad2deg(theta)
    n_elements = 16

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # d = λ/2：无栅瓣
    d_lambda = 0.5
    pattern = ula_pattern(theta, n_elements, d_lambda)
    pattern_db = 20 * np.log10(np.maximum(pattern, 1e-40))

    ax1 = axes[0]
    ax1.plot(theta_deg, pattern_db, 'b-', linewidth=2)
    ax1.set_xlabel("角度 (°)", fontsize=12)
    ax1.set_ylabel("归一化增益 (dB)", fontsize=12)
    ax1.set_title(f"d = λ/2（无栅瓣）\nN = {n_elements}", fontsize=13)
    ax1.set_xlim(-90, 90)
    ax1.set_ylim(-50, 5)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=-13.2, color='r', linestyle='--', alpha=0.5, label='旁瓣电平 -13.2 dB')
    ax1.legend()

    # d = λ：有栅瓣
    d_lambda = 1.0
    pattern = ula_pattern(theta, n_elements, d_lambda)
    pattern_db = 20 * np.log10(np.maximum(pattern, 1e-40))

    ax2 = axes[1]
    ax2.plot(theta_deg, pattern_db, 'b-', linewidth=2)
    ax2.set_xlabel("角度 (°)", fontsize=12)
    ax2.set_ylabel("归一化增益 (dB)", fontsize=12)
    ax2.set_title(f"d = λ（有栅瓣）\nN = {n_elements}", fontsize=13)
    ax2.set_xlim(-90, 90)
    ax2.set_ylim(-50, 5)
    ax2.grid(True, alpha=0.3)

    # 标注栅瓣位置
    # 栅瓣在 sin(θ) = ±1 处，即 θ = ±90°
    ax2.annotate("栅瓣", xy=(90, 0), xytext=(70, -20),
                arrowprops=dict(arrowstyle="->", color='red'),
                fontsize=12, color='red')
    ax2.annotate("栅瓣", xy=(-90, 0), xytext=(-70, -20),
                arrowprops=dict(arrowstyle="->", color='red'),
                fontsize=12, color='red')

    fig.suptitle(
        "栅瓣演示：阵元间距对方向图的影响\n"
        "（d > λ/2 时出现栅瓣，会导致测角模糊）",
        fontsize=14, y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v03_grating_lobe_demo.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v03_grating_lobe_demo.png'}")
    plt.close(fig)


def plot_array_gain_vs_elements(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """绘制阵列增益与阵元数的关系。

    展示 N 增大时主瓣变窄、方向性增强的过程。
    """
    ensure_dir(output_dir)

    theta = np.linspace(-np.pi/2, np.pi/2, 1001)
    theta_deg = np.rad2deg(theta)
    d_lambda = 0.5

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    n_elements_list = [2, 4, 8, 16]

    for idx, n_elements in enumerate(n_elements_list):
        ax = axes[idx // 2, idx % 2]
        pattern = ula_pattern(theta, n_elements, d_lambda)
        pattern_db = 20 * np.log10(np.maximum(pattern, 1e-40))

        ax.plot(theta_deg, pattern_db, 'b-', linewidth=2)
        ax.set_xlabel("角度 (°)", fontsize=12)
        ax.set_ylabel("归一化增益 (dB)", fontsize=12)
        ax.set_title(f"N = {n_elements} 阵元", fontsize=13)
        ax.set_xlim(-90, 90)
        ax.set_ylim(-50, 5)
        ax.grid(True, alpha=0.3)

        # 计算理论波束宽度
        bw_rad = 0.886 / (n_elements * d_lambda)
        bw_deg = np.rad2deg(bw_rad)
        ax.axvline(x=bw_deg/2, color='r', linestyle='--', alpha=0.5)
        ax.axvline(x=-bw_deg/2, color='r', linestyle='--', alpha=0.5)
        ax.text(0.05, 0.95, f"3dB波束宽度 ≈ {bw_deg:.1f}°",
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig.suptitle(
        "阵列增益与阵元数的关系（d = λ/2）\n"
        "（N 越大，主瓣越窄，方向性越强）",
        fontsize=14, y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v04_array_gain_vs_elements.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v04_array_gain_vs_elements.png'}")
    plt.close(fig)


def plot_phased_array_scanning(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """绘制相控阵波束扫描。

    展示通过相位加权实现波束扫描的原理。
    """
    ensure_dir(output_dir)

    theta = np.linspace(-np.pi/2, np.pi/2, 1001)
    theta_deg = np.rad2deg(theta)
    n_elements = 16
    d_lambda = 0.5

    fig, ax = plt.subplots(figsize=(12, 6))

    # 不同指向角
    steer_angles_deg = [0, 15, 30, 45]
    colors = ['b', 'r', 'g', 'm']

    for steer_deg, color in zip(steer_angles_deg, colors):
        steer_rad = np.deg2rad(steer_deg)
        weights = steering_weights(n_elements, d_lambda, steer_rad)
        pattern = ula_pattern(theta, n_elements, d_lambda, weights)
        pattern_db = 20 * np.log10(np.maximum(pattern, 1e-40))

        ax.plot(theta_deg, pattern_db, color=color, linewidth=2,
                label=f"指向 {steer_deg}°")

    ax.set_xlabel("角度 (°)", fontsize=12)
    ax.set_ylabel("归一化增益 (dB)", fontsize=12)
    ax.set_title(
        f"相控阵波束扫描（N = {n_elements}, d = λ/2）\n"
        "通过相位加权实现电子扫描",
        fontsize=14
    )
    ax.set_xlim(-90, 90)
    ax.set_ylim(-50, 5)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_dir / "v05_phased_array_scanning.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v05_phased_array_scanning.png'}")
    plt.close(fig)


def plot_beamwidth_vs_elements(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """绘制波束宽度与阵元数的关系曲线。

    理论公式：Δθ ≈ 0.886 / (N * d/λ)
    """
    ensure_dir(output_dir)

    n_elements = np.arange(2, 129)
    d_lambda = 0.5

    # 理论波束宽度
    bw_rad = 0.886 / (n_elements * d_lambda)
    bw_deg = np.rad2deg(bw_rad)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(n_elements, bw_deg, 'b-', linewidth=2)
    ax.set_xlabel("阵元数 N", fontsize=12)
    ax.set_ylabel("3dB 波束宽度 (°)", fontsize=12)
    ax.set_title(
        "波束宽度与阵元数的关系（d = λ/2）\n"
        "Δθ ≈ 0.886 / (N × d/λ)",
        fontsize=14
    )
    ax.set_xlim(2, 128)
    ax.set_ylim(0, 50)
    ax.grid(True, alpha=0.3)

    # 标注关键点
    for n in [8, 16, 32, 64, 128]:
        bw = 0.886 / (n * d_lambda)
        bw_d = np.rad2deg(bw)
        ax.plot(n, bw_d, 'ro', markersize=8)
        ax.annotate(f"N={n}\n{bw_d:.1f}°",
                   xy=(n, bw_d), xytext=(n+5, bw_d+2),
                   fontsize=9, color='red')

    fig.tight_layout()
    fig.savefig(output_dir / "v06_beamwidth_vs_elements.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v06_beamwidth_vs_elements.png'}")
    plt.close(fig)


def run_all_tutorials(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """运行所有天线可视化教程。

    Args:
        output_dir: 输出目录
    """
    print("=" * 60)
    print("天线与相控阵可视化教程")
    print("=" * 60)

    print("\n1. 绘制单天线方向图...")
    plot_single_antenna(output_dir)

    print("\n2. 绘制二元阵干涉效应...")
    plot_two_element_interference(output_dir)

    print("\n3. 绘制栅瓣演示...")
    plot_grating_lobe_demo(output_dir)

    print("\n4. 绘制阵列增益与阵元数关系...")
    plot_array_gain_vs_elements(output_dir)

    print("\n5. 绘制相控阵波束扫描...")
    plot_phased_array_scanning(output_dir)

    print("\n6. 绘制波束宽度与阵元数关系...")
    plot_beamwidth_vs_elements(output_dir)

    print("\n" + "=" * 60)
    print("所有天线可视化教程完成！")
    print(f"输出目录: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tutorials()
