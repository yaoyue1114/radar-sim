"""关键概念专题可视化模块。

深入理解容易混淆的雷达概念：
- SNR 计算与雷达方程
- 脉冲压缩增益的物理含义
- 多普勒模糊与距离模糊
- CFAR 检测原理
- 栅瓣与旁瓣的区别
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import FancyBboxPatch

from lib.paths import TUTORIALS_OUTPUT, ensure_dir

# 中文字体设置
rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

# 物理常量
SPEED_OF_LIGHT = 3e8
BOLTZMANN = 1.38e-23
STANDARD_TEMP = 290


def plot_snr_breakdown(
    pt_w: float = 1e6,       # 峰值功率 1 MW
    gain_db: float = 30.0,   # 增益 30 dB
    freq_hz: float = 10e9,   # 10 GHz
    rcs_m2: float = 1.0,     # RCS 1 m²
    range_m: float = 50e3,   # 距离 50 km
    bandwidth_hz: float = 50e6,
    noise_figure_db: float = 3.0,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制 SNR 计算分解图。

    展示雷达方程中每个因子的贡献，帮助理解 SNR 不是简单的功率比。
    """
    ensure_dir(output_dir)

    wavelength_m = SPEED_OF_LIGHT / freq_hz
    gain_linear = 10**(gain_db/10)
    nf_linear = 10**(noise_figure_db/10)

    # 计算各因子（dB）
    pt_dbw = 10 * np.log10(pt_w)
    gain_tx_db = gain_db  # 发射增益
    gain_rx_db = gain_db  # 接收增益
    wavelength_sq_db = 10 * np.log10(wavelength_m**2)
    rcs_db = 10 * np.log10(rcs_m2)
    range_4_db = 10 * np.log10(range_m**4)
    constant_db = 10 * np.log10((4*np.pi)**3)
    noise_power_dbw = 10 * np.log10(BOLTZMANN * STANDARD_TEMP * nf_linear * bandwidth_hz)

    # SNR = (Pt * G² * λ² * σ) / ((4π)³ * R⁴ * k * T * B * F)
    snr_db = pt_dbw + gain_tx_db + gain_rx_db + wavelength_sq_db + rcs_db - constant_db - range_4_db - noise_power_dbw

    # 绘制分解图
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # 左图：各因子贡献
    ax1 = axes[0]
    factors = {
        "发射功率\nP_t": pt_dbw,
        "发射增益\nG_tx": gain_tx_db,
        "接收增益\nG_rx": gain_rx_db,
        "波长²\nλ²": wavelength_sq_db,
        "目标RCS\nσ": rcs_db,
        "路径损耗\n1/(4π)³R⁴": -(constant_db + range_4_db),
        "噪声功率\nkTBF": -noise_power_dbw,
    }

    names = list(factors.keys())
    values = list(factors.values())
    colors = ['green' if v > 0 else 'red' for v in values]

    bars = ax1.barh(names, values, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_xlabel("贡献 (dB)", fontsize=12)
    ax1.set_title("SNR 各因子贡献分解", fontsize=13, fontweight='bold')
    ax1.axvline(x=0, color='black', linewidth=1)
    ax1.grid(True, alpha=0.3, axis='x')

    # 标注数值
    for bar, value in zip(bars, values):
        ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{value:.1f} dB', va='center', fontsize=10)

    # 右图：SNR 计算公式
    ax2 = axes[1]
    ax2.axis('off')

    formula_lines = [
        ("雷达方程（SNR）:", 16, 'bold'),
        ("", 12, 'normal'),
        ("SNR = (P_t × G² × λ² × σ) / ((4π)³ × R⁴ × k × T₀ × B × F)", 14, 'normal'),
        ("", 12, 'normal'),
        ("各因子含义:", 14, 'bold'),
        (f"• P_t = {pt_w/1e6:.0f} MW = {pt_dbw:.1f} dBW  （发射功率）", 11, 'normal'),
        (f"• G = {gain_db:.0f} dB = {gain_linear:.0f}  （天线增益，收发共用）", 11, 'normal'),
        (f"• λ = {wavelength_m*100:.1f} cm  （波长）", 11, 'normal'),
        (f"• σ = {rcs_m2:.1f} m² = {rcs_db:.1f} dBsm  （目标 RCS）", 11, 'normal'),
        (f"• R = {range_m/1e3:.0f} km  （目标距离）", 11, 'normal'),
        (f"• kT₀ = {BOLTZMANN*STANDARD_TEMP:.2e} W/Hz  （热噪声功率谱密度）", 11, 'normal'),
        (f"• B = {bandwidth_hz/1e6:.0f} MHz  （接收机带宽）", 11, 'normal'),
        (f"• F = {noise_figure_db:.0f} dB = {nf_linear:.1f}  （噪声系数）", 11, 'normal'),
        ("", 12, 'normal'),
        (f"计算结果: SNR = {snr_db:.1f} dB", 14, 'bold'),
        ("", 12, 'normal'),
        ("关键理解:", 14, 'bold'),
        ("• SNR 与 R⁴ 成反比（距离加倍，SNR 下降 12 dB）", 11, 'normal'),
        ("• 收发增益 G 出现两次（G²），因为发射和接收都用同一天线", 11, 'normal'),
        ("• 路径损耗是主要的 SNR 损耗来源", 11, 'normal'),
    ]

    y_pos = 0.95
    for text, fontsize, fontweight in formula_lines:
        ax2.text(0.05, y_pos, text, transform=ax2.transAxes,
                fontsize=fontsize, fontweight=fontweight, verticalalignment='top')
        y_pos -= 0.055

    ax2.set_title("SNR 计算详解", fontsize=13, fontweight='bold')

    fig.suptitle(
        "SNR 计算与雷达方程\n"
        "（SNR 不是简单的功率比，而是多个因子的综合结果）",
        fontsize=14, fontweight='bold', y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v15_snr_breakdown.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v15_snr_breakdown.png'}")
    plt.close(fig)


def plot_pulse_compression_gain(
    bandwidth_hz: float = 50e6,
    pulse_width_s: float = 10e-6,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制脉冲压缩增益的物理含义。

    展示 TB 增益不是"放大"信号，而是"压缩"噪声。
    """
    ensure_dir(output_dir)

    tb_product = bandwidth_hz * pulse_width_s
    tb_product_db = 10 * np.log10(tb_product)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # 左图：压缩前后的信号对比
    ax1 = axes[0]

    # 模拟压缩前：宽脉冲，低幅度
    t_before = np.linspace(0, pulse_width_s * 1e6, 1000)
    signal_before = np.ones_like(t_before)
    noise_before = np.random.randn(1000) * 0.5

    # 模拟压缩后：窄脉冲，高幅度
    t_after = np.linspace(0, pulse_width_s * 1e6, 1000)
    # 压缩后的脉冲宽度 ≈ 1/B
    compressed_width_us = 1 / bandwidth_hz * 1e6
    signal_after = np.exp(-((t_after - pulse_width_s * 1e6 / 2) / (compressed_width_us / 4))**2)
    noise_after = np.random.randn(1000) * 0.5

    ax1.plot(t_before, signal_before + noise_before, 'b-', linewidth=1, alpha=0.7, label='压缩前')
    ax1.plot(t_after, signal_after * np.sqrt(tb_product) + noise_after, 'r-', linewidth=1, alpha=0.7, label='压缩后')
    ax1.set_xlabel("时间 (μs)", fontsize=12)
    ax1.set_ylabel("幅度", fontsize=12)
    ax1.set_title("脉冲压缩前后对比", fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # 标注
    ax1.annotate(f"脉宽 T = {pulse_width_s*1e6:.0f} μs",
                xy=(pulse_width_s*1e6/2, 1.8), fontsize=10, ha='center')
    ax1.annotate(f"脉宽 ≈ 1/B = {compressed_width_us:.3f} μs",
                xy=(pulse_width_s*1e6/2, 3.5), fontsize=10, ha='center', color='red')

    # 右图：SNR 增益解释
    ax2 = axes[1]
    ax2.axis('off')

    explanation = [
        ("脉冲压缩增益的物理含义", 16, 'bold'),
        ("", 12, 'normal'),
        ("常见误解:", 14, 'bold'),
        ("❌ 脉压增益是'放大'信号", 12, 'normal'),
        ("", 12, 'normal'),
        ("正确理解:", 14, 'bold'),
        ("✅ 脉压增益是'压缩'噪声", 12, 'normal'),
        ("", 12, 'normal'),
        ("物理过程:", 14, 'bold'),
        ("1. 压缩前：信号能量分布在 T 时间内", 11, 'normal'),
        ("   - 信号幅度 = A", 11, 'normal'),
        ("   - 噪声幅度 = N", 11, 'normal'),
        ("   - SNR_before = A/N", 11, 'normal'),
        ("", 11, 'normal'),
        ("2. 压缩后：信号能量集中在 1/B 时间内", 11, 'normal'),
        ("   - 信号幅度 = A × √(TB)  （能量守恒）", 11, 'normal'),
        ("   - 噪声幅度 = N  （噪声不相关，不积累）", 11, 'normal'),
        ("   - SNR_after = A×√(TB)/N", 11, 'normal'),
        ("", 11, 'normal'),
        ("3. SNR 增益:", 14, 'bold'),
        (f"   SNR_after / SNR_before = √(TB) = √{tb_product:.0f}", 12, 'normal'),
        (f"   = {tb_product_db/2:.1f} dB（幅度增益）", 12, 'normal'),
        (f"   = {tb_product_db:.1f} dB（功率增益）", 12, 'bold'),
        ("", 12, 'normal'),
        ("关键点:", 14, 'bold'),
        ("• 信号幅度增加 √(TB) 倍", 11, 'normal'),
        ("• 噪声幅度不变（不相关）", 11, 'normal'),
        ("• 所以 SNR 提高了 √(TB) 倍", 11, 'normal'),
        ("• 这是匹配滤波的最优性", 11, 'normal'),
    ]

    y_pos = 0.98
    for text, fontsize, fontweight in explanation:
        ax2.text(0.05, y_pos, text, transform=ax2.transAxes,
                fontsize=fontsize, fontweight=fontweight, verticalalignment='top')
        y_pos -= 0.035

    fig.suptitle(
        f"脉冲压缩增益 = TB = {tb_product:.0f} = {tb_product_db:.1f} dB\n"
        "（不是放大信号，而是压缩噪声）",
        fontsize=14, fontweight='bold', y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v16_pulse_compression_gain.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v16_pulse_compression_gain.png'}")
    plt.close(fig)


def plot_doppler_ambiguity(
    freq_hz: float = 10e9,
    prf_hz: float = 1000.0,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制多普勒模糊示意图。

    展示 PRF 限制了最大可测速度，超过此速度会产生模糊。
    """
    import os
    ensure_dir(output_dir)

    wavelength_m = SPEED_OF_LIGHT / freq_hz

    # 最大不模糊速度
    v_max = wavelength_m * prf_hz / 4  # v_unamb = λ * PRF / 4

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # 左图：速度与多普勒频率的关系
    ax1 = axes[0]

    # 真实速度范围
    v_true = np.linspace(-3*v_max, 3*v_max, 1000)
    # 多普勒频率
    fd_true = 2 * v_true / wavelength_m
    # 测量的多普勒频率（模糊到 [-PRF/2, PRF/2]）
    fd_measured = np.mod(fd_true + prf_hz/2, prf_hz) - prf_hz/2
    # 测量的速度
    v_measured = fd_measured * wavelength_m / 2

    ax1.plot(v_true, v_measured, 'b-', linewidth=2)
    ax1.plot(v_true, v_true, 'r--', linewidth=1, alpha=0.5, label='无模糊')
    ax1.set_xlabel("真实速度 (m/s)", fontsize=12)
    ax1.set_ylabel("测量速度 (m/s)", fontsize=12)
    ax1.set_title("速度模糊示意图", fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # 标注不模糊范围
    ax1.axvspan(-v_max, v_max, alpha=0.2, color='green', label='不模糊范围')
    ax1.axhline(y=v_max, color='r', linestyle=':', alpha=0.5)
    ax1.axhline(y=-v_max, color='r', linestyle=':', alpha=0.5)
    ax1.text(0, v_max*1.1, f'v_max = ±{v_max:.1f} m/s',
            ha='center', fontsize=11, color='red')

    # 右图：多普勒频率与 PRF 的关系
    ax2 = axes[1]

    # 多普勒频率范围
    fd_range = np.linspace(-2*prf_hz, 2*prf_hz, 1000)
    # 测量的多普勒频率
    fd_measured_2 = np.mod(fd_range + prf_hz/2, prf_hz) - prf_hz/2

    ax2.plot(fd_range/1e3, fd_measured_2/1e3, 'b-', linewidth=2)
    ax2.plot(fd_range/1e3, fd_range/1e3, 'r--', linewidth=1, alpha=0.5, label='无模糊')
    ax2.set_xlabel("真实多普勒频率 (kHz)", fontsize=12)
    ax2.set_ylabel("测量多普勒频率 (kHz)", fontsize=12)
    ax2.set_title("多普勒频率模糊示意图", fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    # 标注 PRF
    ax2.axvspan(-prf_hz/2/1e3, prf_hz/2/1e3, alpha=0.2, color='green')
    ax2.axhline(y=prf_hz/2/1e3, color='r', linestyle=':', alpha=0.5)
    ax2.axhline(y=-prf_hz/2/1e3, color='r', linestyle=':', alpha=0.5)
    ax2.text(0, prf_hz/2/1e3*1.1, f'PRF/2 = ±{prf_hz/2/1e3:.1f} kHz',
            ha='center', fontsize=11, color='red')

    # 添加公式说明
    formula_text = (
        "多普勒模糊条件:\n"
        f"• PRF = {prf_hz:.0f} Hz\n"
        f"• λ = {wavelength_m*100:.1f} cm\n"
        f"• v_unamb = λ×PRF/4 = {v_max:.1f} m/s\n\n"
        "当 |v| > v_unamb 时:\n"
        "测量速度 = 真实速度 mod v_unamb\n"
        "（速度折叠）"
    )
    ax2.text(0.02, 0.98, formula_text, transform=ax2.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    fig.suptitle(
        "多普勒模糊\n"
        "（PRF 限制了最大可测速度，超过会产生模糊）",
        fontsize=14, fontweight='bold', y=1.02
    )
    fig.tight_layout()
    fig.savefig(f"{output_dir}/v17_doppler_ambiguity.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir}/v17_doppler_ambiguity.png")
    plt.close(fig)


def plot_range_ambiguity(
    prf_hz: float = 1000.0,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制距离模糊示意图。

    展示 PRF 限制了最大不模糊距离，超过此距离会产生模糊。
    """
    import os
    ensure_dir(output_dir)

    # 最大不模糊距离
    r_max = SPEED_OF_LIGHT / (2 * prf_hz)  # R_unamb = c / (2 * PRF)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # 左图：距离与延迟的关系
    ax1 = axes[0]

    # 真实距离范围
    r_true = np.linspace(0, 3*r_max/1e3, 1000)
    # 往返延迟
    delay_true = 2 * r_true * 1e3 / SPEED_OF_LIGHT * 1e6  # μs
    # 测量的延迟（模糊到 [0, T_PRI]）
    t_pri_us = 1 / prf_hz * 1e6
    delay_measured = np.mod(delay_true, t_pri_us)
    # 测量的距离
    r_measured = delay_measured * 1e-6 * SPEED_OF_LIGHT / 2 / 1e3

    ax1.plot(r_true, r_measured, 'b-', linewidth=2)
    ax1.plot(r_true, r_true, 'r--', linewidth=1, alpha=0.5, label='无模糊')
    ax1.set_xlabel("真实距离 (km)", fontsize=12)
    ax1.set_ylabel("测量距离 (km)", fontsize=12)
    ax1.set_title("距离模糊示意图", fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # 标注不模糊范围
    ax1.axvspan(0, r_max/1e3, alpha=0.2, color='green')
    ax1.axhline(y=r_max/1e3, color='r', linestyle=':', alpha=0.5)
    ax1.text(r_max/1e3/2, r_max/1e3*1.1, f'R_max = {r_max/1e3:.0f} km',
            ha='center', fontsize=11, color='red')

    # 右图：时间-距离关系
    ax2 = axes[1]

    # 时间范围
    t_range = np.linspace(0, 3*t_pri_us, 1000)
    # 测量的时间
    t_measured = np.mod(t_range, t_pri_us)
    # 对应的距离
    r_from_t = t_measured * 1e-6 * SPEED_OF_LIGHT / 2 / 1e3

    ax2.plot(t_range, r_from_t, 'b-', linewidth=2)
    ax2.plot(t_range, t_range * 1e-6 * SPEED_OF_LIGHT / 2 / 1e3, 'r--', linewidth=1, alpha=0.5, label='无模糊')
    ax2.set_xlabel("延迟时间 (μs)", fontsize=12)
    ax2.set_ylabel("测量距离 (km)", fontsize=12)
    ax2.set_title("时间-距离关系", fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    # 标注 T_PRI
    ax2.axvspan(0, t_pri_us, alpha=0.2, color='green')
    ax2.axhline(y=r_max/1e3, color='r', linestyle=':', alpha=0.5)
    ax2.text(t_pri_us/2, r_max/1e3*1.1, f'T_PRI = {t_pri_us:.0f} μs',
            ha='center', fontsize=11, color='red')

    # 添加公式说明
    formula_text = (
        "距离模糊条件:\n"
        f"• PRF = {prf_hz:.0f} Hz\n"
        f"• T_PRI = 1/PRF = {t_pri_us:.0f} μs\n"
        f"• R_unamb = c/(2×PRF) = {r_max/1e3:.0f} km\n\n"
        "当 R > R_unamb 时:\n"
        "测量距离 = 真实距离 mod R_unamb\n"
        "（距离折叠）"
    )
    ax2.text(0.02, 0.98, formula_text, transform=ax2.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    fig.suptitle(
        "距离模糊\n"
        "（PRF 限制了最大不模糊距离，超过会产生模糊）",
        fontsize=14, fontweight='bold', y=1.02
    )
    fig.tight_layout()
    fig.savefig(f"{output_dir}/v18_range_ambiguity.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir}/v18_range_ambiguity.png")
    plt.close(fig)


def plot_cfar_principle(
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制 CFAR 检测原理示意图。

    展示为什么需要自适应门限，以及 CFAR 如何工作。
    """
    import os
    ensure_dir(output_dir)

    # 生成模拟的距离剖面
    n_cells = 200
    rng = np.random.default_rng(42)

    # 噪声背景
    noise = rng.exponential(1.0, n_cells)

    # 添加目标
    target_positions = [50, 120, 170]
    target_snr = [15, 10, 8]  # dB
    for pos, snr in zip(target_positions, target_snr):
        noise[pos] += 10**(snr/10)

    signal = noise

    # CA-CFAR 参数
    guard_cells = 5
    training_cells = 20
    pfa = 1e-4

    # 计算 CFAR 门限
    n_total = 2 * (guard_cells + training_cells) + 1
    alpha = n_total * (pfa**(-1/n_total) - 1)

    # 滑动窗口计算
    threshold = np.zeros(n_cells)
    for i in range(training_cells + guard_cells, n_cells - training_cells - guard_cells):
        # 训练单元
        left_start = max(0, i - guard_cells - training_cells)
        left_end = max(0, i - guard_cells)
        right_start = min(n_cells, i + guard_cells + 1)
        right_end = min(n_cells, i + guard_cells + training_cells + 1)

        training_samples = np.concatenate([
            signal[left_start:left_end],
            signal[right_start:right_end]
        ])

        # 噪声估计
        noise_estimate = np.mean(training_samples)
        threshold[i] = alpha * noise_estimate

    # 检测结果
    detections = signal > threshold

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # 上图：信号与门限
    ax1 = axes[0]
    cell_indices = np.arange(n_cells)

    ax1.plot(cell_indices, 10*np.log10(np.maximum(signal, 1e-10)), 'b-', linewidth=1, label='接收信号')
    ax1.plot(cell_indices, 10*np.log10(np.maximum(threshold, 1e-10)), 'r-', linewidth=2, label='CFAR 门限')
    ax1.set_xlabel("距离单元", fontsize=12)
    ax1.set_ylabel("功率 (dB)", fontsize=12)
    ax1.set_title("CA-CFAR 检测原理", fontsize=13, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # 标注目标
    for pos, snr in zip(target_positions, target_snr):
        ax1.axvline(x=pos, color='g', linestyle='--', alpha=0.5)
        ax1.text(pos, 10*np.log10(signal[pos])+2, f'SNR={snr}dB',
                ha='center', fontsize=9, color='green')

    # 标注检测结果
    det_positions = np.where(detections)[0]
    ax1.scatter(det_positions, 10*np.log10(np.maximum(signal[det_positions], 1e-10)),
               color='red', s=50, marker='x', linewidth=2, label='检测', zorder=5)

    # 下图：CFAR 窗口示意
    ax2 = axes[1]
    ax2.axis('off')

    # 绘制 CFAR 窗口
    window_center = 100
    window_width = 2 * (guard_cells + training_cells) + 1

    # 信号
    ax2.plot(cell_indices, signal, 'b-', linewidth=0.8, alpha=0.5)

    # 标注窗口区域
    # 保护单元
    for i in range(window_center - guard_cells, window_center + guard_cells + 1):
        ax2.axvspan(i-0.5, i+0.5, alpha=0.3, color='yellow')
    # 训练单元
    for i in range(window_center - guard_cells - training_cells, window_center - guard_cells):
        ax2.axvspan(i-0.5, i+0.5, alpha=0.3, color='green')
    for i in range(window_center + guard_cells + 1, window_center + guard_cells + training_cells + 1):
        ax2.axvspan(i-0.5, i+0.5, alpha=0.3, color='green')
    # CUT（被检测单元）
    ax2.axvspan(window_center-0.5, window_center+0.5, alpha=0.5, color='red')

    ax2.set_xlabel("距离单元", fontsize=12)
    ax2.set_ylabel("功率", fontsize=12)
    ax2.set_title("CFAR 窗口结构", fontsize=13, fontweight='bold')

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', alpha=0.5, label='CUT（被检测单元）'),
        Patch(facecolor='yellow', alpha=0.3, label='保护单元'),
        Patch(facecolor='green', alpha=0.3, label='训练单元'),
    ]
    ax2.legend(handles=legend_elements, fontsize=10, loc='upper right')

    # 添加说明文字
    explanation = (
        "CFAR 检测原理:\n"
        "1. 对每个距离单元，取其周围的训练单元\n"
        "2. 计算训练单元的平均功率作为噪声估计\n"
        "3. 门限 = α × 噪声估计\n"
        "4. 如果信号 > 门限，则判定为目标\n\n"
        f"参数:\n"
        f"• 保护单元: ±{guard_cells}\n"
        f"• 训练单元: ±{training_cells}\n"
        f"• 虚警概率 Pfa = {pfa:.0e}\n"
        f"• 门限因子 α = {alpha:.1f}"
    )
    ax2.text(0.02, 0.98, explanation, transform=ax2.transAxes,
            fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    fig.suptitle(
        "CFAR（恒虚警率）检测原理\n"
        "（自适应门限，保持恒定的虚警率）",
        fontsize=14, fontweight='bold', y=1.02
    )
    fig.tight_layout()
    fig.savefig(f"{output_dir}/v19_cfar_principle.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir}/v19_cfar_principle.png")
    plt.close(fig)


def run_all_tutorials(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """运行所有关键概念可视化教程。

    Args:
        output_dir: 输出目录
    """
    print("=" * 60)
    print("关键概念专题可视化教程")
    print("=" * 60)

    print("\n1. 绘制 SNR 分解图...")
    plot_snr_breakdown(output_dir=output_dir)

    print("\n2. 绘制脉冲压缩增益解释...")
    plot_pulse_compression_gain(output_dir=output_dir)

    print("\n3. 绘制多普勒模糊示意图...")
    plot_doppler_ambiguity(output_dir=output_dir)

    print("\n4. 绘制距离模糊示意图...")
    plot_range_ambiguity(output_dir=output_dir)

    print("\n5. 绘制 CFAR 检测原理...")
    plot_cfar_principle(output_dir=output_dir)

    print("\n" + "=" * 60)
    print("所有关键概念可视化教程完成！")
    print(f"输出目录: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tutorials()
