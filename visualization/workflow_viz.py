"""完整雷达工作流程可视化模块。

展示雷达从发射到检测的完整流程，帮助理解：
- 发射信号的生成
- 信号在空间中的传播
- 目标回波的形成
- 接收信号的处理
- 目标检测的实现

可视化输出：
- 信号流转图解
- 每步处理的输入输出对比
- 距离-多普勒图的形成过程
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from lib.paths import TUTORIALS_OUTPUT, ensure_dir
from matplotlib.patches import FancyArrowPatch
import matplotlib.patches as mpatches

from lib.paths import TUTORIALS_OUTPUT, ensure_dir

# 中文字体设置
rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

# 物理常量
SPEED_OF_LIGHT = 3e8  # 光速 m/s


def generate_lfm(bandwidth_hz, pulse_width_s, sample_rate_hz, up_chirp=True):
    """生成 LFM 信号。"""
    num_samples = int(round(pulse_width_s * sample_rate_hz))
    t = np.arange(num_samples) / sample_rate_hz
    sign = 1.0 if up_chirp else -1.0
    chirp_rate = sign * bandwidth_hz / pulse_width_s
    phase = np.pi * chirp_rate * t**2
    return np.exp(1j * phase)


def matched_filter(signal, template):
    """频域匹配滤波。"""
    n_fft = len(signal) + len(template) - 1
    n_fft = int(2 ** np.ceil(np.log2(n_fft)))
    S = np.fft.fft(signal, n_fft)
    H = np.fft.fft(template, n_fft)
    result = np.fft.ifft(S * H)
    return result[:len(signal) + len(template) - 1]


def plot_radar_workflow_diagram(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """绘制雷达工作流程框图。

    用流程图的形式展示雷达的完整工作流程。
    """
    ensure_dir(output_dir)

    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')

    # 定义流程步骤
    steps = [
        {"pos": (1, 6), "text": "波形生成\n(LFM)", "color": "lightblue"},
        {"pos": (3, 6), "text": "功率放大\n(P_t)", "color": "lightblue"},
        {"pos": (5, 6), "text": "天线辐射\n(Gain)", "color": "lightblue"},
        {"pos": (7, 6), "text": "空间传播\n(1/R²)", "color": "lightyellow"},
        {"pos": (9, 6), "text": "目标散射\n(RCS)", "color": "lightyellow"},
        {"pos": (9, 4), "text": "回波传播\n(1/R²)", "color": "lightyellow"},
        {"pos": (7, 4), "text": "天线接收\n(Gain)", "color": "lightgreen"},
        {"pos": (5, 4), "text": "接收机\n(噪声)", "color": "lightgreen"},
        {"pos": (3, 4), "text": "脉冲压缩\n(匹配滤波)", "color": "lightgreen"},
        {"pos": (1, 4), "text": "MTD\n(多普勒FFT)", "color": "lightgreen"},
        {"pos": (1, 2), "text": "CFAR\n(自适应门限)", "color": "lightcoral"},
        {"pos": (3, 2), "text": "检测输出\n(距离/速度)", "color": "lightcoral"},
    ]

    # 绘制步骤框
    for step in steps:
        x, y = step["pos"]
        rect = mpatches.FancyBboxPatch(
            (x-0.4, y-0.3), 0.8, 0.6,
            boxstyle="round,pad=0.1",
            facecolor=step["color"],
            edgecolor="black",
            linewidth=2
        )
        ax.add_patch(rect)
        ax.text(x, y, step["text"], ha='center', va='center', fontsize=10, fontweight='bold')

    # 绘制箭头连接
    arrow_style = "->,head_width=0.1,head_length=0.1"
    connections = [
        ((1.4, 6), (2.6, 6)),  # 波形→功率
        ((3.4, 6), (4.6, 6)),  # 功率→天线
        ((5.4, 6), (6.6, 6)),  # 天线→传播
        ((7.4, 6), (8.6, 6)),  # 传播→目标
        ((9, 5.7), (9, 4.3)),  # 目标→回波
        ((8.6, 4), (7.4, 4)),  # 回波→接收
        ((6.6, 4), (5.4, 4)),  # 接收→接收机
        ((4.6, 4), (3.4, 4)),  # 接收机→脉压
        ((2.6, 4), (1.4, 4)),  # 脉压→MTD
        ((1, 3.7), (1, 2.3)),  # MTD→CFAR
        ((1.4, 2), (2.6, 2)),  # CFAR→检测
    ]

    for start, end in connections:
        ax.annotate("", xy=end, xytext=start,
                   arrowprops=dict(arrowstyle="->", color="black", lw=2))

    # 添加注释
    ax.text(5, 7.5, "发射链路", ha='center', fontsize=14, fontweight='bold', color='blue')
    ax.text(5, 5, "接收链路", ha='center', fontsize=14, fontweight='bold', color='green')
    ax.text(2, 1, "信号处理", ha='center', fontsize=14, fontweight='bold', color='red')

    # 添加公式
    formula_text = (
        "雷达方程：\n"
        "S/N = (P_t × G² × λ² × σ) / ((4π)³ × R⁴ × k × T × B × F)\n\n"
        "关键参数：\n"
        "• P_t：发射功率\n"
        "• G：天线增益\n"
        "• λ：波长\n"
        "• σ：目标 RCS\n"
        "• R：目标距离"
    )
    ax.text(8, 1.5, formula_text, fontsize=9,
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_title("雷达完整工作流程图解", fontsize=16, fontweight='bold', pad=20)

    fig.tight_layout()
    fig.savefig(output_dir / "v12_radar_workflow_diagram.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v12_radar_workflow_diagram.png'}")
    plt.close(fig)


def plot_signal_flow_detailed(
    freq_hz: float = 10e9,
    bandwidth_hz: float = 50e6,
    pulse_width_s: float = 10e-6,
    prf_hz: float = 1000.0,
    num_pulses: int = 16,
    target_range_m: float = 50e3,
    target_velocity_ms: float = 100.0,
    target_rcs_m2: float = 10.0,
    sample_rate_hz: float = 100e6,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制详细的信号流转图。

    展示每个处理步骤的输入输出信号。
    """
    ensure_dir(output_dir)

    wavelength_m = SPEED_OF_LIGHT / freq_hz
    rng = np.random.default_rng(42)

    # 生成发射波形
    waveform = generate_lfm(bandwidth_hz, pulse_width_s, sample_rate_hz)
    n_waveform = len(waveform)
    template = np.conj(waveform[::-1])

    # 计算目标参数
    target_delay_s = 2 * target_range_m / SPEED_OF_LIGHT
    target_delay_samples = int(round(target_delay_s * sample_rate_hz))
    fd_hz = 2 * target_velocity_ms / wavelength_m
    t_pri = 1.0 / prf_hz

    # 最大仿真距离
    max_range_m = 100e3
    max_delay_samples = int(round(2 * max_range_m / SPEED_OF_LIGHT * sample_rate_hz))
    n_received = max_delay_samples + n_waveform

    # 生成单脉冲回波
    received = np.zeros(n_received, dtype=np.complex128)
    amplitude = np.sqrt(target_rcs_m2)
    end_idx = min(target_delay_samples + n_waveform, n_received)
    echo_len = end_idx - target_delay_samples
    if echo_len > 0 and target_delay_samples < n_received:
        received[target_delay_samples:end_idx] += amplitude * waveform[:echo_len]

    # 添加噪声
    noise_power = 1e-10
    noise = np.sqrt(noise_power/2) * (rng.standard_normal(n_received) + 1j * rng.standard_normal(n_received))
    received += noise

    # 脉冲压缩
    compressed = matched_filter(received, template)
    n_compressed = max_delay_samples
    extract_start = n_waveform - 1
    compressed_aligned = compressed[extract_start:extract_start + n_compressed]

    # 生成多脉冲数据
    compressed_all = np.zeros((num_pulses, n_compressed), dtype=np.complex128)
    for n in range(num_pulses):
        received_n = np.zeros(n_received, dtype=np.complex128)
        doppler_phase = np.exp(1j * 2 * np.pi * fd_hz * n * t_pri)
        if echo_len > 0 and target_delay_samples < n_received:
            received_n[target_delay_samples:end_idx] += amplitude * doppler_phase * waveform[:echo_len]
        noise_n = np.sqrt(noise_power/2) * (rng.standard_normal(n_received) + 1j * rng.standard_normal(n_received))
        received_n += noise_n
        mf_output = matched_filter(received_n, template)
        compressed_all[n, :] = mf_output[extract_start:extract_start + n_compressed]

    # MTD（多普勒 FFT）
    slow_time_window = np.hamming(num_pulses)
    rdm = np.zeros((num_pulses, n_compressed), dtype=np.complex128)
    for r in range(n_compressed):
        slow_data = compressed_all[:, r] * slow_time_window
        rdm[:, r] = np.fft.fftshift(np.fft.fft(slow_data))

    rdm_power = np.abs(rdm)**2
    rdm_power_db = 10 * np.log10(np.maximum(rdm_power, 1e-40))
    rdm_power_db -= np.max(rdm_power_db)

    # 时间轴
    sample_spacing_m = SPEED_OF_LIGHT / (2 * sample_rate_hz)
    range_axis_km = np.arange(n_compressed) * sample_spacing_m / 1e3

    # 绘制信号流转图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. 发射波形
    ax1 = axes[0, 0]
    t_wave_us = np.arange(n_waveform) / sample_rate_hz * 1e6
    ax1.plot(t_wave_us, np.real(waveform), 'b-', linewidth=0.8, label='I')
    ax1.plot(t_wave_us, np.imag(waveform), 'r-', linewidth=0.8, label='Q')
    ax1.set_xlabel("时间 (μs)", fontsize=11)
    ax1.set_ylabel("幅度", fontsize=11)
    ax1.set_title("① 发射波形 (LFM)", fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # 2. 接收信号（含噪声）
    ax2 = axes[0, 1]
    t_recv_us = np.arange(n_received) / sample_rate_hz * 1e6
    ax2.plot(t_recv_us, np.abs(received), 'g-', linewidth=0.5)
    ax2.set_xlabel("时间 (μs)", fontsize=11)
    ax2.set_ylabel("幅度", fontsize=11)
    ax2.set_title("② 接收信号（回波+噪声）", fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    # 标注目标位置
    target_time_us = target_delay_s * 1e6
    ax2.axvline(x=target_time_us, color='r', linestyle='--', alpha=0.7, label=f'目标 @ {target_range_m/1e3:.0f}km')
    ax2.legend(fontsize=9)

    # 3. 脉冲压缩结果
    ax3 = axes[0, 2]
    compressed_mag_db = 20 * np.log10(np.maximum(np.abs(compressed_aligned), 1e-40))
    compressed_mag_db -= np.max(compressed_mag_db)
    ax3.plot(range_axis_km, compressed_mag_db, 'b-', linewidth=0.8)
    ax3.set_xlabel("距离 (km)", fontsize=11)
    ax3.set_ylabel("归一化幅度 (dB)", fontsize=11)
    ax3.set_title("③ 脉冲压缩结果", fontsize=12, fontweight='bold')
    ax3.set_ylim(-60, 5)
    ax3.grid(True, alpha=0.3)
    ax3.axvline(x=target_range_m/1e3, color='r', linestyle='--', alpha=0.7)

    # 4. 多脉冲压缩结果（慢时间-距离）
    ax4 = axes[1, 0]
    compressed_mag_all = np.abs(compressed_all)
    ax4.imshow(compressed_mag_all, aspect='auto', origin='lower',
              extent=[range_axis_km[0], range_axis_km[-1], 0, num_pulses],
              cmap='jet')
    ax4.set_xlabel("距离 (km)", fontsize=11)
    ax4.set_ylabel("脉冲序号", fontsize=11)
    ax4.set_title("④ 多脉冲压缩结果", fontsize=12, fontweight='bold')
    ax4.axvline(x=target_range_m/1e3, color='w', linestyle='--', alpha=0.7)

    # 5. 距离-多普勒图
    ax5 = axes[1, 1]
    doppler_bins = np.arange(num_pulses)
    velocity_axis = (doppler_bins - num_pulses/2) * (prf_hz * wavelength_m / (2 * num_pulses))
    extent_rdm = [range_axis_km[0], range_axis_km[-1], velocity_axis[0], velocity_axis[-1]]
    ax5.imshow(rdm_power_db, aspect='auto', origin='lower',
              extent=extent_rdm, cmap='jet', vmin=-50, vmax=0)
    ax5.set_xlabel("距离 (km)", fontsize=11)
    ax5.set_ylabel("速度 (m/s)", fontsize=11)
    ax5.set_title("⑤ 距离-多普勒图 (RDM)", fontsize=12, fontweight='bold')
    # 标记真实目标
    ax5.plot(target_range_m/1e3, target_velocity_ms, 'w*', markersize=15,
            markeredgecolor='black', markeredgewidth=1, label='真实目标')
    ax5.legend(fontsize=9, loc='upper right')

    # 6. 检测结果
    ax6 = axes[1, 2]
    # 简单的峰值检测
    peak_doppler = np.argmax(np.max(rdm_power, axis=1))
    peak_range = np.argmax(np.max(rdm_power, axis=0))
    detected_range_km = range_axis_km[peak_range]
    detected_velocity = velocity_axis[peak_doppler]

    ax6.imshow(rdm_power_db, aspect='auto', origin='lower',
              extent=extent_rdm, cmap='gray', vmin=-50, vmax=0, alpha=0.6)
    ax6.plot(target_range_m/1e3, target_velocity_ms, 'g^', markersize=15,
            markeredgecolor='black', markeredgewidth=1.5, label='真实目标')
    ax6.plot(detected_range_km, detected_velocity, 'rx', markersize=15,
            markeredgewidth=3, label='检测结果')
    ax6.set_xlabel("距离 (km)", fontsize=11)
    ax6.set_ylabel("速度 (m/s)", fontsize=11)
    ax6.set_title("⑥ 检测结果 vs 真实目标", fontsize=12, fontweight='bold')
    ax6.legend(fontsize=9, loc='upper right')

    # 添加距离和速度误差信息
    range_error_m = abs(detected_range_km * 1e3 - target_range_m)
    velocity_error_ms = abs(detected_velocity - target_velocity_ms)
    info_text = (f"距离误差: {range_error_m:.1f} m\n"
                f"速度误差: {velocity_error_ms:.2f} m/s\n"
                f"SNR 增益: {10*np.log10(bandwidth_hz*pulse_width_s):.1f} dB")
    ax6.text(0.02, 0.98, info_text, transform=ax6.transAxes,
            fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    fig.suptitle(
        f"雷达信号处理完整流程\n"
        f"目标: R={target_range_m/1e3:.0f}km, v={target_velocity_ms:.0f}m/s, RCS={target_rcs_m2:.0f}m²",
        fontsize=14, fontweight='bold', y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v13_signal_flow_detailed.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v13_signal_flow_detailed.png'}")
    plt.close(fig)


def plot_range_doppler_formation(
    freq_hz: float = 10e9,
    bandwidth_hz: float = 50e6,
    pulse_width_s: float = 10e-6,
    prf_hz: float = 1000.0,
    num_pulses_list: list = [4, 16, 64],
    target_range_m: float = 50e3,
    target_velocity_ms: float = 100.0,
    sample_rate_hz: float = 100e6,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制距离-多普勒图的形成过程。

    展示不同脉冲数对 RDM 分辨率的影响。
    """
    ensure_dir(output_dir)

    wavelength_m = SPEED_OF_LIGHT / freq_hz
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for idx, num_pulses in enumerate(num_pulses_list):
        ax = axes[idx]

        # 生成波形
        waveform = generate_lfm(bandwidth_hz, pulse_width_s, sample_rate_hz)
        n_waveform = len(waveform)
        template = np.conj(waveform[::-1])

        # 计算参数
        target_delay_s = 2 * target_range_m / SPEED_OF_LIGHT
        target_delay_samples = int(round(target_delay_s * sample_rate_hz))
        fd_hz = 2 * target_velocity_ms / wavelength_m
        t_pri = 1.0 / prf_hz

        max_range_m = 100e3
        max_delay_samples = int(round(2 * max_range_m / SPEED_OF_LIGHT * sample_rate_hz))
        n_received = max_delay_samples + n_waveform
        n_compressed = max_delay_samples

        # 生成多脉冲数据
        compressed_all = np.zeros((num_pulses, n_compressed), dtype=np.complex128)
        for n in range(num_pulses):
            received_n = np.zeros(n_received, dtype=np.complex128)
            doppler_phase = np.exp(1j * 2 * np.pi * fd_hz * n * t_pri)
            end_idx = min(target_delay_samples + n_waveform, n_received)
            echo_len = end_idx - target_delay_samples
            if echo_len > 0 and target_delay_samples < n_received:
                received_n[target_delay_samples:end_idx] += doppler_phase * waveform[:echo_len]
            noise_n = np.sqrt(1e-10/2) * (rng.standard_normal(n_received) + 1j * rng.standard_normal(n_received))
            received_n += noise_n
            mf_output = matched_filter(received_n, template)
            compressed_all[n, :] = mf_output[n_waveform-1:n_waveform-1+n_compressed]

        # MTD
        slow_time_window = np.hamming(num_pulses)
        rdm = np.zeros((num_pulses, n_compressed), dtype=np.complex128)
        for r in range(n_compressed):
            slow_data = compressed_all[:, r] * slow_time_window
            rdm[:, r] = np.fft.fftshift(np.fft.fft(slow_data))

        rdm_power = np.abs(rdm)**2
        rdm_power_db = 10 * np.log10(np.maximum(rdm_power, 1e-40))
        rdm_power_db -= np.max(rdm_power_db)

        # 绘制
        sample_spacing_m = SPEED_OF_LIGHT / (2 * sample_rate_hz)
        range_axis_km = np.arange(n_compressed) * sample_spacing_m / 1e3
        doppler_bins = np.arange(num_pulses)
        velocity_axis = (doppler_bins - num_pulses/2) * (prf_hz * wavelength_m / (2 * num_pulses))

        extent_rdm = [range_axis_km[0], range_axis_km[-1], velocity_axis[0], velocity_axis[-1]]
        ax.imshow(rdm_power_db, aspect='auto', origin='lower',
                 extent=extent_rdm, cmap='jet', vmin=-50, vmax=0)
        ax.plot(target_range_m/1e3, target_velocity_ms, 'w*', markersize=15,
               markeredgecolor='black', markeredgewidth=1)
        ax.set_xlabel("距离 (km)", fontsize=11)
        ax.set_ylabel("速度 (m/s)", fontsize=11)

        # 计算速度分辨率
        vel_resolution = wavelength_m * prf_hz / (2 * num_pulses)
        ax.set_title(f"N = {num_pulses} 脉冲\n速度分辨率 = {vel_resolution:.2f} m/s",
                    fontsize=12, fontweight='bold')

    fig.suptitle(
        "距离-多普勒图的形成过程\n"
        "（脉冲数越多，速度分辨率越高）",
        fontsize=14, fontweight='bold', y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v14_rdm_formation.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v14_rdm_formation.png'}")
    plt.close(fig)


def run_all_tutorials(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """运行所有工作流程可视化教程。

    Args:
        output_dir: 输出目录
    """
    print("=" * 60)
    print("雷达工作流程可视化教程")
    print("=" * 60)

    print("\n1. 绘制雷达工作流程框图...")
    plot_radar_workflow_diagram(output_dir)

    print("\n2. 绘制详细信号流转图...")
    plot_signal_flow_detailed(output_dir=output_dir)

    print("\n3. 绘制距离-多普勒图形成过程...")
    plot_range_doppler_formation(output_dir=output_dir)

    print("\n" + "=" * 60)
    print("所有工作流程可视化教程完成！")
    print(f"输出目录: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tutorials()
