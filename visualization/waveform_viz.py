"""波形与脉冲压缩可视化模块。

展示雷达信号的时域和频域特性，帮助理解：
- LFM 脉冲的 I/Q 波形
- LFM 信号的频谱特性
- 脉冲压缩的原理和效果
- 时宽带宽积的物理含义

可视化输出：
- 时域波形（I/Q 两路）
- 频谱图
- 时频图（短时傅里叶变换）
- 脉冲压缩前后对比
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams
from scipy.signal import stft

from lib.paths import TUTORIALS_OUTPUT, ensure_dir

# 中文字体设置
rcParams["font.sans-serif"] = ["Arial Unicode MS", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False

# FFT 约定：numpy.fft.fft（正变换无 1/N 缩放）
# Parseval: sum(|x|^2) = (1/N) * sum(|X|^2)


def generate_lfm(
    bandwidth_hz: float,
    pulse_width_s: float,
    sample_rate_hz: float,
    up_chirp: bool = True,
) -> np.ndarray:
    """生成线性调频（LFM）复基带信号。

    LFM 是最常用的雷达波形。频率随时间线性变化（上调频或下调频），
    使得压缩后能同时获得大时宽（高能量）和大带宽（高分辨率）。

    数学表达式：s(t) = rect(t/T) * exp(j * π * K * t²)
      其中 K = B/T 是调频斜率，B 是带宽，T 是脉宽。

    Args:
        bandwidth_hz:  信号带宽 (Hz)
        pulse_width_s: 脉冲宽度 (s)
        sample_rate_hz:采样率 (Hz)
        up_chirp:      True 为上调频，False 为下调频

    Returns:
        复数数组
    """
    num_samples = int(round(pulse_width_s * sample_rate_hz))
    t = np.arange(num_samples) / sample_rate_hz

    sign = 1.0 if up_chirp else -1.0
    chirp_rate = sign * bandwidth_hz / pulse_width_s

    phase = np.pi * chirp_rate * t**2
    return np.exp(1j * phase)


def matched_filter(signal: np.ndarray, template: np.ndarray) -> np.ndarray:
    """频域匹配滤波。

    匹配滤波器是白噪声背景下检测已知波形的最优滤波器。
    """
    n_fft = len(signal) + len(template) - 1
    n_fft = int(2 ** np.ceil(np.log2(n_fft)))

    S = np.fft.fft(signal, n_fft)
    H = np.fft.fft(template, n_fft)
    result = np.fft.ifft(S * H)

    return result[:len(signal) + len(template) - 1]


def plot_lfm_time_domain(
    bandwidth_hz: float = 50e6,
    pulse_width_s: float = 10e-6,
    sample_rate_hz: float = 100e6,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制 LFM 脉冲的时域波形。

    展示 I/Q 两路信号，帮助理解复基带信号的结构。
    """
    ensure_dir(output_dir)

    # 生成 LFM 信号
    waveform = generate_lfm(bandwidth_hz, pulse_width_s, sample_rate_hz)
    n_samples = len(waveform)
    t_us = np.arange(n_samples) / sample_rate_hz * 1e6  # 时间 (μs)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    # I 路
    ax1 = axes[0]
    ax1.plot(t_us, np.real(waveform), 'b-', linewidth=0.8)
    ax1.set_xlabel("时间 (μs)", fontsize=12)
    ax1.set_ylabel("幅度", fontsize=12)
    ax1.set_title("I 路（实部）", fontsize=13)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, t_us[-1])

    # Q 路
    ax2 = axes[1]
    ax2.plot(t_us, np.imag(waveform), 'r-', linewidth=0.8)
    ax2.set_xlabel("时间 (μs)", fontsize=12)
    ax2.set_ylabel("幅度", fontsize=12)
    ax2.set_title("Q 路（虚部）", fontsize=13)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, t_us[-1])

    # 幅度和相位
    ax3 = axes[2]
    ax3_twin = ax3.twinx()

    amplitude = np.abs(waveform)
    phase_rad = np.unwrap(np.angle(waveform))
    phase_deg = np.rad2deg(phase_rad)

    ax3.plot(t_us, amplitude, 'g-', linewidth=1.5, label="幅度")
    ax3_twin.plot(t_us, phase_deg, 'm-', linewidth=0.8, label="相位")

    ax3.set_xlabel("时间 (μs)", fontsize=12)
    ax3.set_ylabel("幅度", fontsize=12, color='g')
    ax3_twin.set_ylabel("相位 (°)", fontsize=12, color='m')
    ax3.set_title("幅度与相位", fontsize=13)
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(0, t_us[-1])

    # 合并图例
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    fig.suptitle(
        f"LFM 脉冲时域波形\n"
        f"B = {bandwidth_hz/1e6:.0f} MHz, T = {pulse_width_s*1e6:.0f} μs, "
        f"TB = {bandwidth_hz*pulse_width_s:.0f}",
        fontsize=14, y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v07_lfm_time_domain.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v07_lfm_time_domain.png'}")
    plt.close(fig)


def plot_lfm_frequency_domain(
    bandwidth_hz: float = 50e6,
    pulse_width_s: float = 10e-6,
    sample_rate_hz: float = 100e6,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制 LFM 脉冲的频谱。

    展示 LFM 信号的频谱特性，帮助理解带宽和时宽带宽积。
    """
    ensure_dir(output_dir)

    # 生成 LFM 信号
    waveform = generate_lfm(bandwidth_hz, pulse_width_s, sample_rate_hz)
    n_samples = len(waveform)

    # FFT
    spectrum = np.fft.fftshift(np.fft.fft(waveform))
    freq_mhz = np.fft.fftshift(np.fft.fftfreq(n_samples, 1/sample_rate_hz)) / 1e6
    spectrum_db = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-40))
    spectrum_db -= np.max(spectrum_db)  # 归一化

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 幅度谱
    ax1.plot(freq_mhz, spectrum_db, 'b-', linewidth=0.8)
    ax1.set_xlabel("频率 (MHz)", fontsize=12)
    ax1.set_ylabel("归一化幅度 (dB)", fontsize=12)
    ax1.set_title("LFM 信号频谱", fontsize=13)
    ax1.set_xlim(-sample_rate_hz/2/1e6, sample_rate_hz/2/1e6)
    ax1.set_ylim(-60, 5)
    ax1.grid(True, alpha=0.3)

    # 标注带宽
    ax1.axvline(x=-bandwidth_hz/2/1e6, color='r', linestyle='--', alpha=0.5)
    ax1.axvline(x=bandwidth_hz/2/1e6, color='r', linestyle='--', alpha=0.5)
    ax1.annotate(f"B = {bandwidth_hz/1e6:.0f} MHz",
                xy=(0, -40), fontsize=11, color='red',
                ha='center')

    # 功率谱密度
    psd = np.abs(spectrum)**2 / n_samples
    psd_db = 10 * np.log10(np.maximum(psd, 1e-40))
    psd_db -= np.max(psd_db)

    ax2.plot(freq_mhz, psd_db, 'r-', linewidth=0.8)
    ax2.set_xlabel("频率 (MHz)", fontsize=12)
    ax2.set_ylabel("归一化功率谱密度 (dB)", fontsize=12)
    ax2.set_title("LFM 信号功率谱密度", fontsize=13)
    ax2.set_xlim(-sample_rate_hz/2/1e6, sample_rate_hz/2/1e6)
    ax2.set_ylim(-60, 5)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"LFM 脉冲频域特性\n"
        f"B = {bandwidth_hz/1e6:.0f} MHz, T = {pulse_width_s*1e6:.0f} μs, "
        f"TB = {bandwidth_hz*pulse_width_s:.0f}",
        fontsize=14, y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v08_lfm_frequency_domain.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v08_lfm_frequency_domain.png'}")
    plt.close(fig)


def plot_lfm_spectrogram(
    bandwidth_hz: float = 50e6,
    pulse_width_s: float = 10e-6,
    sample_rate_hz: float = 100e6,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制 LFM 脉冲的时频图（短时傅里叶变换）。

    展示 LFM 信号的频率随时间线性变化特性。
    """
    ensure_dir(output_dir)

    # 生成 LFM 信号
    waveform = generate_lfm(bandwidth_hz, pulse_width_s, sample_rate_hz)
    n_samples = len(waveform)

    # 短时傅里叶变换
    nperseg = 64
    noverlap = 48
    f, t, Zxx = stft(waveform, fs=sample_rate_hz, nperseg=nperseg, noverlap=noverlap)

    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    # 时域波形
    ax1 = axes[0]
    t_us = np.arange(n_samples) / sample_rate_hz * 1e6
    ax1.plot(t_us, np.real(waveform), 'b-', linewidth=0.8, label='I 路')
    ax1.plot(t_us, np.imag(waveform), 'r-', linewidth=0.8, label='Q 路')
    ax1.set_xlabel("时间 (μs)", fontsize=12)
    ax1.set_ylabel("幅度", fontsize=12)
    ax1.set_title("时域波形", fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, t_us[-1])

    # 时频图
    ax2 = axes[1]
    t_stft_us = t * 1e6
    f_stft_mhz = f / 1e6

    # 计算瞬时频率
    inst_freq = np.diff(np.unwrap(np.angle(waveform))) / (2 * np.pi) * sample_rate_hz
    inst_freq_mhz = inst_freq / 1e6

    im = ax2.pcolormesh(t_stft_us, f_stft_mhz, np.abs(Zxx),
                        shading='gouraud', cmap='jet')
    ax2.set_xlabel("时间 (μs)", fontsize=12)
    ax2.set_ylabel("频率 (MHz)", fontsize=12)
    ax2.set_title("时频图（短时傅里叶变换）", fontsize=13)
    fig.colorbar(im, ax=ax2, label="幅度")

    # 叠加瞬时频率曲线
    t_inst_us = np.arange(len(inst_freq)) / sample_rate_hz * 1e6
    ax2.plot(t_inst_us, inst_freq_mhz, 'w--', linewidth=2, label='瞬时频率')
    ax2.legend(fontsize=10, loc='upper left')

    fig.suptitle(
        f"LFM 脉冲时频特性\n"
        f"B = {bandwidth_hz/1e6:.0f} MHz, T = {pulse_width_s*1e6:.0f} μs, "
        f"调频斜率 K = {bandwidth_hz/pulse_width_s/1e12:.0f} MHz/μs",
        fontsize=14, y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v09_lfm_spectrogram.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v09_lfm_spectrogram.png'}")
    plt.close(fig)


def plot_pulse_compression_comparison(
    bandwidth_hz: float = 50e6,
    pulse_width_s: float = 10e-6,
    sample_rate_hz: float = 100e6,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制脉冲压缩前后对比。

    展示匹配滤波的效果：
    - 压缩前：脉宽 T
    - 压缩后：脉宽 1/B
    - SNR 增益 = T × B
    """
    ensure_dir(output_dir)

    # 生成 LFM 信号
    waveform = generate_lfm(bandwidth_hz, pulse_width_s, sample_rate_hz)
    n_samples = len(waveform)

    # 匹配滤波模板（时间反转共轭）
    template = np.conj(waveform[::-1])

    # 添加噪声模拟接收信号
    rng = np.random.default_rng(42)
    snr_db = 10
    signal_power = 1.0
    noise_power = signal_power / (10**(snr_db/10))
    noise = np.sqrt(noise_power/2) * (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples))
    received = waveform + noise

    # 脉冲压缩
    compressed = matched_filter(received, template)

    # 时间轴
    t_us = np.arange(n_samples) / sample_rate_hz * 1e6
    t_comp_us = np.arange(len(compressed)) / sample_rate_hz * 1e6

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 压缩前：时域
    ax1 = axes[0, 0]
    ax1.plot(t_us, np.abs(received), 'b-', linewidth=0.8)
    ax1.set_xlabel("时间 (μs)", fontsize=12)
    ax1.set_ylabel("幅度", fontsize=12)
    ax1.set_title("压缩前：时域幅度", fontsize=13)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, t_us[-1])

    # 压缩前：频域
    ax2 = axes[0, 1]
    spectrum = np.fft.fftshift(np.fft.fft(received))
    freq_mhz = np.fft.fftshift(np.fft.fftfreq(n_samples, 1/sample_rate_hz)) / 1e6
    spectrum_db = 20 * np.log10(np.maximum(np.abs(spectrum), 1e-40))
    spectrum_db -= np.max(spectrum_db)
    ax2.plot(freq_mhz, spectrum_db, 'b-', linewidth=0.8)
    ax2.set_xlabel("频率 (MHz)", fontsize=12)
    ax2.set_ylabel("归一化幅度 (dB)", fontsize=12)
    ax2.set_title("压缩前：频谱", fontsize=13)
    ax2.set_xlim(-sample_rate_hz/2/1e6, sample_rate_hz/2/1e6)
    ax2.set_ylim(-60, 5)
    ax2.grid(True, alpha=0.3)

    # 压缩后：时域
    ax3 = axes[1, 0]
    compressed_mag = np.abs(compressed)
    compressed_mag_db = 20 * np.log10(np.maximum(compressed_mag, 1e-40))
    compressed_mag_db -= np.max(compressed_mag_db)
    ax3.plot(t_comp_us, compressed_mag_db, 'r-', linewidth=0.8)
    ax3.set_xlabel("时间 (μs)", fontsize=12)
    ax3.set_ylabel("归一化幅度 (dB)", fontsize=12)
    ax3.set_title("压缩后：时域幅度 (dB)", fontsize=13)
    ax3.set_xlim(0, t_comp_us[-1])
    ax3.set_ylim(-60, 5)
    ax3.grid(True, alpha=0.3)

    # 标注主瓣宽度
    # 主瓣宽度 ≈ 1/B = 1/50MHz = 20ns = 0.02μs
    mainlobe_width_us = 1/bandwidth_hz * 1e6
    ax3.axvline(x=t_comp_us[np.argmax(compressed_mag)] - mainlobe_width_us/2,
                color='g', linestyle='--', alpha=0.5)
    ax3.axvline(x=t_comp_us[np.argmax(compressed_mag)] + mainlobe_width_us/2,
                color='g', linestyle='--', alpha=0.5)
    ax3.annotate(f"主瓣宽度 ≈ 1/B = {mainlobe_width_us:.3f} μs",
                xy=(t_comp_us[np.argmax(compressed_mag)], -30),
                fontsize=10, color='green', ha='center')

    # 压缩后：频域
    ax4 = axes[1, 1]
    spectrum_comp = np.fft.fftshift(np.fft.fft(compressed))
    n_comp = len(compressed)
    freq_comp_mhz = np.fft.fftshift(np.fft.fftfreq(n_comp, 1/sample_rate_hz)) / 1e6
    spectrum_comp_db = 20 * np.log10(np.maximum(np.abs(spectrum_comp), 1e-40))
    spectrum_comp_db -= np.max(spectrum_comp_db)
    ax4.plot(freq_comp_mhz, spectrum_comp_db, 'r-', linewidth=0.8)
    ax4.set_xlabel("频率 (MHz)", fontsize=12)
    ax4.set_ylabel("归一化幅度 (dB)", fontsize=12)
    ax4.set_title("压缩后：频谱", fontsize=13)
    ax4.set_xlim(-sample_rate_hz/2/1e6, sample_rate_hz/2/1e6)
    ax4.set_ylim(-60, 5)
    ax4.grid(True, alpha=0.3)

    fig.suptitle(
        f"脉冲压缩前后对比\n"
        f"B = {bandwidth_hz/1e6:.0f} MHz, T = {pulse_width_s*1e6:.0f} μs, "
        f"TB = {bandwidth_hz*pulse_width_s:.0f} (SNR 增益 ≈ {10*np.log10(bandwidth_hz*pulse_width_s):.1f} dB)",
        fontsize=14, y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v10_pulse_compression_comparison.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v10_pulse_compression_comparison.png'}")
    plt.close(fig)


def plot_tb_product_comparison(
    sample_rate_hz: float = 100e6,
    output_dir: Path = TUTORIALS_OUTPUT,
) -> None:
    """绘制不同时宽带宽积的脉冲压缩效果对比。

    展示 TB 增益的物理含义：不是"放大"信号，而是"压缩"噪声。
    """
    ensure_dir(output_dir)

    # 不同 TB 值
    tb_configs = [
        {"bandwidth_hz": 10e6, "pulse_width_s": 1e-6, "label": "TB = 10"},
        {"bandwidth_hz": 10e6, "pulse_width_s": 10e-6, "label": "TB = 100"},
        {"bandwidth_hz": 50e6, "pulse_width_s": 10e-6, "label": "TB = 500"},
        {"bandwidth_hz": 50e6, "pulse_width_s": 20e-6, "label": "TB = 1000"},
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for idx, config in enumerate(tb_configs):
        ax = axes[idx // 2, idx % 2]

        bandwidth_hz = config["bandwidth_hz"]
        pulse_width_s = config["pulse_width_s"]
        tb = bandwidth_hz * pulse_width_s

        # 生成信号
        waveform = generate_lfm(bandwidth_hz, pulse_width_s, sample_rate_hz)
        n_samples = len(waveform)
        template = np.conj(waveform[::-1])

        # 添加噪声
        rng = np.random.default_rng(42)
        snr_db = 0  # 0 dB SNR
        signal_power = 1.0
        noise_power = signal_power / (10**(snr_db/10))
        noise = np.sqrt(noise_power/2) * (rng.standard_normal(n_samples) + 1j * rng.standard_normal(n_samples))
        received = waveform + noise

        # 脉冲压缩
        compressed = matched_filter(received, template)

        # 绘制
        n_comp = len(compressed)
        t_comp_us = np.arange(n_comp) / sample_rate_hz * 1e6
        compressed_mag = np.abs(compressed)
        compressed_mag_db = 20 * np.log10(np.maximum(compressed_mag, 1e-40))
        compressed_mag_db -= np.max(compressed_mag_db)

        ax.plot(t_comp_us, compressed_mag_db, 'b-', linewidth=0.8)
        ax.set_xlabel("时间 (μs)", fontsize=12)
        ax.set_ylabel("归一化幅度 (dB)", fontsize=12)
        ax.set_title(f"{config['label']}\nSNR 增益 ≈ {10*np.log10(tb):.1f} dB", fontsize=13)
        ax.set_xlim(0, t_comp_us[-1])
        ax.set_ylim(-60, 5)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "不同时宽带宽积的脉冲压缩效果\n"
        "（TB 越大，SNR 增益越高，主瓣越窄）",
        fontsize=14, y=1.02
    )
    fig.tight_layout()
    fig.savefig(output_dir / "v11_tb_product_comparison.png", dpi=150, bbox_inches="tight")
    print(f"  已保存: {output_dir / 'v11_tb_product_comparison.png'}")
    plt.close(fig)


def run_all_tutorials(output_dir: Path = TUTORIALS_OUTPUT) -> None:
    """运行所有波形可视化教程。

    Args:
        output_dir: 输出目录
    """
    print("=" * 60)
    print("波形与脉冲压缩可视化教程")
    print("=" * 60)

    print("\n1. 绘制 LFM 时域波形...")
    plot_lfm_time_domain(output_dir=output_dir)

    print("\n2. 绘制 LFM 频谱...")
    plot_lfm_frequency_domain(output_dir=output_dir)

    print("\n3. 绘制 LFM 时频图...")
    plot_lfm_spectrogram(output_dir=output_dir)

    print("\n4. 绘制脉冲压缩前后对比...")
    plot_pulse_compression_comparison(output_dir=output_dir)

    print("\n5. 绘制 TB 增益对比...")
    plot_tb_product_comparison(output_dir=output_dir)

    print("\n" + "=" * 60)
    print("所有波形可视化教程完成！")
    print(f"输出目录: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tutorials()
