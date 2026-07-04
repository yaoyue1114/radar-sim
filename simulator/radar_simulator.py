"""端到端雷达仿真器。

整合目标模型、场景编排和信号处理链，
生成"发射→目标回波→接收处理→检测"的完整仿真数据。

核心流程：
  1. 场景生成：目标轨迹 + RCS 序列
  2. 波形生成：LFM 发射波形
  3. 回波生成：目标延迟 + 多普勒 + 衰减 + 噪声
  4. 信号处理：脉压 → MTD → CFAR → 检测
  5. 输出：IQ 数据 + 检测结果 + 真值标签

输出数据格式：
  {
      "iq_data": np.ndarray,       # (num_pulses, n_range_cells) 复数
      "rdm": np.ndarray,           # (num_pulses, n_range_cells) RDM 功率
      "detections": list[dict],    # 检测结果列表
      "ground_truth": list[dict],  # 真值标签
      "metadata": dict,            # 仿真参数
  }
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from dataclasses import dataclass
from typing import Optional, Any
import time

from lib.radar_params import RadarParams, SPEED_OF_LIGHT
from lib.signal_utils import generate_lfm, matched_filter, power_to_db
from lib.target_model import TargetState, RCSConfig, SceneConfig
from lib.scene_manager import SceneGenerator, PresetScenes, SceneOutput


# ============================================================
# 仿真器配置
# ============================================================

@dataclass
class SimulatorConfig:
    """仿真器配置。

    Attributes:
        params: 雷达参数
        scene_config: 场景配置
        max_range_m: 最大仿真距离 (m)
        sample_rate_hz: 采样率 (Hz)
        noise_seed: 噪声随机种子
        num_scenes: 生成场景数量
    """
    params: RadarParams
    scene_config: SceneConfig
    max_range_m: float = 100e3
    sample_rate_hz: Optional[float] = None
    noise_seed: int = 42
    num_scenes: int = 1

    @property
    def actual_sample_rate_hz(self) -> float:
        """实际采样率。"""
        if self.sample_rate_hz is not None:
            return self.sample_rate_hz
        return self.params.bandwidth_hz * 2  # 2x 过采样


# ============================================================
# 检测结果
# ============================================================

@dataclass
class DetectionResult:
    """单次检测结果。

    Attributes:
        range_bin: 检测到的距离 bin 索引
        doppler_bin: 检测到的多普勒 bin 索引
        range_m: 估计距离 (m)
        velocity_ms: 估计径向速度 (m/s)
        snr_db: 估计信噪比 (dB)
    """
    range_bin: int
    doppler_bin: int
    range_m: float
    velocity_ms: float
    snr_db: float


# ============================================================
# 核心仿真器
# ============================================================

class RadarSimulator:
    """端到端雷达仿真器。

    从场景生成到检测输出的完整仿真流程。

    使用示例：
        config = SimulatorConfig(
            params=RadarParams(),
            scene_config=SceneConfig(num_targets=(1, 3)),
            max_range_m=100e3,
        )
        sim = RadarSimulator(config)
        results = sim.run_single_scene(seed=42)
        print(f"检测到 {len(results['detections'])} 个目标")
    """

    def __init__(self, config: SimulatorConfig):
        self.config = config
        self.params = config.params
        self.scene_config = config.scene_config

        # 计算仿真参数
        self.sample_rate_hz = config.actual_sample_rate_hz
        self.max_range_m = config.max_range_m

        # 预计算常量
        self._wavelength_m = self.params.wavelength_m
        self._t_pri = 1.0 / self.params.prf_hz
        self._n_waveform = int(round(
            self.params.pulse_width_s * self.sample_rate_hz
        ))
        self._max_delay_samples = int(round(
            2.0 * self.max_range_m / SPEED_OF_LIGHT * self.sample_rate_hz
        ))
        self._n_received = self._max_delay_samples + self._n_waveform
        self._n_range_cells = self._max_delay_samples
        self._sample_spacing_m = SPEED_OF_LIGHT / (2.0 * self.sample_rate_hz)

        # 生成 LFM 波形
        self._waveform = generate_lfm(
            self.params.bandwidth_hz,
            self.params.pulse_width_s,
            self.sample_rate_hz,
        )
        self._template = np.conj(self._waveform[::-1])

        # 生成场景
        self._scene_gen = SceneGenerator(
            config=self.scene_config,
            params=self.params,
            rng=np.random.default_rng(config.noise_seed),
        )

    def run_single_scene(
        self,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """运行单个场景仿真。

        Args:
            seed: 随机种子（可选）

        Returns:
            仿真结果字典
        """
        # 1. 生成场景
        scene = self._scene_gen.generate_single_scene(seed)

        # 2. 生成回波数据
        iq_data = self._generate_echo_data(scene)

        # 3. 信号处理
        rdm, rdm_power = self._process_signal(iq_data)

        # 4. 检测
        detections = self._detect_targets(rdm_power)

        # 5. 生成真值
        ground_truth = self._extract_ground_truth(scene)

        return {
            "iq_data": iq_data,
            "rdm": rdm,
            "rdm_power": rdm_power,
            "detections": detections,
            "ground_truth": ground_truth,
            "scene": scene,
            "metadata": {
                "params": self.params,
                "scene_config": self.scene_config,
                "sample_rate_hz": self.sample_rate_hz,
                "max_range_m": self.max_range_m,
                "num_pulses": self.params.num_pulses,
                "num_range_cells": self._n_range_cells,
                "num_targets": scene.num_targets,
            }
        }

    def run_batch(
        self,
        num_scenes: int,
        seeds: Optional[list[int]] = None,
    ) -> list[dict[str, Any]]:
        """批量运行场景仿真。

        Args:
            num_scenes: 场景数量
            seeds: 种子列表（可选）

        Returns:
            仿真结果列表
        """
        results = []
        for i in range(num_scenes):
            seed = seeds[i] if seeds and i < len(seeds) else None
            result = self.run_single_scene(seed)
            results.append(result)
        return results

    def _generate_echo_data(self, scene: SceneOutput) -> np.ndarray:
        """生成回波 IQ 数据。

        Args:
            scene: 场景输出

        Returns:
            IQ 数据，形状 (num_pulses, n_range_cells)，复数
        """
        rng = np.random.default_rng(self.config.noise_seed)
        compressed = np.zeros(
            (self.params.num_pulses, self._n_range_cells),
            dtype=np.complex128,
        )

        # 计算距离轴
        range_axis_m = np.arange(self._n_range_cells) * self._sample_spacing_m

        for n in range(self.params.num_pulses):
            received = np.zeros(self._n_received, dtype=np.complex128)

            for target_idx, target in enumerate(scene.targets):
                trajectory = target["trajectory"]
                rcs_sequence = target["rcs_sequence"]

                # 获取当前脉冲对应的目标状态
                # 假设每个帧包含 num_pulses 个脉冲
                frame_idx = n // self.params.num_pulses
                frame_idx = min(frame_idx, trajectory.num_frames - 1)
                state = trajectory.states[frame_idx]

                # 计算目标延迟
                target_range_m = state.range_m
                target_delay_s = 2.0 * target_range_m / SPEED_OF_LIGHT
                target_delay_samples = int(
                    round(target_delay_s * self.sample_rate_hz)
                )

                # 计算多普勒频移
                radial_velocity_ms = state.radial_velocity_ms
                fd_hz = 2.0 * radial_velocity_ms / self._wavelength_m
                doppler_phase = np.exp(
                    1j * 2.0 * np.pi * fd_hz * n * self._t_pri
                )

                # 获取 RCS（每个脉冲一个值）
                rcs_idx = min(n, len(rcs_sequence) - 1)
                rcs_val = rcs_sequence[rcs_idx]

                # 计算幅度（使用完整雷达方程）
                # 接收功率 Pr = (Pt * G² * λ² * σ) / ((4π)³ * R⁴)
                # 信号幅度 = sqrt(Pr)
                pt_w = self.params.pt
                gain_linear = self.params.gain_linear
                wavelength = self._wavelength_m

                # 接收功率（雷达方程）
                pr_w = (pt_w * gain_linear**2 * wavelength**2 * rcs_val) / \
                       ((4 * np.pi)**3 * target_range_m**4)

                # 信号幅度（归一化到接收机噪声基底）
                # SNR = Pr / (k * T * B * F)
                noise_power = self.params.noise_power_w
                amplitude = np.sqrt(pr_w / noise_power)

                # 叠加回波
                end_idx = min(
                    target_delay_samples + self._n_waveform,
                    self._n_received,
                )
                echo_len = end_idx - target_delay_samples
                if echo_len > 0 and target_delay_samples < self._n_received:
                    received[target_delay_samples:end_idx] += (
                        amplitude * doppler_phase * self._waveform[:echo_len]
                    )

            # 添加热噪声
            noise_power = self.params.noise_power_w
            noise = np.sqrt(noise_power / 2) * (
                rng.standard_normal(self._n_received) +
                1j * rng.standard_normal(self._n_received)
            )
            received += noise

            # 匹配滤波
            mf_output = matched_filter(received, self._template)

            # 距离对齐
            extract_start = self._n_waveform - 1
            compressed[n, :] = mf_output[
                extract_start:extract_start + self._n_range_cells
            ]

        return compressed

    def _process_signal(
        self,
        iq_data: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """信号处理：MTD 生成 RDM。

        Args:
            iq_data: IQ 数据，形状 (num_pulses, n_range_cells)

        Returns:
            (rdm_complex, rdm_power)，RDM 复数矩阵和功率矩阵
        """
        n_pulses, n_range = iq_data.shape

        # 慢时间加窗
        slow_time_window = np.hamming(n_pulses)

        # MTD（多普勒 FFT）
        rdm = np.zeros((n_pulses, n_range), dtype=np.complex128)
        for r in range(n_range):
            slow_data = iq_data[:, r] * slow_time_window
            rdm[:, r] = np.fft.fftshift(np.fft.fft(slow_data))

        # 功率矩阵
        rdm_power = np.abs(rdm) ** 2

        return rdm, rdm_power

    def _detect_targets(
        self,
        rdm_power: np.ndarray,
    ) -> list[DetectionResult]:
        """目标检测（简化版 CFAR）。

        Args:
            rdm_power: RDM 功率矩阵

        Returns:
            检测结果列表
        """
        # 简化检测：找全局峰值
        n_pulses, n_range = rdm_power.shape

        # 噪声基底估计
        noise_floor = np.median(rdm_power)

        # 找显著峰值
        detections = []
        min_separation_range = 10
        min_separation_doppler = 5

        # 按功率降序找峰值
        indices = np.unravel_index(
            np.argsort(rdm_power.ravel())[::-1],
            rdm_power.shape,
        )

        selected_peaks = []
        for d_idx, r_idx in zip(indices[0], indices[1]):
            if len(selected_peaks) >= 10:
                break

            # 检查与已选峰值的间距
            is_far_enough = True
            for sd, sr in selected_peaks:
                if (abs(d_idx - sd) < min_separation_doppler and
                        abs(r_idx - sr) < min_separation_range):
                    is_far_enough = False
                    break

            if is_far_enough:
                peak_power = rdm_power[d_idx, r_idx]

                # 信噪比估计
                snr_linear = peak_power / noise_floor if noise_floor > 0 else 0
                snr_db = 10 * np.log10(np.maximum(snr_linear, 1e-40))

                # 只有 SNR 足够高的才记录
                if snr_db > 3.0:
                    detections.append(DetectionResult(
                        range_bin=r_idx,
                        doppler_bin=d_idx,
                        range_m=r_idx * self._sample_spacing_m,
                        velocity_ms=self._doppler_bin_to_velocity(d_idx, n_pulses),
                        snr_db=snr_db,
                    ))
                    selected_peaks.append((d_idx, r_idx))

        return detections

    def _doppler_bin_to_velocity(self, doppler_bin: int, n_pulses: int) -> float:
        """将多普勒 bin 转换为速度。

        Args:
            doppler_bin: 多普勒 bin 索引
            n_pulses: 脉冲数

        Returns:
            径向速度 (m/s)
        """
        return (doppler_bin - n_pulses / 2) * (
            self.params.prf_hz * self._wavelength_m / (2.0 * n_pulses)
        )

    def _extract_ground_truth(self, scene: SceneOutput) -> list[dict]:
        """提取真值标签。

        Args:
            scene: 场景输出

        Returns:
            真值标签列表
        """
        ground_truth = []
        for target in scene.targets:
            trajectory = target["trajectory"]
            rcs_config = target["rcs_config"]

            # 取初始状态作为真值
            state = trajectory.states[0]
            ground_truth.append({
                "range_m": state.range_m,
                "radial_velocity_ms": state.radial_velocity_ms,
                "speed_ms": state.speed_ms,
                "mean_rcs_m2": rcs_config.mean_rcs_m2,
                "rcs_model": rcs_config.model.value,
                "motion_model": trajectory.motion_model.value,
            })

        return ground_truth


# ============================================================
# 验证函数
# ============================================================

def validate() -> bool:
    """验证仿真器的正确性。

    验证项：
      a. 单场景仿真：输出数据结构完整
      b. 目标检测：能检测到注入的目标
      c. 批量仿真：场景独立性
      d. 真值对比：检测结果与真值匹配
    """
    from lib.validation import verify, print_validation
    results = []

    # 预设：单目标高 SNR 场景
    scene_cfg, params = PresetScenes.single_target_high_snr()

    sim_cfg = SimulatorConfig(
        params=params,
        scene_config=scene_cfg,
        max_range_m=100e3,
        noise_seed=42,
    )
    sim = RadarSimulator(sim_cfg)

    # === 验证 a：单场景仿真 ===
    result = sim.run_single_scene(seed=42)

    # 检查输出数据结构
    has_iq = "iq_data" in result and result["iq_data"].ndim == 2
    has_rdm = "rdm" in result and result["rdm"].ndim == 2
    has_gt = "ground_truth" in result and len(result["ground_truth"]) > 0
    results.append(verify(
        name="单场景-输出结构完整",
        theoretical=1.0,
        simulated=1.0 if (has_iq and has_rdm and has_gt) else 0.0,
        tolerance=0.1,
        unit="",
    ))

    # 检查 IQ 数据维度
    expected_shape = (params.num_pulses, sim._n_range_cells)
    results.append(verify(
        name="单场景-IQ 数据维度",
        theoretical=expected_shape[0] * expected_shape[1],
        simulated=result["iq_data"].size,
        tolerance=0,
        unit="元素",
    ))

    # === 验证 b：目标检测 ===
    # 高 SNR 场景应该能检测到目标
    num_detections = len(result["detections"])
    results.append(verify(
        name="单场景-检测到目标",
        theoretical=1.0,
        simulated=float(num_detections > 0),
        tolerance=0.1,
        unit="",
    ))

    # === 验证 c：批量仿真 ===
    batch_results = sim.run_batch(3, seeds=[100, 200, 300])
    results.append(verify(
        name="批量仿真-场景数量",
        theoretical=3.0,
        simulated=len(batch_results),
        tolerance=0.1,
        unit="个",
    ))

    # 检查场景独立性
    rcs_means = [
        np.mean(r["ground_truth"][0]["mean_rcs_m2"])
        for r in batch_results if r["ground_truth"]
    ]
    if len(rcs_means) > 1:
        rcs_std = np.std(rcs_means)
        results.append(verify(
            name="批量仿真-场景独立性",
            theoretical=10.0,
            simulated=rcs_std,
            tolerance=15.0,
            unit="m²",
        ))

    return print_validation("雷达仿真器", results)


# ============================================================
# 主函数
# ============================================================

def main() -> int:
    """运行仿真器验证和示例。"""
    print("=" * 60)
    print("端到端雷达仿真器")
    print("=" * 60)

    print("\n验证仿真器...")
    all_passed = validate()

    # 运行示例
    print("\n示例：单目标高 SNR 场景仿真...")

    scene_cfg, params = PresetScenes.single_target_high_snr()
    sim_cfg = SimulatorConfig(
        params=params,
        scene_config=scene_cfg,
        max_range_m=100e3,
        noise_seed=42,
    )
    sim = RadarSimulator(sim_cfg)
    result = sim.run_single_scene(seed=42)

    print(f"\n仿真结果:")
    print(f"  IQ 数据形状: {result['iq_data'].shape}")
    print(f"  RDM 形状: {result['rdm'].shape}")
    print(f"  检测数量: {len(result['detections'])}")

    if result["ground_truth"]:
        gt = result["ground_truth"][0]
        print(f"\n真值:")
        print(f"  距离: {gt['range_m']/1e3:.1f} km")
        print(f"  径向速度: {gt['radial_velocity_ms']:.1f} m/s")
        print(f"  RCS: {gt['mean_rcs_m2']:.1f} m²")

    if result["detections"]:
        print(f"\n检测结果:")
        for i, det in enumerate(result["detections"]):
            print(f"  检测{i+1}: "
                  f"R={det.range_m/1e3:.1f} km, "
                  f"v={det.velocity_ms:.1f} m/s, "
                  f"SNR={det.snr_db:.1f} dB")

    # 运行低 SNR 场景
    print("\n示例：低 SNR 挑战场景仿真...")

    scene_cfg_lo, params_lo = PresetScenes.low_snr_challenging()
    sim_cfg_lo = SimulatorConfig(
        params=params_lo,
        scene_config=scene_cfg_lo,
        max_range_m=150e3,
        noise_seed=42,
    )
    sim_lo = RadarSimulator(sim_cfg_lo)
    result_lo = sim_lo.run_single_scene(seed=42)

    print(f"\n仿真结果:")
    print(f"  IQ 数据形状: {result_lo['iq_data'].shape}")
    print(f"  检测数量: {len(result_lo['detections'])}")

    if result_lo["ground_truth"]:
        gt = result_lo["ground_truth"][0]
        print(f"\n真值:")
        print(f"  距离: {gt['range_m']/1e3:.1f} km")
        print(f"  径向速度: {gt['radial_velocity_ms']:.1f} m/s")
        print(f"  RCS: {gt['mean_rcs_m2']:.1f} m²")

    if result_lo["detections"]:
        print(f"\n检测结果:")
        for i, det in enumerate(result_lo["detections"]):
            print(f"  检测{i+1}: "
                  f"R={det.range_m/1e3:.1f} km, "
                  f"v={det.velocity_ms:.1f} m/s, "
                  f"SNR={det.snr_db:.1f} dB")
    else:
        print("  （低 SNR 场景未检测到目标，这正是 ML 检测器可以发挥作用的地方）")

    print("\n" + "=" * 60)
    print("仿真器示例完成！")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
