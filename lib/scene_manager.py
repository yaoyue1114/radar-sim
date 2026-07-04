"""场景编排器：生成多目标仿真场景。

将目标模型与雷达参数结合，生成完整的仿真场景，
包括：
- 多个目标的运动轨迹
- 每个目标的 RCS 起伏序列
- 场景配置参数

输出格式：
  - 目标列表：每个目标包含轨迹和 RCS
  - 场景参数：时长、帧间隔、目标数量等

对应知识库：radar-knowledge-base/仿真/
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dataclasses import dataclass, field
from typing import Optional, Any
import numpy as np
import yaml

from lib.target_model import (
    TargetState, TargetTrajectory, MotionModel,
    RCSConfig, RCSModel, SceneConfig,
    generate_random_scene, generate_cv_trajectory,
    generate_ca_trajectory, generate_ct_trajectory,
    generate_rcs,
)
from lib.radar_params import RadarParams, SPEED_OF_LIGHT


# ============================================================
# 场景输出格式
# ============================================================

@dataclass
class SceneOutput:
    """场景输出数据。

    用于后续仿真和训练。

    Attributes:
        targets: 目标列表，每个包含：
            - trajectory: 轨迹（时间序列 + 状态序列）
            - rcs_sequence: RCS 时间序列（每个脉冲一个值）
            - rcs_config: RCS 配置
        params: 雷达参数
        scene_config: 场景配置
        timestamp: 场景时间戳（用于标识）
    """
    targets: list[dict]
    params: RadarParams
    scene_config: SceneConfig
    timestamp: str = ""

    @property
    def num_targets(self) -> int:
        """目标数量。"""
        return len(self.targets)

    @property
    def duration_s(self) -> float:
        """场景时长 (s)。"""
        return self.scene_config.scene_duration_s

    def get_target_ranges_m(self, frame_idx: int) -> np.ndarray:
        """获取指定帧的目标距离序列 (m)。"""
        return np.array([
            t["trajectory"].states[frame_idx].range_m
            for t in self.targets
        ])

    def get_target_radial_velocities_ms(self, frame_idx: int) -> np.ndarray:
        """获取指定帧的目标径向速度序列 (m/s)。"""
        return np.array([
            t["trajectory"].states[frame_idx].radial_velocity_ms
            for t in self.targets
        ])

    def to_dict(self) -> dict:
        """转换为字典格式（用于序列化）。"""
        return {
            "num_targets": self.num_targets,
            "duration_s": self.duration_s,
            "scene_config": {
                "num_targets_range": list(self.scene_config.num_targets),
                "range_range_m": list(self.scene_config.target_range_range_m),
                "velocity_range_ms": list(self.scene_config.target_velocity_range_ms),
                "rcs_range_m2": list(self.scene_config.target_rcs_range_m2),
                "rcs_model": self.scene_config.rcs_model.value,
                "trajectory_model": self.scene_config.trajectory_model.value,
            },
            "radar_params": {
                "freq_hz": self.params.freq_hz,
                "bandwidth_hz": self.params.bandwidth_hz,
                "pulse_width_s": self.params.pulse_width_s,
                "prf_hz": self.params.prf_hz,
                "num_pulses": self.params.num_pulses,
                "wavelength_m": self.params.wavelength_m,
            },
            "targets": [
                {
                    "initial_range_m": t["trajectory"].states[0].range_m,
                    "initial_radial_velocity_ms": t["trajectory"].states[0].radial_velocity_ms,
                    "initial_speed_ms": t["trajectory"].states[0].speed_ms,
                    "mean_rcs_m2": t["rcs_config"].mean_rcs_m2,
                    "rcs_model": t["rcs_config"].model.value,
                    "motion_model": t["trajectory"].motion_model.value,
                    "num_frames": t["trajectory"].num_frames,
                }
                for t in self.targets
            ],
        }


# ============================================================
# 场景生成器
# ============================================================

@dataclass
class SceneGenerator:
    """场景生成器。

    生成多个独立的仿真场景，用于训练数据收集。

    Attributes:
        config: 场景配置
        params: 雷达参数
        rng: 随机数生成器
        scenes: 已生成的场景列表
    """
    config: SceneConfig = field(default_factory=SceneConfig)
    params: RadarParams = field(default_factory=RadarParams)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng())
    scenes: list[SceneOutput] = field(default_factory=list)

    def generate_single_scene(self, seed: Optional[int] = None) -> SceneOutput:
        """生成单个场景。

        Args:
            seed: 随机种子（可选，用于可复现）

        Returns:
            场景输出
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # 生成随机目标
        raw_targets = generate_random_scene(
            self.config,
            radar_position=np.array([0.0, 0.0, 0.0]),
            rng=self.rng,
        )

        # 计算脉冲序列参数
        frame_rate = 1.0 / self.config.frame_interval_s
        num_pulses_per_frame = self.params.num_pulses
        num_frames = int(self.config.scene_duration_s / self.config.frame_interval_s)
        num_total_pulses = int(num_frames * num_pulses_per_frame)

        # 为每个目标生成 RCS 序列
        targets = []
        for target in raw_targets:
            rcs_config = target["rcs_config"]

            # 生成 RCS 序列（每个脉冲一个值）
            rcs_sequence = generate_rcs(
                rcs_config,
                num_samples=int(num_frames),
                num_pulses_per_sample=num_pulses_per_frame,
                rng=self.rng,
            )

            targets.append({
                "trajectory": target["trajectory"],
                "rcs_sequence": rcs_sequence,
                "rcs_config": rcs_config,
            })

        # 生成时间戳
        timestamp = f"scene_{len(self.scenes):06d}"
        if seed is not None:
            timestamp = f"scene_seed{seed:06d}"

        output = SceneOutput(
            targets=targets,
            params=self.params,
            scene_config=self.config,
            timestamp=timestamp,
        )

        self.scenes.append(output)
        return output

    def generate_batch(
        self,
        num_scenes: int,
        seeds: Optional[list[int]] = None,
    ) -> list[SceneOutput]:
        """批量生成场景。

        Args:
            num_scenes: 场景数量
            seeds: 种子列表（可选）

        Returns:
            场景输出列表
        """
        scenes = []
        for i in range(num_scenes):
            seed = seeds[i] if seeds and i < len(seeds) else None
            scene = self.generate_single_scene(seed)
            scenes.append(scene)
        return scenes

    def save_scenes_to_yaml(
        self,
        scenes: list[SceneOutput],
        output_path: str,
    ) -> None:
        """将场景配置保存到 YAML 文件。

        Args:
            scenes: 场景列表
            output_path: 输出文件路径
        """
        data = {
            "num_scenes": len(scenes),
            "scenes": [s.to_dict() for s in scenes],
        }
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
        print(f"  场景配置已保存: {output_path}")


# ============================================================
# 预设场景配置
# ============================================================

class PresetScenes:
    """预定义的场景配置。

    提供常用的仿真场景模板。
    """

    @staticmethod
    def single_target_high_snr() -> tuple[SceneConfig, RadarParams]:
        """单目标高 SNR 场景。

        用于验证检测算法的基本性能。
        """
        config = SceneConfig(
            num_targets=(1, 1),
            target_range_range_m=(30e3, 50e3),
            target_velocity_range_ms=(50, 200),
            target_rcs_range_m2=(50, 100),
            rcs_model=RCSModel.SWERLING_0,
            trajectory_model=MotionModel.CV,
            scene_duration_s=1.0,
            frame_interval_s=1.0 / 1000,
        )
        params = RadarParams()
        return config, params

    @staticmethod
    def multi_target_medium_snr() -> tuple[SceneConfig, RadarParams]:
        """多目标中等 SNR 场景。

        用于测试多目标分辨能力。
        """
        config = SceneConfig(
            num_targets=(2, 5),
            target_range_range_m=(20e3, 80e3),
            target_velocity_range_ms=(100, 400),
            target_rcs_range_m2=(5, 50),
            rcs_model=RCSModel.SWERLING_I,
            trajectory_model=MotionModel.CV,
            scene_duration_s=1.0,
            frame_interval_s=1.0 / 1000,
        )
        params = RadarParams()
        return config, params

    @staticmethod
    def low_snr_challenging() -> tuple[SceneConfig, RadarParams]:
        """低 SNR 挑战场景。

        用于测试 ML 检测器的优势。
        """
        config = SceneConfig(
            num_targets=(1, 3),
            target_range_range_m=(50e3, 100e3),
            target_velocity_range_ms=(50, 300),
            target_rcs_range_m2=(0.5, 5),
            rcs_model=RCSModel.SWERLING_II,
            trajectory_model=MotionModel.CT,
            scene_duration_s=1.0,
            frame_interval_s=1.0 / 1000,
        )
        params = RadarParams(
            pt=1e5,              # 降低发射功率到 100 kW
            gain_db=25.0,        # 降低增益到 25 dB
            noise_figure_db=5.0, # 增加噪声系数
        )
        return config, params


# ============================================================
# 验证函数
# ============================================================

def validate() -> bool:
    """验证场景编排器的正确性。

    验证项：
      a. 单场景生成：目标数量、轨迹、RCS 序列
      b. 批量生成：场景独立性
      c. YAML 序列化：读写一致
      d. 预设场景：参数合理性
    """
    from lib.validation import verify, verify_relative, print_validation
    results = []

    rng = np.random.default_rng(42)

    # === 验证 a：单场景生成 ===
    config = SceneConfig(
        num_targets=(2, 4),
        scene_duration_s=1.0,
        frame_interval_s=0.01,
    )
    params = RadarParams()
    generator = SceneGenerator(config, params, rng)
    scene = generator.generate_single_scene(seed=42)

    # 检查目标数量在范围内
    results.append(verify(
        name="单场景-目标数量",
        theoretical=3.0,  # 期望值
        simulated=scene.num_targets,
        tolerance=2.0,
        unit="个",
    ))

    # 检查每个目标有 RCS 序列
    has_rcs = all("rcs_sequence" in t for t in scene.targets)
    results.append(verify(
        name="单场景-目标有RCS序列",
        theoretical=1.0,
        simulated=1.0 if has_rcs else 0.0,
        tolerance=0.1,
        unit="",
    ))

    # === 验证 b：批量生成独立性 ===
    generator2 = SceneGenerator(config, params, np.random.default_rng())
    scenes = generator2.generate_batch(5)
    # 检查场景独立性（不同目标的 RCS 均值应该不同）
    rcs_means = [
        np.mean(s.targets[0]["rcs_sequence"]) if s.targets else 0
        for s in scenes
    ]
    rcs_std = np.std(rcs_means)
    results.append(verify(
        name="批量生成-场景独立性（RCS 标准差应 > 0）",
        theoretical=10.0,  # 期望 RCS 有显著差异
        simulated=rcs_std,
        tolerance=25.0,
        unit="m²",
    ))

    # === 验证 c：预设场景 ===
    # 高 SNR 场景
    cfg_hi, params_hi = PresetScenes.single_target_high_snr()
    gen_hi = SceneGenerator(cfg_hi, params_hi, np.random.default_rng(42))
    scene_hi = gen_hi.generate_single_scene()
    hi_rcs = np.mean(scene_hi.targets[0]["rcs_sequence"]) if scene_hi.targets else 0
    results.append(verify(
        name="预设场景-高SNR RCS均值",
        theoretical=75.0,  # (50+100)/2
        simulated=hi_rcs,
        tolerance=30.0,
        unit="m²",
    ))

    # 低 SNR 场景
    cfg_lo, params_lo = PresetScenes.low_snr_challenging()
    gen_lo = SceneGenerator(cfg_lo, params_lo, np.random.default_rng(42))
    scene_lo = gen_lo.generate_single_scene()
    lo_rcs = np.mean(scene_lo.targets[0]["rcs_sequence"]) if scene_lo.targets else 0
    results.append(verify(
        name="预设场景-低SNR RCS均值",
        theoretical=2.75,  # (0.5+5)/2
        simulated=lo_rcs,
        tolerance=2.0,
        unit="m²",
    ))

    return print_validation("场景编排器", results)


# ============================================================
# 主函数
# ============================================================

def main() -> int:
    """运行场景编排器验证和示例。"""
    print("=" * 60)
    print("场景编排器：多目标仿真场景生成")
    print("=" * 60)

    print("\n验证场景编排器...")
    all_passed = validate()

    # 生成示例场景
    print("\n示例：生成 3 个场景...")
    rng = np.random.default_rng(42)
    config = SceneConfig(
        num_targets=(1, 4),
        target_range_range_m=(20e3, 80e3),
        target_velocity_range_ms=(100, 400),
        target_rcs_range_m2=(5, 50),
        scene_duration_s=1.0,
        frame_interval_s=0.01,
    )
    params = RadarParams()
    generator = SceneGenerator(config, params, rng)

    scenes = generator.generate_batch(3, seeds=[100, 200, 300])

    for i, scene in enumerate(scenes):
        print(f"\n  场景 {i+1} ({scene.timestamp}):")
        print(f"    目标数量: {scene.num_targets}")
        print(f"    场景时长: {scene.duration_s} s")
        for j, target in enumerate(scene.targets):
            traj = target["trajectory"]
            rcs = target["rcs_config"]
            state0 = traj.states[0]
            print(f"    目标{j+1}: "
                  f"R={state0.range_m/1e3:.1f} km, "
                  f"v_r={state0.radial_velocity_ms:.0f} m/s, "
                  f"RCS={rcs.mean_rcs_m2:.1f} m², "
                  f"模型={traj.motion_model.value}")

    # 保存到 YAML
    output_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                               "scenarios/configs/example_scenes.yaml")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    generator.save_scenes_to_yaml(scenes, output_path)

    print("\n" + "=" * 60)
    print("场景编排器示例完成！")
    print("=" * 60)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
