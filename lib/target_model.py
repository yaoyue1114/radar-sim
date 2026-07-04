"""目标模型：运动轨迹与 RCS 起伏。

提供目标运动模型和雷达截面积（RCS）起伏模型，
用于雷达仿真中的目标生成。

运动模型：
  - 匀速直线运动（CV）
  - 匀加速直线运动（CA）
  - 协调转弯运动（CT）

RCS 模型：
  - Swerling 0：非起伏目标（固定 RCS）
  - Swerling I：慢起伏，Rayleigh 分布（单脉冲相关，多脉冲不相关）
  - Swerling II：快起伏，Rayleigh 分布（脉冲间不相关）
  - Swerling III：慢起伏，chi-square 4 自由度（单脉冲相关）
  - Swerling IV：快起伏，chi-square 4 自由度（脉冲间不相关）

对应知识库：radar-knowledge-base/目标特性/
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from dataclasses import dataclass
from enum import Enum
from typing import Optional
import numpy as np
from lib.radar_params import SPEED_OF_LIGHT


# ============================================================
# 目标运动模型
# ============================================================

class MotionModel(str, Enum):
    """目标运动模型类型。"""
    CV = "constant_velocity"       # 匀速直线
    CA = "constant_acceleration"   # 匀加速直线
    CT = "coordinated_turn"        # 协调转弯


@dataclass
class TargetState:
    """目标状态向量。

    在 2D 平面中，状态为 [x, y, vx, vy]。
    在 3D 空间中，状态为 [x, y, z, vx, vy, vz]。

    Attributes:
        x, y, z:  位置 (m)
        vx, vy, vz: 速度 (m/s)
    """
    x: float
    y: float
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0

    @property
    def position(self) -> np.ndarray:
        """位置向量 [x, y, z] (m)。"""
        return np.array([self.x, self.y, self.z])

    @property
    def velocity(self) -> np.ndarray:
        """速度向量 [vx, vy, vz] (m/s)。"""
        return np.array([self.vx, self.vy, self.vz])

    @property
    def range_m(self) -> float:
        """到原点的距离 (m)。"""
        return np.linalg.norm(self.position)

    @property
    def speed_ms(self) -> float:
        """速度大小 (m/s)。"""
        return np.linalg.norm(self.velocity)

    @property
    def radial_velocity_ms(self) -> float:
        """径向速度（远离原点为正）(m/s)。

        如果雷达位于原点，这就是目标相对于雷达的径向速度。
        """
        r = self.range_m
        if r < 1e-6:
            return 0.0
        return np.dot(self.position, self.velocity) / r


@dataclass
class TargetTrajectory:
    """目标轨迹。

    存储目标在多个时间点的状态。

    Attributes:
        time_s: 时间序列 (s)
        states: 状态序列
        motion_model: 运动模型类型
    """
    time_s: np.ndarray
    states: list[TargetState]
    motion_model: MotionModel

    @property
    def num_frames(self) -> int:
        """帧数（时间点数）。"""
        return len(self.time_s)

    @property
    def duration_s(self) -> float:
        """轨迹总时长 (s)。"""
        return self.time_s[-1] - self.time_s[0]

    def radial_velocity_ms(self) -> np.ndarray:
        """径向速度序列 (m/s)。"""
        return np.array([s.radial_velocity_ms for s in self.states])

    def range_m(self) -> np.ndarray:
        """距离序列 (m)。"""
        return np.array([s.range_m for s in self.states])

    def position_m(self) -> np.ndarray:
        """位置序列 (N, 3) (m)。"""
        return np.array([[s.x, s.y, s.z] for s in self.states])


def generate_cv_trajectory(
    initial_state: TargetState,
    t_start_s: float = 0.0,
    t_end_s: float = 10.0,
    num_frames: int = 100,
) -> TargetTrajectory:
    """生成匀速直线运动轨迹。

    目标以恒定速度沿直线运动。

    Args:
        initial_state: 初始状态（位置 + 速度）
        t_start_s: 起始时间 (s)
        t_end_s: 结束时间 (s)
        num_frames: 轨迹点数

    Returns:
        目标轨迹
    """
    time_s = np.linspace(t_start_s, t_end_s, num_frames)
    states = []

    for t in time_s:
        dt = t - t_start_s
        x = initial_state.x + initial_state.vx * dt
        y = initial_state.y + initial_state.vy * dt
        z = initial_state.z + initial_state.vz * dt
        states.append(TargetState(x, y, z,
                                  initial_state.vx,
                                  initial_state.vy,
                                  initial_state.vz))

    return TargetTrajectory(time_s, states, MotionModel.CV)


def generate_ca_trajectory(
    initial_state: TargetState,
    acceleration: np.ndarray,  # [ax, ay, az] (m/s²)
    t_start_s: float = 0.0,
    t_end_s: float = 10.0,
    num_frames: int = 100,
) -> TargetTrajectory:
    """生成匀加速直线运动轨迹。

    目标以恒定加速度运动。

    Args:
        initial_state: 初始状态
        acceleration: 加速度向量 [ax, ay, az] (m/s²)
        t_start_s: 起始时间 (s)
        t_end_s: 结束时间 (s)
        num_frames: 轨迹点数

    Returns:
        目标轨迹
    """
    time_s = np.linspace(t_start_s, t_end_s, num_frames)
    states = []

    for t in time_s:
        dt = t - t_start_s
        x = initial_state.x + initial_state.vx * dt + 0.5 * acceleration[0] * dt**2
        y = initial_state.y + initial_state.vy * dt + 0.5 * acceleration[1] * dt**2
        z = initial_state.z + initial_state.vz * dt + 0.5 * acceleration[2] * dt**2
        vx = initial_state.vx + acceleration[0] * dt
        vy = initial_state.vy + acceleration[1] * dt
        vz = initial_state.vz + acceleration[2] * dt
        states.append(TargetState(x, y, z, vx, vy, vz))

    return TargetTrajectory(time_s, states, MotionModel.CA)


def generate_ct_trajectory(
    initial_state: TargetState,
    turn_rate_rad_s: float,
    t_start_s: float = 0.0,
    t_end_s: float = 10.0,
    num_frames: int = 100,
    turn_direction: int = 1,
) -> TargetTrajectory:
    """生成协调转弯运动轨迹。

    目标在水平面内以恒定转弯速率运动。
    协调转弯意味着转弯时不改变高度（z 不变）。

    Args:
        initial_state: 初始状态
        turn_rate_rad_s: 转弯速率 (rad/s)，正值左转，负值右转
        t_start_s: 起始时间 (s)
        t_end_s: 结束时间 (s)
        num_frames: 轨迹点数
        turn_direction: 转弯方向，1 为左转，-1 为右转

    Returns:
        目标轨迹
    """
    omega = turn_rate_rad_s * turn_direction
    time_s = np.linspace(t_start_s, t_end_s, num_frames)
    states = []

    # 初始速度大小
    v0 = np.sqrt(initial_state.vx**2 + initial_state.vy**2)

    # 初始航向角
    if v0 > 1e-6:
        theta0 = np.arctan2(initial_state.vy, initial_state.vx)
    else:
        theta0 = 0.0

    # 转弯半径
    if abs(omega) > 1e-6:
        R = v0 / abs(omega)
    else:
        R = float('inf')

    # 转弯中心
    cx = initial_state.x - R * np.sin(theta0) * np.sign(omega) if R < float('inf') else 0
    cy = initial_state.y + R * np.cos(theta0) * np.sign(omega) if R < float('inf') else 0

    for t in time_s:
        dt = t - t_start_s
        if R < float('inf') and abs(omega) > 1e-6:
            # 圆周运动
            theta = theta0 + omega * dt
            x = cx + R * np.sin(theta) * np.sign(omega)
            y = cy - R * np.cos(theta) * np.sign(omega)
            vx = v0 * np.cos(theta)
            vy = v0 * np.sin(theta)
        else:
            # 退化为匀速直线
            x = initial_state.x + initial_state.vx * dt
            y = initial_state.y + initial_state.vy * dt
            vx = initial_state.vx
            vy = initial_state.vy

        states.append(TargetState(x, y, initial_state.z, vx, vy, initial_state.vz))

    return TargetTrajectory(time_s, states, MotionModel.CT)


# ============================================================
# 目标 RCS 模型
# ============================================================

class RCSModel(str, Enum):
    """RCS 起伏模型类型。"""
    SWERLING_0 = "swerling_0"   # 非起伏（固定）
    SWERLING_I = "swerling_1"   # 慢起伏，Rayleigh 分布
    SWERLING_II = "swerling_2"  # 快起伏，Rayleigh 分布
    SWERLING_III = "swerling_3" # 慢起伏，chi-square 4 自由度
    SWERLING_IV = "swerling_4"  # 快起伏，chi-square 4 自由度
    EXTENDED = "extended"       # 扩展目标（多个散射点）


@dataclass
class RCSConfig:
    """RCS 模型配置。

    Attributes:
        model: RCS 起伏模型类型
        mean_rcs_m2: 平均 RCS (m²)
        correlation_type: 相关类型，"pulse" 表示脉冲间相关，"scan" 表示扫描间相关
    """
    model: RCSModel = RCSModel.SWERLING_0
    mean_rcs_m2: float = 10.0
    correlation_type: str = "pulse"  # "pulse" 或 "scan"


def generate_rcs(
    config: RCSConfig,
    num_samples: int,
    num_pulses_per_sample: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """生成 RCS 序列。

    根据选择的起伏模型生成 RCS 时间序列。

    Swerling 模型的概率密度函数：
      Swerling I/II: p(σ) = (1/σ_avg) * exp(-σ/σ_avg), σ ≥ 0
      Swerling III/IV: p(σ) = (4/σ_avg)² * σ * exp(-4σ/σ_avg), σ ≥ 0

    Args:
        config: RCS 配置
        num_samples: 采样数（扫描数/批次）
        num_pulses_per_sample: 每个采样内的脉冲数（用于区分快/慢起伏）
        rng: 随机数生成器（用于可复现）

    Returns:
        RCS 序列，形状 (num_samples * num_pulses_per_sample,)
    """
    if rng is None:
        rng = np.random.default_rng()

    rcs = np.zeros(num_samples * num_pulses_per_sample)

    if config.model == RCSModel.SWERLING_0:
        # 非起伏：固定 RCS
        rcs[:] = config.mean_rcs_m2

    elif config.model in (RCSModel.SWERLING_I, RCSModel.SWERLING_III):
        # 慢起伏：每个采样生成一个 RCS 值，该采样内所有脉冲共用
        for i in range(num_samples):
            rcs_val = _swerling_sample(config, rng)
            rcs[i * num_pulses_per_sample:(i + 1) * num_pulses_per_sample] = rcs_val

    elif config.model in (RCSModel.SWERLING_II, RCSModel.SWERLING_IV):
        # 快起伏：每个脉冲独立生成 RCS 值
        for i in range(num_samples * num_pulses_per_sample):
            rcs[i] = _swerling_sample(config, rng)

    else:
        raise ValueError(f"不支持的 RCS 模型: {config.model}")

    return rcs


def _swerling_sample(
    config: RCSConfig,
    rng: np.random.Generator,
) -> float:
    """生成单个 Swerling RCS 采样值。

    Args:
        config: RCS 配置
        rng: 随机数生成器

    Returns:
        RCS 值 (m²)
    """
    if config.model == RCSModel.SWERLING_0:
        return config.mean_rcs_m2

    elif config.model in (RCSModel.SWERLING_I, RCSModel.SWERLING_II):
        # Rayleigh 分布（2 个散射点）
        # RCS 服从指数分布，均值为 mean_rcs
        return rng.exponential(config.mean_rcs_m2)

    elif config.model in (RCSModel.SWERLING_III, RCSModel.SWERLING_IV):
        # chi-square 4 自由度分布（4 个散射点）
        # 生成 4 个独立的高斯散射点幅度
        scatterers = rng.standard_normal(4) ** 2
        rcs = config.mean_rcs_m2 * np.sum(scatterers) / 4
        return float(rcs)

    return config.mean_rcs_m2


def generate_extended_target_rcs(
    config: RCSConfig,
    num_scatterers: int = 5,
    num_samples: int = 1,
    num_pulses_per_sample: int = 1,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """生成扩展目标的 RCS 序列。

    扩展目标由多个散射点组成，每个散射点独立起伏。
    总 RCS 是各散射点 RCS 之和。

    Args:
        config: RCS 配置（mean_rcs 为总 RCS 均值）
        num_scatterers: 散射点数量
        num_samples: 采样数
        num_pulses_per_sample: 每个采样的脉冲数
        rng: 随机数生成器

    Returns:
        RCS 序列
    """
    if rng is None:
        rng = np.random.default_rng()

    # 每个散射点的平均 RCS
    mean_per_scatterer = config.mean_rcs_m2 / num_scatterers
    scatterer_config = RCSConfig(
        model=RCSModel.SWERLING_II,
        mean_rcs_m2=mean_per_scatterer
    )

    # 生成每个散射点的 RCS 序列
    total_length = num_samples * num_pulses_per_sample
    rcs_total = np.zeros(total_length)

    for _ in range(num_scatterers):
        rcs_scatterer = generate_rcs(scatterer_config, num_samples, num_pulses_per_sample, rng)
        rcs_total += rcs_scatterer

    return rcs_total


# ============================================================
# 场景生成工具
# ============================================================

@dataclass
class SceneConfig:
    """场景配置。

    Attributes:
        num_targets: 目标数量
        target_range_range_m: 目标距离范围 [min, max] (m)
        target_velocity_range_ms: 目标速度范围 [min, max] (m/s)
        target_rcs_range_m2: 目标 RCS 范围 [min, max] (m²)
        rcs_model: RCS 起伏模型
        trajectory_model: 轨迹模型
        scene_duration_s: 场景时长 (s)
        frame_interval_s: 帧间隔 (s)
    """
    num_targets: tuple[int, int] = (1, 3)
    target_range_range_m: tuple[float, float] = (10e3, 100e3)
    target_velocity_range_ms: tuple[float, float] = (50, 500)
    target_rcs_range_m2: tuple[float, float] = (1.0, 100.0)
    rcs_model: RCSModel = RCSModel.SWERLING_I
    trajectory_model: MotionModel = MotionModel.CV
    scene_duration_s: float = 10.0
    frame_interval_s: float = 0.1


def generate_random_scene(
    config: SceneConfig,
    radar_position: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> list[dict]:
    """生成随机目标场景。

    生成多个随机目标，每个目标具有随机位置、速度和 RCS。

    Args:
        config: 场景配置
        radar_position: 雷达位置 (m)，默认 [0, 0, 0]
        rng: 随机数生成器

    Returns:
        目标列表，每个元素包含：
          - trajectory: TargetTrajectory
          - rcs_config: RCSConfig
          - initial_state: TargetState
    """
    if rng is None:
        rng = np.random.default_rng()
    if radar_position is None:
        radar_position = np.array([0.0, 0.0, 0.0])

    num_targets = rng.integers(config.num_targets[0], config.num_targets[1] + 1)
    targets = []

    for _ in range(num_targets):
        # 随机目标距离
        range_m = rng.uniform(config.target_range_range_m[0], config.target_range_range_m[1])

        # 随机目标方位角和俯仰角
        azimuth_rad = rng.uniform(-np.pi, np.pi)
        elevation_rad = rng.uniform(-np.pi/4, np.pi/4)

        # 计算位置
        x = range_m * np.cos(elevation_rad) * np.cos(azimuth_rad)
        y = range_m * np.cos(elevation_rad) * np.sin(azimuth_rad)
        z = range_m * np.sin(elevation_rad)

        # 随机速度大小和方向
        speed_ms = rng.uniform(config.target_velocity_range_ms[0], config.target_velocity_range_ms[1])
        heading_rad = rng.uniform(-np.pi, np.pi)
        vx = speed_ms * np.cos(heading_rad)
        vy = speed_ms * np.sin(heading_rad)
        vz = rng.uniform(-speed_ms * 0.3, speed_ms * 0.3)  # 垂直速度较小

        # 随机 RCS
        mean_rcs = rng.uniform(config.target_rcs_range_m2[0], config.target_rcs_range_m2[1])

        initial_state = TargetState(x, y, z, vx, vy, vz)

        # 生成轨迹
        num_frames = int(config.scene_duration_s / config.frame_interval_s) + 1
        if config.trajectory_model == MotionModel.CV:
            trajectory = generate_cv_trajectory(
                initial_state, 0, config.scene_duration_s, num_frames
            )
        elif config.trajectory_model == MotionModel.CA:
            acc = rng.uniform(-5, 5, 3)
            trajectory = generate_ca_trajectory(
                initial_state, acc, 0, config.scene_duration_s, num_frames
            )
        else:
            turn_rate = rng.uniform(-0.05, 0.05)
            trajectory = generate_ct_trajectory(
                initial_state, turn_rate, 0, config.scene_duration_s, num_frames
            )

        rcs_config = RCSConfig(model=config.rcs_model, mean_rcs_m2=mean_rcs)

        targets.append({
            "trajectory": trajectory,
            "rcs_config": rcs_config,
            "initial_state": initial_state,
        })

    return targets


# ============================================================
# 验证函数
# ============================================================

def validate() -> bool:
    """验证目标模型的正确性。

    验证项：
      a. 匀速轨迹：位置和速度关系正确
      b. 匀加速轨迹：位置 = x0 + v0*t + 0.5*a*t²
      c. RCS 均值：生成的 RCS 序列均值接近配置值
      d. Swerling I/II：RCS 分布符合指数分布
      e. 径向速度：计算正确
    """
    from lib.validation import verify, verify_relative, print_validation
    results = []

    rng = np.random.default_rng(42)

    # === 验证 a：匀速轨迹 ===
    initial = TargetState(1000, 0, 0, 50, 30, 0)
    traj = generate_cv_trajectory(initial, 0, 10, 101)
    # 检查末位置
    expected_x = initial.x + initial.vx * 10
    expected_y = initial.y + initial.vy * 10
    results.append(verify(
        name="匀速轨迹-末位置 X",
        theoretical=expected_x,
        simulated=traj.states[-1].x,
        tolerance=1.0,
        unit="m",
    ))
    results.append(verify(
        name="匀速轨迹-末位置 Y",
        theoretical=expected_y,
        simulated=traj.states[-1].y,
        tolerance=1.0,
        unit="m",
    ))
    # 检查速度不变
    results.append(verify(
        name="匀速轨迹-速度不变",
        theoretical=initial.vx,
        simulated=traj.states[-1].vx,
        tolerance=0.01,
        unit="m/s",
    ))

    # === 验证 b：匀加速轨迹 ===
    initial2 = TargetState(0, 0, 0, 0, 0, 0)
    acc = np.array([10, 0, 0])
    traj2 = generate_ca_trajectory(initial2, acc, 0, 10, 101)
    expected_x2 = 0.5 * acc[0] * 10**2
    results.append(verify(
        name="匀加速轨迹-末位置",
        theoretical=expected_x2,
        simulated=traj2.states[-1].x,
        tolerance=1.0,
        unit="m",
    ))
    expected_vx2 = acc[0] * 10
    results.append(verify(
        name="匀加速轨迹-末速度",
        theoretical=expected_vx2,
        simulated=traj2.states[-1].vx,
        tolerance=0.1,
        unit="m/s",
    ))

    # === 验证 c：RCS 均值 ===
    rcs_config = RCSConfig(model=RCSModel.SWERLING_II, mean_rcs_m2=10.0)
    rcs_values = generate_rcs(rcs_config, 10000, 1, rng)
    results.append(verify(
        name="RCS 均值（Swerling II）",
        theoretical=10.0,
        simulated=float(np.mean(rcs_values)),
        tolerance=0.5,
        unit="m²",
    ))

    # === 验证 d：Swerling I/II 分布（指数分布） ===
    # 指数分布的方差 = 均值²
    expected_var = 10.0**2
    results.append(verify(
        name="RCS 方差（指数分布应为均值²）",
        theoretical=expected_var,
        simulated=float(np.var(rcs_values)),
        tolerance=20.0,
        unit="m⁴",
    ))

    # === 验证 e：径向速度 ===
    # 目标沿 X 轴远离原点运动
    initial3 = TargetState(1000, 0, 0, 100, 0, 0)
    results.append(verify(
        name="径向速度（沿 X 轴远离）",
        theoretical=100.0,
        simulated=initial3.radial_velocity_ms,
        tolerance=0.1,
        unit="m/s",
    ))

    # 目标沿 Y 轴运动（垂直于径向），径向速度应为 0
    initial4 = TargetState(1000, 0, 0, 0, 100, 0)
    results.append(verify(
        name="径向速度（垂直运动）",
        theoretical=0.0,
        simulated=initial4.radial_velocity_ms,
        tolerance=0.1,
        unit="m/s",
    ))

    # === 验证 f：随机场景 ===
    scene_config = SceneConfig(
        num_targets=(2, 5),
        scene_duration_s=10.0,
        frame_interval_s=0.1,
    )
    scene = generate_random_scene(scene_config, rng=rng)
    results.append(verify(
        name="场景目标数量范围",
        theoretical=3.5,  # 期望值 (2+5)/2
        simulated=len(scene),
        tolerance=3.0,
        unit="个",
    ))

    return print_validation("目标模型", results)


# ============================================================
# 主函数
# ============================================================

def main() -> int:
    """运行目标模型验证。"""
    print("=" * 60)
    print("目标模型：运动轨迹与 RCS 起伏")
    print("=" * 60)

    print("\n验证目标模型...")
    all_passed = validate()

    # 生成一个示例轨迹并打印
    print("\n示例轨迹（匀速直线）:")
    initial = TargetState(50e3, 0, 5e3, -100, 50, -10)
    traj = generate_cv_trajectory(initial, 0, 10, 11)
    print(f"  初始位置: ({traj.states[0].x/1e3:.1f}, {traj.states[0].y/1e3:.1f}, {traj.states[0].z/1e3:.1f}) km")
    print(f"  初始速度: ({traj.states[0].vx}, {traj.states[0].vy}, {traj.states[0].vz}) m/s")
    print(f"  末位置: ({traj.states[-1].x/1e3:.1f}, {traj.states[-1].y/1e3:.1f}, {traj.states[-1].z/1e3:.1f}) km")
    print(f"  初始径向速度: {initial.radial_velocity_ms:.1f} m/s")

    # 生成随机场景
    print("\n示例随机场景:")
    rng = np.random.default_rng(42)
    scene_config = SceneConfig(
        num_targets=(1, 4),
        target_range_range_m=(20e3, 80e3),
        target_velocity_range_ms=(100, 300),
        target_rcs_range_m2=(5, 50),
    )
    scene = generate_random_scene(scene_config, rng=rng)
    for i, target in enumerate(scene):
        state = target["initial_state"]
        rcs = target["rcs_config"]
        print(f"  目标{i+1}: "
              f"R={state.range_m/1e3:.1f} km, "
              f"v={state.speed_ms:.0f} m/s, "
              f"RCS={rcs.mean_rcs_m2:.1f} m², "
              f"模型={target['trajectory'].motion_model.value}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
