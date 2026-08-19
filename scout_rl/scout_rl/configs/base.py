from dataclasses import dataclass, field
import jax.numpy as jp
from scout_rl.rewards import DEFAULT_WEIGHTS


@dataclass
class LocomotionConfig:
    # simulation
    physics_dt: float = 0.002  # 500 Hz
    control_dt: float = 0.02  # 50 Hz
    episode_steps: int = 1000  # steps per episode

    # MJX warp allocation (per env)
    naconmax_per_env: int = 16
    njmax: int = 32

    # standing pose
    stand_height: float = 0.20
    stand_pose = jp.array(
        [
            0.15192765,
            0.7552236,
            -1.5104472,
            -0.15192765,
            0.7552236,
            -1.5104472,
            0.15192765,
            0.7552236,
            -1.5104472,
            -0.15192765,
            0.7552236,
            -1.5104472,
        ]
    )

    # action
    action_scale: float = 0.3  # policy output scaled before adding to stand pose

    # controller
    kp: float = 40.0  # position gain, applied to actuators in ScoutEnv
    kd: float = 0.5  # velocity damping, applied to actuators (position-actuator kv)

    # commands
    vx_range: tuple = (-0.5, 1.0)  # forward velocity m/s
    vy_range: tuple = (-0.3, 0.3)  # lateral velocity m/s
    wz_range: tuple = (-0.5, 0.5)  # yaw rate rad/s
    cmd_resample_every: int = 500  # control steps between command resamples (10 s)

    # contact
    contact_threshold: float = 1.0  # N, minimum force to count as contact

    # termination
    min_base_height: float = 0.075  # fall detection
    max_base_tilt: float = 0.7  # rad, ~40 degrees

    # gait
    gait_freq: float = 1.5  # Hz
    max_foot_height: float = 0.08  # m, target swing height

    reward_weights: dict = field(default_factory=lambda: DEFAULT_WEIGHTS.copy())

    @property
    def n_substeps(self) -> int:
        return int(self.control_dt / self.physics_dt)
