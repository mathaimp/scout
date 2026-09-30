from dataclasses import dataclass, field
from typing import ClassVar, Tuple

import jax
import jax.numpy as jp
from scout_rl.rewards import DEFAULT_WEIGHTS


@dataclass(frozen=True)
class ServoConfig:
    """REES52 DS3235MG (35 kg·cm, 270°) metal-gear digital position servo.

    PWM-in only — the real servo reports nothing back, which is why the
    observation vector carries no joint state. Datasheet values at three
    bus voltages; other voltages interpolate linearly:

        5.0 V: 2.84 N·m stall, 8.06 rad/s no-load (0.13 s/60°)
        6.0 V: 3.14 N·m stall, 8.73 rad/s no-load (0.12 s/60°)
        7.4 V: 3.43 N·m stall, 9.52 rad/s no-load (0.11 s/60°)

    tau_stall / omega_noload ≈ 0.36 N·m·s/rad at every voltage — the
    linear DC-motor model holds, so the back-EMF speed limit is modeled
    as joint damping = tau/omega: with actuator torque clamped at stall,
    the terminal joint speed is exactly no_load_speed.
    """

    voltage: float = 7.4
    kp: float = 40.0  # internal P gain of the servo's controller

    _CURVE: ClassVar[Tuple[Tuple[float, float, float], ...]] = (
        (5.0, 2.84, 8.06),
        (6.0, 3.14, 8.73),
        (7.4, 3.43, 9.52),
    )

    @staticmethod
    def _interp1(voltage, xs, ys):
        """3-point piecewise-linear interp, jax-traceable."""
        voltage = jp.clip(voltage, xs[0], xs[-1])
        upper = ys[1] + (voltage - xs[1]) / (xs[2] - xs[1]) * (ys[2] - ys[1])
        lower = ys[0] + (voltage - xs[0]) / (xs[1] - xs[0]) * (ys[1] - ys[0])
        return jp.where(voltage >= xs[1], upper, lower)

    def stall_torque_at(self, voltage) -> jax.Array:
        vs, taus, _ = zip(*self._CURVE)
        return self._interp1(voltage, vs, taus)

    def no_load_speed_at(self, voltage) -> jax.Array:
        vs, _, omegas = zip(*self._CURVE)
        return self._interp1(voltage, vs, omegas)

    @property
    def stall_torque(self) -> float:
        return float(self.stall_torque_at(self.voltage))

    @property
    def no_load_speed(self) -> float:
        return float(self.no_load_speed_at(self.voltage))

    @property
    def emf_damping(self) -> float:
        return self.stall_torque / self.no_load_speed


@dataclass
class DomainRandConfig:
    """Per-episode domain randomization ranges (robot + friction).

    Sources: mujoco_playground go1 randomize.py, walk-these-ways
    domain_rand, and the DS3235MG datasheet (voltage -> torque/speed
    mapping is physical, not arbitrary).
    """

    floor_friction_range: tuple = (0.5, 1.25)  # sliding friction (set)
    mass_scale_range: tuple = (0.9, 1.1)  # all link masses (multiply)
    base_mass_delta_range: tuple = (-0.3, 0.3)  # kg, base payload offset
    com_shift_range: float = 0.015  # m, per-axis base COM jitter
    frictionloss_scale_range: tuple = (0.6, 1.6)  # gear drag (multiply)
    voltage_range: tuple = (5.0, 7.4)  # servo bus voltage
    kp_factor_range: tuple = (0.8, 1.2)  # servo P gain unit variance
    delay_two_step_prob: float = 0.3  # P(20 ms delay) vs 10 ms


@dataclass
class LocomotionConfig:
    # simulation
    physics_dt: float = 0.002  # 500 Hz
    control_dt: float = 0.01  # 100 Hz policy (RPi5 + ESP32 servo PWM)
    episode_steps: int = 1000  # steps per episode (10 s)

    # MJX warp allocation (per env)
    naconmax_per_env: int = 16
    njmax: int = 96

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

    # actuation
    servo: ServoConfig = field(default_factory=ServoConfig)
    action_delay_steps: int = 1  # nominal transport latency (10 ms)

    # domain randomization (per-episode, robot + friction)
    randomize: bool = True
    domain_rand: DomainRandConfig = field(default_factory=DomainRandConfig)

    # observation noise (IMU-class sensors)
    gyro_noise: float = 0.02  # rad/s, gaussian std
    gravity_noise: float = 0.03  # unit gravity-vector component std

    # commands
    vx_range: tuple = (-0.5, 1.0)  # forward velocity m/s
    vy_range: tuple = (-0.3, 0.3)  # lateral velocity m/s
    wz_range: tuple = (-0.5, 0.5)  # yaw rate rad/s
    zero_cmd_prob: float = 0.1  # prob a sampled command is all-zero (stand)
    cmd_resample_every: int = 500  # control steps between resamples (5 s)
    height_range: tuple = (-0.04, 0.03)  # m, commanded body-height offset
    nominal_height: float = 0.165  # m, authored-pose settle height
    attitude_range: tuple = (-0.15, 0.15)  # rad, commanded roll/pitch

    # gait-side command ramp (raw command stays in the obs; the ramp
    # removes resample transients and starts episodes from stand)
    cmd_ramp_vel: float = 1.0  # m/s^2
    cmd_ramp_wz: float = 2.0  # rad/s^2
    cmd_ramp_dh: float = 0.1  # m/s
    cmd_ramp_att: float = 0.5  # rad/s, roll/pitch command ramp

    # heading-hold PI gains — DEPLOYMENT TWIN: the identical formula and
    # gains must run on the Pi (yaw_est from the BNO085 game rotation
    # vector): wz_gait = clip(wz_cmd - kp*err - ki*integ, wz_lim);
    # integ = clip(integ + err*dt, +-i_limit). The integrator absorbs
    # any CONSTANT yaw bias (platform asymmetry, servo zeroing).
    yaw_hold_kp: float = 0.5  # loop gains kept low on purpose: through
    yaw_hold_ki: float = 1.0  # the compliant walking plant the heading
    yaw_hold_kd: float = 0.3  # loop limit-cycles at higher gains; the
    # D-term (gyro_z - wz_cmd, deployable via the BNO085 gyro) damps
    # the open-loop yaw hunting of the trot
    yaw_hold_d_alpha: float = 0.9  # D-term EMA (tau ~0.1 s): filters
    # stride-frequency gyro content, passes the slow yaw wander
    yaw_hold_i_limit: float = 0.3

    # contact
    contact_threshold: float = 1.0  # N, minimum force to count as contact

    # termination
    min_base_height: float = 0.075  # fall detection
    max_base_tilt: float = 0.7  # rad, ~40 degrees

    # curriculum: tracking-kernel schedule over the first curriculum_steps
    # global env steps (sigma_start -> sigma_end)
    curriculum_steps: int = 50_000_000
    sigma_start: float = 0.25
    sigma_end: float = 0.10
    sigma_lat: float = 0.05  # lateral tracking kernel (tight: crab is costly)

    # gait prior (Bezier) — upstream spot_mini_mini defaults where applicable
    gait_tswing: float = 0.2  # s, swing period (constant)
    gait_tswing_min: float = 0.15  # s, min swing period — duty stays ~50%
    # above the stride cap by shortening the swing (bounded by servo
    # tracking: 0.1 s swings landed late and slipped at high speed)
    gait_clearance: float = 0.045  # m, swing apex height
    gait_penetration: float = 0.003  # m, stance penetration depth
    gait_stride_gain: float = 0.1  # L = gain * vel -> Tstance = 0.2 s
    gait_max_stride: float = 0.06  # m, half-stride cap (foot-reach bound;
    # 0.8 m/s proved kinematically unreachable — trimmed envelope below)
    gait_yaw_gain: float = 0.72  # frame-rotation calibration (measured
    # 1.40x overshoot open-loop at wz=0.4; single-point calibration —
    # re-check linearity across wz once and refine if rate-dependent)
    gait_cd_scale: float = 0.05  # clearance modulation scale
    gait_residual_scale: float = 0.015  # per-foot XYZ residual scale
    gait_alpha: float = 0.7  # modulation low-pass filter
    # target swing apex; ~35% of leg length — taller demands stomps (v3)
    max_foot_height: float = 0.06  # m

    reward_weights: dict = field(default_factory=lambda: DEFAULT_WEIGHTS.copy())

    @property
    def n_substeps(self) -> int:
        return int(self.control_dt / self.physics_dt)
