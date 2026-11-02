"""Simulator-layer configuration: servo, IMU, delays, domain randomization.

Everything here describes the ROBOT and its sensors, not a policy. The
policy/env layer (gait, observations, rewards) builds on top of this.
"""

from dataclasses import dataclass, field
from typing import ClassVar

import jax
import jax.numpy as jp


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
    kp: float = 40.0  # internal P gain of the servo's controller (N·m/rad)
    # datasheet deadband 2 µs on a 2000 µs / 270° span = 0.27°
    deadband: float = 0.0047  # rad

    _CURVE: ClassVar[tuple[tuple[float, float, float], ...]] = (
        (5.0, 2.84, 8.06),
        (6.0, 3.14, 8.73),
        (7.4, 3.43, 9.52),
    )

    # below 5.0 V the 5.0-6.0 V segment is extrapolated linearly (DC motor:
    # torque and speed ~ linear in voltage) — only reached by stress tests
    V_MIN: ClassVar[float] = 4.0

    @staticmethod
    def _interp1(voltage, xs, ys):
        """3-point piecewise-linear interp (linear extrapolation down to
        V_MIN, clipped above the datasheet max), jax-traceable."""
        voltage = jp.clip(voltage, ServoConfig.V_MIN, xs[-1])
        upper = ys[1] + (voltage - xs[1]) / (xs[2] - xs[1]) * (ys[2] - ys[1])
        lower = ys[0] + (voltage - xs[0]) / (xs[1] - xs[0]) * (ys[1] - ys[0])
        return jp.where(voltage >= xs[1], upper, lower)

    def stall_torque_at(self, voltage) -> jax.Array:
        vs, taus, _ = zip(*self._CURVE, strict=True)
        return self._interp1(voltage, vs, taus)

    def no_load_speed_at(self, voltage) -> jax.Array:
        vs, _, omegas = zip(*self._CURVE, strict=True)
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

    @property
    def max_stall_torque(self) -> float:
        return self._CURVE[-1][1]


@dataclass(frozen=True)
class ImuConfig:
    """BNO055 in NDOF mode (accel + gyro + magnetometer fusion).

    Gyro and gravity feed the policy; the compass-fused yaw only feeds the
    heading hold (see the compass model in DomainConfig / sim/imu.py).
    Fused outputs arrive at 100 Hz; the fused gravity vector is low-pass
    by construction (accelerometer/gyro blend), modeled as a first-order
    lag. Nominal values are used when randomization is off.
    """

    gyro_noise: float = 0.02  # rad/s, white gaussian std per read
    gravity_noise: float = 0.02  # unit-vector component std per read
    # nominal (non-randomized) sensor latency and fusion lag
    delay_s: float = 0.004
    gravity_lag_s: float = 0.010


@dataclass(frozen=True)
class DomainConfig:
    """Per-episode randomization ranges (sampled at reset).

    Ranges are uniform. Physical rationale per line; sources: DS3235MG
    datasheet, Mini Pupper 2 latency study (arXiv 2607.26434),
    mujoco_playground / legged_gym DR conventions.
    """

    # contact
    # sliding mu (floor has priority). loco_v5 trained on 0.4-1.5 (+ the foot
    # contact range below and 0.5 m/s pushes): it narrowly failed the v2
    # on-par bar and barely helped soft+grippy feet -> v2 values kept
    # (docs/06_stress.md)
    floor_friction_range: tuple = (0.4, 1.2)
    # foot contact stiffness multiplier, sampled log-uniform (soft rubber ..
    # hard plastic); v5 used (0.5, 2.0); (1, 1) = authored feet only
    foot_contact_scale_range: tuple = (1.0, 1.0)

    # body (nominal masses kept — only perturbed around them)
    mass_scale_range: tuple = (0.9, 1.1)  # all links, multiplicative
    base_mass_delta_range: tuple = (-0.2, 0.2)  # kg, payload / wiring
    com_shift_range: float = 0.015  # m, per-axis base COM jitter

    # servo
    voltage_range: tuple = (5.0, 7.4)  # bus sag -> stall torque / speed
    kp_factor_range: tuple = (0.8, 1.2)  # unit-to-unit P-gain variance
    frictionloss_scale_range: tuple = (0.6, 1.6)  # gear drag
    # deadband + backlash lumped into a position dead zone: datasheet
    # deadband 2 µs ≈ 0.27°, metal-gear backlash adds ~0.5°
    deadband_range: tuple = (0.003, 0.012)  # rad (0.17°–0.69°)
    # calibration error: 25T spline = 14.4°/tooth, trimmed by hand
    joint_offset_range: float = 0.05  # rad (±2.9°), per joint

    # transport latency (command -> servo shaft starts acting).
    # Worst case for now: Mini Pupper 2's measured 76 ms ESP32 path,
    # randomized ±10 ms exactly like their DelayedPDActuator (33–43
    # physics steps @ 500 Hz).
    action_delay_range_s: tuple = (0.066, 0.086)

    # IMU
    imu_delay_range_s: tuple = (0.0, 0.010)  # read latency
    gravity_lag_range_s: tuple = (0.0, 0.030)  # fusion low-pass tau
    gyro_bias_range: float = 0.02  # rad/s, per axis
    imu_tilt_range: float = 0.035  # rad (2°), mounting roll/pitch error

    # compass (BNO055 NDOF fused yaw): servo currents / steel distort the
    # field near the IMU -> slow wander, read noise, and jumps when the
    # background magnetometer calibration updates. Per-episode levels.
    compass_wander_range: tuple = (0.0, 0.052)  # rad (0-3°), OU stationary std
    compass_wander_tau: float = 2.0  # s, OU correlation time
    compass_noise_range: tuple = (0.0, 0.017)  # rad (0-1°), white noise std
    compass_jump_rate_range: tuple = (0.0, 0.05)  # jumps per second
    compass_jump_size: float = 0.17  # rad (±10°), uniform jump magnitude

    # external pushes (base velocity kicks, legged_gym style)
    push_interval_s: float = 4.0  # mean time between pushes
    push_vel_range: float = 0.3  # m/s, max xy kick (v5 tried 0.5: no measurable gain)


@dataclass(frozen=True)
class TerrainConfig:
    """Rough training terrain (sim/terrain.py): one heightfield of multi-scale
    noise, harder row by row (curriculum levels); the tiles in a row are just
    spawn areas. Small, blind robot -> roughness + gentle slopes only, like
    MuJoCo Playground's Go1 rough terrain and upstream's random field (the
    tile-type generator with pyramids / box steps is in docs/archive/)."""

    tile: float = 4.0  # m, square spawn tiles (rows = levels, columns = copies)
    levels: int = 10  # rows: 0 = almost flat, levels - 1 = the targets
    copies: int = 10  # tiles per row
    border: float = 3.0  # m of flat ground around the grid
    edge_stop: float = 1.0  # m, episodes end (as a time-out) this close to the map edge
    res: float = 0.05  # m, heightfield spacing (2 cm made MJX drop contacts)
    # m, the map is built from heightfield geoms of this size: MJX Warp collides
    # in float32 relative to each geom's centre, and 20+ m out from it (the
    # corners of a single 48 m field) contacts went wrong and robots fell on flat ground
    block: float = 8.0
    rough_amp: tuple = (0.005, 0.04)  # m, uniform 0..amp per vertex, level 0 -> top
    slope_deg: tuple = (0.0, 10.0)  # undulation steepness (95th percentile), level 0 -> top
    wavelength: tuple = (1.0, 3.0)  # m, undulation band
    blend: float = 0.5  # m, amplitudes ramp between neighbouring rows over this
    seed: int = 0
    spawn_margin: float = 0.5  # m, keep spawns this far inside their tile
    naconmax_per_env: int = 32  # contacts per env on terrain (16 overflowed on rough ground)
    # constraint rows per env on terrain: up to 4 contacts per foot-heightfield pair,
    # x 2 blocks on a seam, x 4 pyramid rows = 128, + 12 joint friction + 12 limits
    # (96 overflowed on the server: "increase njmax to 104")
    njmax: int = 160
    scan_spacing: float = 0.06  # m, 3 x 3 ground-height grid around each foot (critic only)


@dataclass(frozen=True)
class SimConfig:
    physics_dt: float = 0.002  # 500 Hz
    control_dt: float = 0.02  # 50 Hz policy / target update

    servo: ServoConfig = field(default_factory=ServoConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)

    randomize: bool = True
    domain: DomainConfig = field(default_factory=DomainConfig)
    pushes: bool = True

    # nominal transport delay used when randomize=False (centre of range)
    nominal_action_delay_s: float = 0.076

    # None = the flat plane (assets/worlds/plane.xml); else the generated
    # rough terrain (sim/terrain.py): random spawns, terrain-relative heights
    terrain: TerrainConfig | None = None

    # MJX warp allocation (per env; terrain uses TerrainConfig.naconmax_per_env / njmax)
    naconmax_per_env: int = 16
    njmax: int = 96

    @property
    def n_substeps(self) -> int:
        return int(round(self.control_dt / self.physics_dt))

    def steps(self, seconds: float) -> int:
        """Seconds -> whole physics steps."""
        return int(round(seconds / self.physics_dt))

    @property
    def max_action_delay_steps(self) -> int:
        hi = max(self.domain.action_delay_range_s[1], self.nominal_action_delay_s)
        return self.steps(hi)

    @property
    def max_imu_delay_steps(self) -> int:
        hi = max(self.domain.imu_delay_range_s[1], self.imu.delay_s)
        return self.steps(hi)
