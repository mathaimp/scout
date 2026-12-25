"""Steering: turn exactly as far as commanded, on the BNO055's gyro and compass.

An outer loop around the policy, always on, for turning and for walking straight. It keeps
the heading the commands add up to since the start and trims the turn rate the policy is
asked for until the robot points there.

Neither sensor is enough on its own. The gyro has an unknown bias, a large part of a slow
turn, and the compass wanders by degrees and jumps when its calibration updates. A Kalman
filter estimates four numbers from both:

    yaw     turned since the start (rad)
    bias    of the gyro (rad/s)
    offset  of the compass: where it said "yaw 0" is, moved by its jumps (rad)
    wander  of the compass, slow and around zero (rad)

A compass jump is a reading far outside what the filter expects. It is taken up by the
offset, so the robot does not turn after it.

Pure jax for one robot, shared by the training env and the robot runtime (loco/controller.py).
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jp

from scout_rl.loco.heading import wrap

YAW, BIAS, OFFSET, WANDER = range(4)


@dataclass(frozen=True)
class SteerConfig:
    enabled: bool = False
    # stiff, because policies trained for little wobble answer slow turn rates with only a
    # fraction of them: a soft loop then lags and is still catching up seconds later
    kp: float = 3.0  # rad/s per rad of heading error
    ki: float = 2.0  # rad/s^2 per rad; removes what the policy turns too slowly
    trim_max: float = 0.3  # rad/s, largest correction
    integral_max: float = 0.2  # rad/s
    # the ramp of the turn rate leaves the robot behind the command; make it up at this
    # rate (1/s) while the command lasts
    catch_up: float = 1.0
    # what the filter assumes about the sensors: standard deviations, rad and s
    bias_std: float = 0.012
    gyro_noise: float = 0.02
    compass_noise: float = 0.01
    wander_std: float = 0.03
    wander_tau_s: float = 2.0
    jump_sigma: float = 5.0  # a compass reading this far off is a jump
    jump_std: float = 0.1


class SteerState(NamedTuple):
    x: jax.Array  # (4,) filter mean
    cov: jax.Array  # (4, 4)
    rate: jax.Array  # last vertical turn rate from the gyro
    target: jax.Array  # commanded yaw since the start (rad)
    ramped: jax.Array  # turn-rate command after the ramp (rad/s)
    behind: jax.Array  # turn the ramp still owes (rad)
    integral: jax.Array  # rad/s


def init(compass: jax.Array, cfg: SteerConfig) -> SteerState:
    """At rest, on the first compass reading."""
    wander, noise = cfg.wander_std**2, cfg.compass_noise**2
    # the first reading is offset + wander + noise, so their errors are correlated
    cov = jp.zeros((4, 4)).at[BIAS, BIAS].set(cfg.bias_std**2)
    cov = cov.at[OFFSET, OFFSET].set(wander + noise).at[WANDER, WANDER].set(wander)
    cov = cov.at[OFFSET, WANDER].set(-wander).at[WANDER, OFFSET].set(-wander)
    zero = jp.zeros(())
    return SteerState(jp.array([0.0, 0.0, compass, 0.0]), cov, zero, zero, zero, zero, zero)


def vertical_rate(gyro: jax.Array, gravity: jax.Array) -> jax.Array:
    """Turn rate about the vertical (rad/s). Both vectors come from the same tilted
    sensor, so its mounting error cancels."""
    return -jp.dot(gyro, gravity)


def estimate(state: SteerState, rate: jax.Array, compass: jax.Array, cfg: SteerConfig, dt: float):
    """One period of the filter -> (x, cov)."""
    keep = jp.exp(-dt / cfg.wander_tau_s)
    move = jp.eye(4).at[YAW, BIAS].set(-dt).at[WANDER, WANDER].set(keep)
    x = move @ state.x
    x = x.at[YAW].add(0.5 * (state.rate + rate) * dt)
    cov = move @ state.cov @ move.T
    cov = cov.at[YAW, YAW].add((cfg.gyro_noise * dt) ** 2)
    cov = cov.at[WANDER, WANDER].add(cfg.wander_std**2 * (1.0 - keep**2))

    seen = jp.array([1.0, 0.0, 1.0, 1.0])  # the compass reads yaw + offset + wander
    error = wrap(compass - seen @ x)
    noise = cfg.compass_noise**2
    jumped = jp.square(error) > cfg.jump_sigma**2 * (seen @ cov @ seen + noise)
    cov = cov.at[OFFSET, OFFSET].add(jumped * cfg.jump_std**2)
    gain = cov @ seen / (seen @ cov @ seen + noise)
    x = x + gain * error
    cov = cov - jp.outer(gain, seen @ cov)
    x = x.at[YAW].set(wrap(x[YAW])).at[OFFSET].set(wrap(x[OFFSET]))
    return x, 0.5 * (cov + cov.T)


def step(
    state: SteerState,
    gyro: jax.Array,
    gravity: jax.Array,
    compass: jax.Array,
    wz: jax.Array,
    moving: jax.Array,
    ramp: float,
    cfg: SteerConfig,
    dt: float,
) -> tuple[jax.Array, SteerState]:
    """One control period -> (turn rate to ask of the policy, new state).

    wz: commanded turn rate; moving: whether any motion is commanded; ramp: the largest
    change of the turn rate per period.
    """
    rate = vertical_rate(gyro, gravity)
    x, cov = estimate(state, rate, compass, cfg, dt)

    ramped = state.ramped + jp.clip(wz - state.ramped, -ramp, ramp)
    # once the command ends, the ramp down makes up for the ramp up; turning back for
    # what is left would look like a mistake
    behind = jp.where(wz == 0.0, 0.0, state.behind + (wz - ramped) * dt)
    extra = cfg.catch_up * behind
    behind = behind - extra * dt
    planned = ramped + extra
    # standing robots do not shuffle back after a shove; the next walk starts from here
    target = jp.where(moving, wrap(state.target + planned * dt), x[YAW])

    error = wrap(target - x[YAW])
    integral = jp.clip(state.integral + cfg.ki * error * dt, -cfg.integral_max, cfg.integral_max)
    integral = jp.where(moving, integral, 0.0)
    trim = jp.clip(cfg.kp * error + integral, -cfg.trim_max, cfg.trim_max)
    asked = jp.where(moving, planned + trim, 0.0)
    return asked, SteerState(x, cov, rate, target, ramped, behind, integral)
