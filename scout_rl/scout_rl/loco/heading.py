"""Heading hold — outer loop that keeps the robot pointed straight.

Deployment twin: the env, the viewer and the robot (Pi) all call this
same function with the BNO055 NDOF yaw. It turns the heading error into
a small turn-rate command for the policy:

  steering (|wz_user| > eps)  -> pass wz_user through; target follows yaw
  compass jump (> heading_jump in one step) -> re-latch target to yaw
  standing (speed command ~0) -> no correction (no shuffling in place)
  otherwise                   -> clip(kp * deadzone(target - yaw), ±wz_max)

On the robot, additionally re-latch (or suspend the hold) whenever the
BNO055 magnetometer calibration status drops below 3 — that event cannot
be simulated.
"""

import jax.numpy as jp

STEER_EPS = 0.02  # rad/s, joystick turn input treated as "steering"
STAND_EPS = 0.02  # speed command below which the robot is standing


def wrap(a):
    return jp.arctan2(jp.sin(a), jp.cos(a))


def hold_step(target, yaw_meas, prev_yaw_meas, wz_user, speed_cmd, cfg):
    """-> (wz command for the policy, new heading target).

    cfg: CommandConfig (heading_kp, heading_wz_max, heading_deadband,
    heading_jump). speed_cmd: commanded foot-speed magnitude.
    """
    steering = jp.abs(wz_user) > STEER_EPS
    jumped = jp.abs(wrap(yaw_meas - prev_yaw_meas)) > cfg.heading_jump
    target = jp.where(steering | jumped, yaw_meas, target)

    err = wrap(target - yaw_meas)
    err = jp.sign(err) * jp.maximum(jp.abs(err) - cfg.heading_deadband, 0.0)
    corr = jp.clip(cfg.heading_kp * err, -cfg.heading_wz_max, cfg.heading_wz_max)
    standing = speed_cmd < STAND_EPS
    wz = jp.where(steering, wz_user, jp.where(standing, 0.0, corr))
    return wz, target
