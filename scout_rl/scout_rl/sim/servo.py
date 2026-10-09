"""DS3235MG hobby-servo actuator model (pure functions, jax-traceable).

The real servo is a closed position loop inside the case: it compares
the PWM target with its potentiometer and drives the motor. We model it
as an explicit torque law evaluated every physics step:

    target_seen = delayed(target_cmd) + joint_offset     (transport delay,
                                                          calibration error)
    err         = target_seen - q
    err_db      = sign(err) * max(|err| - deadband, 0)   (deadband + backlash)
    tau         = clip(kp * err_db, ±stall(voltage))      (P loop, saturation)

plus back-EMF as joint damping (stall/no_load, set on the model), so at
saturation the terminal speed is the no-load speed.

The delay acts on the TARGET, not the torque: the servo's internal loop
runs on fresh position, only the command is late. (MuJoCo's native
actuator delay would delay the torque — i.e. the feedback loop itself —
which is a different, destabilizing system.)
"""

import jax
import jax.numpy as jp


def init_target_buffer(target: jax.Array, max_delay_steps: int) -> jax.Array:
    """(max_delay_steps + 1, n_joints) ring of past targets, all = target.

    Index 0 is the newest entry. Filling with the initial target means
    there is no startup transient from a zero-initialized buffer.
    """
    return jp.broadcast_to(target, (max_delay_steps + 1,) + target.shape)


def push_target(buffer: jax.Array, target: jax.Array) -> jax.Array:
    """Advance one physics step: shift history, insert newest at index 0."""
    return jp.concatenate([target[None], buffer[:-1]], axis=0)


def delayed_target(buffer: jax.Array, delay_steps: jax.Array) -> jax.Array:
    """Target issued `delay_steps` physics steps ago (0 = this step)."""
    return jax.lax.dynamic_index_in_dim(buffer, delay_steps, axis=0, keepdims=False)


def next_delay(prev: jax.Array, target_delay: jax.Array) -> jax.Array:
    """Transport delay this physics step, with in-order delivery (serial link).

    The delay may drop at once (a packet arriving early), but grows by at
    most one step per step: a late packet makes the servo wait on its old
    target, it never jumps back to an even older one.
    """
    return jp.minimum(target_delay, prev + 1)


def sagged_voltage(voltage, sag, tau_prev, stall_prev):
    """Bus voltage under load: drops by `sag` volts when every servo is at
    stall (battery + wiring resistance), proportionally to the mean fraction
    of stall torque the servos used on the previous physics step."""
    load = jp.mean(jp.abs(tau_prev) / jp.maximum(stall_prev, 1e-6))
    return voltage - sag * jp.clip(load, 0.0, 1.0)


def dead_zone(err: jax.Array, width: jax.Array) -> jax.Array:
    """Zero inside ±width, linear outside (continuous at the edges)."""
    return jp.sign(err) * jp.maximum(jp.abs(err) - width, 0.0)


def servo_torque(
    target: jax.Array,
    q: jax.Array,
    kp: jax.Array,
    stall: jax.Array,
    deadband: jax.Array,
    offset: jax.Array,
    lower: jax.Array,
    upper: jax.Array,
) -> jax.Array:
    """Torque the servo applies this physics step.

    target: commanded joint angle (already delayed); offset: per-joint
    calibration error (the shaft holds target+offset); lower/upper: the
    joint range — the servo never drives its target past the stops.
    """
    goal = jp.clip(target + offset, lower, upper)
    return jp.clip(kp * dead_zone(goal - q, deadband), -stall, stall)
