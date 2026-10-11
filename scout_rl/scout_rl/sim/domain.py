"""Per-episode domain randomization (robot, servos, IMU, contact).

sample_domain draws per-env values; apply_domain builds the per-env
mjx.Model from the model-side ones via replace() — under jax.vmap only
the replaced leaves become batched, everything else (meshes etc.) stays
shared static (mujoco_playground pattern). Servo/IMU-side values are not
model fields; the sim layer reads them from the domain dict directly.
"""

import jax
import jax.numpy as jp
from mujoco import mjx

from scout_rl.sim import imu as imu_fn
from scout_rl.sim.config import SimConfig

NUM_JOINTS = 12


def nominal_domain(cfg: SimConfig) -> dict:
    """The unrandomized robot (same pytree structure as sample_domain)."""
    return {
        "floor_friction": jp.array(1.0),
        "mass_scale": jp.array(1.0),
        "base_mass_delta": jp.array(0.0),
        "com_shift": jp.zeros(3),
        "frictionloss_scale": jp.array(1.0),
        "voltage": jp.array(cfg.servo.voltage),
        "kp_factor": jp.array(1.0),
        "deadband": jp.full(NUM_JOINTS, cfg.servo.deadband),
        "joint_offset": jp.zeros(NUM_JOINTS),
        "action_delay": jp.array(cfg.steps(cfg.nominal_action_delay_s), jp.int32),
        "imu_delay": jp.array(cfg.steps(cfg.imu.delay_s), jp.int32),
        "gravity_alpha": jp.array(
            imu_fn.lag_alpha(cfg.imu.gravity_lag_s, cfg.physics_dt)
        ),
        "gyro_bias": jp.zeros(3),
        "imu_tilt": jp.zeros(2),
        # perfect compass
        "compass_wander": jp.array(0.0),
        "compass_noise": jp.array(0.0),
        "compass_jump_rate": jp.array(0.0),
        # per-servo strength (stall torque and no-load speed scale together,
        # so back-EMF damping is unchanged); 1 = healthy, 0 = limp
        "joint_strength": jp.ones(NUM_JOINTS),
        # comms: extra transport delay drawn per control step, uniform
        # 0..delay_jitter physics steps; probability a command packet is lost
        "delay_jitter": jp.array(0, jp.int32),
        "drop_prob": jp.array(0.0),
        # bus voltage drop (V) with every servo at stall; scales with load
        "voltage_sag": jp.array(0.0),
        # foot contact stiffness multiplier (soft rubber < 1 < hard plastic);
        # damping scales with sqrt so the contact keeps its damping ratio
        "foot_contact_scale": jp.array(1.0),
    }


def sample_domain(rng: jax.Array, cfg: SimConfig) -> dict:
    """One random draw. Falls back to nominal when cfg.randomize is off."""
    if not cfg.randomize:
        return nominal_domain(cfg)
    dr = cfg.domain
    k = iter(jax.random.split(rng, 17))

    def u(lo, hi, shape=()):
        return jax.random.uniform(next(k), shape=shape, minval=lo, maxval=hi)

    def u_steps(lo_s, hi_s):
        # inclusive integer range of physics steps
        lo, hi = cfg.steps(lo_s), cfg.steps(hi_s)
        return jax.random.randint(next(k), (), lo, hi + 1, dtype=jp.int32)

    return {
        "floor_friction": u(*dr.floor_friction_range),
        "mass_scale": u(*dr.mass_scale_range),
        "base_mass_delta": u(*dr.base_mass_delta_range),
        "com_shift": u(-dr.com_shift_range, dr.com_shift_range, (3,)),
        "frictionloss_scale": u(*dr.frictionloss_scale_range),
        "voltage": u(*dr.voltage_range),
        "kp_factor": u(*dr.kp_factor_range),
        "deadband": u(*dr.deadband_range, (NUM_JOINTS,)),
        "joint_offset": u(-dr.joint_offset_range, dr.joint_offset_range, (NUM_JOINTS,)),
        "action_delay": u_steps(*dr.action_delay_range_s),
        "imu_delay": u_steps(*dr.imu_delay_range_s),
        "gravity_alpha": imu_fn.lag_alpha(u(*dr.gravity_lag_range_s), cfg.physics_dt),
        "gyro_bias": u(-dr.gyro_bias_range, dr.gyro_bias_range, (3,)),
        "imu_tilt": u(-dr.imu_tilt_range, dr.imu_tilt_range, (2,)),
        "compass_wander": u(*dr.compass_wander_range),
        "compass_noise": u(*dr.compass_noise_range),
        "compass_jump_rate": u(*dr.compass_jump_rate_range),
        "joint_strength": jp.ones(NUM_JOINTS),  # not randomized in training (stress tests only)
        "delay_jitter": jp.array(0, jp.int32),  # not randomized in training (stress tests only)
        "drop_prob": jp.array(0.0),  # not randomized in training (stress tests only)
        "voltage_sag": jp.array(0.0),  # not randomized in training (stress tests only)
        # log-uniform; own key via fold_in so every other draw is unchanged
        "foot_contact_scale": jp.exp(jax.random.uniform(
            jax.random.fold_in(rng, 101), minval=jp.log(dr.foot_contact_scale_range[0]),
            maxval=jp.log(dr.foot_contact_scale_range[1]))),
    }


def servo_params(domain: dict, cfg: SimConfig):
    """(kp, stall, emf_damping) for this domain — scalars shared by all joints
    (Sim.step scales stall per joint by domain["joint_strength"])."""
    stall = cfg.servo.stall_torque_at(domain["voltage"])
    speed = cfg.servo.no_load_speed_at(domain["voltage"])
    kp = cfg.servo.kp * domain["kp_factor"]
    return kp, stall, stall / speed


def apply_domain(
    model: mjx.Model,
    domain: dict,
    cfg: SimConfig,
    floor_geom_id: int,
    foot_geom_ids=None,
    base_body_id: int = 1,
    dof_start: int = 6,
) -> mjx.Model:
    """Per-env model: friction, masses, base COM, gear drag, back-EMF,
    foot contact stiffness.

    Contact softness is set on the FEET: MJX/Warp takes the element-wise
    min of the two geoms' solref (ignoring geom priority for solref only;
    friction and solimp do follow it — see sim/cpu.py), so the feet's
    direct-mode solref (-k, -b) governs every foot-floor contact.
    Scale s: k -> s·k, b -> sqrt(s)·b.
    """
    _, _, emf_damping = servo_params(domain, cfg)

    # uniform density change scales inertia with mass; the base payload
    # delta is treated as a point mass at the (shifted) COM
    body_mass = model.body_mass * domain["mass_scale"]
    body_inertia = model.body_inertia * domain["mass_scale"]
    body_mass = body_mass.at[base_body_id].add(domain["base_mass_delta"])
    body_ipos = model.body_ipos.at[base_body_id].add(domain["com_shift"])

    return model.replace(
        geom_friction=model.geom_friction.at[floor_geom_id, 0].set(
            domain["floor_friction"]
        ),
        dof_frictionloss=model.dof_frictionloss.at[dof_start:].multiply(
            domain["frictionloss_scale"]
        ),
        dof_damping=model.dof_damping.at[dof_start:].set(emf_damping),
        body_mass=body_mass,
        body_inertia=body_inertia,
        body_ipos=body_ipos,
        geom_solref=model.geom_solref if foot_geom_ids is None else model.geom_solref.at[
            foot_geom_ids].multiply(jp.stack([domain["foot_contact_scale"],
                                              jp.sqrt(domain["foot_contact_scale"])])),
    )
