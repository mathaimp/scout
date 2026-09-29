"""Per-episode domain randomization: robot + friction (no terrain).

sample_domain draws per-env scalars; apply_domain builds a per-env
mjx.Model from them via replace() — under jax.vmap only the replaced
leaves become batched, everything else (meshes etc.) stays shared
static, following the mujoco_playground domain-randomization pattern.

Ranges and rationale live in DomainRandConfig (configs/base.py). The
servo voltage draw maps to stall torque / no-load speed / EMF damping
through the DS3235MG datasheet curve — physically grounded "motor
strength" randomization.
"""

import jax
import jax.numpy as jp
from mujoco import mjx


def sample_domain(rng: jax.Array, dr) -> dict:
    """Draw one domain sample. `dr` is a DomainRandConfig."""

    def u(k, lo, hi, shape=()):
        return jax.random.uniform(k, shape=shape, minval=lo, maxval=hi)

    keys = jax.random.split(rng, 8)
    return {
        "floor_friction": u(keys[0], *dr.floor_friction_range),
        "mass_scale": u(keys[1], *dr.mass_scale_range),
        "base_mass_delta": u(keys[2], *dr.base_mass_delta_range),
        "com_shift": u(
            keys[3], -dr.com_shift_range, dr.com_shift_range, shape=(3,)
        ),
        "frictionloss_scale": u(keys[4], *dr.frictionloss_scale_range),
        "voltage": u(keys[5], *dr.voltage_range),
        "kp_factor": u(keys[6], *dr.kp_factor_range),
        "delay2": jax.random.bernoulli(keys[7], dr.delay_two_step_prob),
    }


def apply_domain(
    model: mjx.Model,
    domain: dict,
    servo,  # ServoConfig (nominal gains)
    floor_geom_id: int = 0,
    base_body_id: int = 1,
    dof_start: int = 6,
) -> mjx.Model:
    """Build the per-env model from a domain sample.

    All leaves touched here must match the fields env.__init__ sets on
    the nominal model so the randomization is a perturbation of the
    nominal, never a different structure.
    """
    # servo: voltage draw -> stall/speed/damping; kp unit variance
    stall = servo.stall_torque_at(domain["voltage"])
    speed = servo.no_load_speed_at(domain["voltage"])
    emf_damping = stall / speed
    kp = servo.kp * domain["kp_factor"]

    gainprm = model.actuator_gainprm.at[:, 0].set(kp)
    biasprm = model.actuator_biasprm.at[:, 1].set(-kp)
    forcerange = (
        model.actuator_forcerange.at[:, 0].set(-stall).at[:, 1].set(stall)
    )

    # masses: all links scaled, base gets an additive payload offset
    body_mass = model.body_mass * domain["mass_scale"]
    body_mass = body_mass.at[base_body_id].add(domain["base_mass_delta"])
    body_ipos = model.body_ipos.at[base_body_id].set(
        model.body_ipos[base_body_id] + domain["com_shift"]
    )

    return model.replace(
        geom_friction=model.geom_friction.at[floor_geom_id, 0].set(
            domain["floor_friction"]
        ),
        dof_frictionloss=model.dof_frictionloss.at[dof_start:].set(
            model.dof_frictionloss[dof_start:] * domain["frictionloss_scale"]
        ),
        dof_damping=model.dof_damping.at[dof_start:].set(emf_damping),
        actuator_gainprm=gainprm,
        actuator_biasprm=biasprm,
        actuator_forcerange=forcerange,
        body_mass=body_mass,
        body_ipos=body_ipos,
    )
