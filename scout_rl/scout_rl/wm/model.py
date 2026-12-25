"""Learned dynamics: one control period of the robot as a neural network (pure jax).

    next state, foot contacts, joint acceleration = predict(params, state, targets, domain)

An MLP predicts the change of the state over one period, so imagined trajectories come
from feeding its output back in. It is fitted on short windows the same way (`loss`):
errors that would grow over several steps are penalised, not only the one-step error.

The targets are the ones the servos act on during the period (`state.applied_targets`),
so the network never has to know about the transport delay.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jp

from scout_rl.loco import kinematics as kin
from scout_rl.loco import networks as nets
from scout_rl.wm import state as ws

FOOT_COUNT = 4


@dataclass(frozen=True)
class ModelConfig:
    hidden: tuple = (512, 512, 512)
    aux_coef: float = 0.1  # weight of the contact and acceleration losses against the state loss


class Steps(NamedTuple):
    """Consecutive control periods; leading axes (time, env) or (time, batch)."""

    state: jax.Array  # (..., STATE_SIZE) at the start of the period
    kick: jax.Array  # (..., 3) base-frame velocity change from a push at the start
    applied: jax.Array  # (..., 3, 12) `servo_goals` of the period
    domain: jax.Array  # (..., DOMAIN_SIZE)
    contact: jax.Array  # (..., 4) foot contacts at the end of the period
    joint_acc: jax.Array  # (...,) squared joint acceleration, period mean, summed over joints
    end: jax.Array  # (...,) bool: the episode ended, the next state is a new episode
    order: jax.Array  # (..., 5) command, its mode and heading target in force; the model ignores it


class Prediction(NamedTuple):
    state: jax.Array  # (STATE_SIZE,) after the period
    contact_logits: jax.Array  # (4,)
    log_joint_acc: jax.Array  # () log of Steps.joint_acc


def features(state: jax.Array, applied: jax.Array, domain: jax.Array, geo: kin.LegGeometry):
    """Network input for one robot (not normalised).

    The targets enter relative to the joints: the position error is what makes torque.
    """
    return jp.concatenate(
        [
            state,
            ws.foot_clearance(state, geo),
            (applied - state[ws.JOINT_POS]).ravel(),
            domain,
        ]
    )


def push(state: jax.Array, kick: jax.Array) -> jax.Array:
    return state.at[ws.LINVEL].add(kick)


def init(rng: jax.Array, cfg: ModelConfig, data: Steps, geo: kin.LegGeometry) -> dict:
    """Fresh parameters, with input and output scales measured on `data` (time, env, ...)."""
    pushed = jax.vmap(jax.vmap(push))(data.state, data.kick)
    batched = jax.vmap(jax.vmap(features, (0, 0, 0, None)), (0, 0, 0, None))
    x = batched(pushed, data.applied, data.domain, geo)
    delta = data.state[1:] - pushed[:-1]
    same_episode = ~data.end[:-1, :, None]
    scale = jp.sqrt(jp.mean(jp.square(delta), axis=(0, 1), where=same_episode))
    log_acc = jp.log(data.joint_acc)
    sizes = (x.shape[-1], *cfg.hidden, ws.STATE_SIZE + FOOT_COUNT + 1)
    return {
        "net": nets.mlp_init(rng, sizes, out_scale=0.01),
        "norm": nets.norm_update(nets.norm_init(x.shape[-1]), x),
        "scale": scale,  # RMS one-period change of each state value
        "acc_mean": jp.mean(log_acc),
        "acc_std": jp.std(log_acc),
    }


def predict(
    params: dict, state: jax.Array, applied: jax.Array, domain: jax.Array, geo: kin.LegGeometry
) -> Prediction:
    """One period for one robot, from its state after any push."""
    x = nets.norm_apply(params["norm"], features(state, applied, domain, geo), clip=10.0)
    out = nets.mlp_apply(params["net"], x)
    nxt = state + out[: ws.STATE_SIZE] * params["scale"]
    gravity = nxt[ws.GRAVITY]
    nxt = nxt.at[ws.GRAVITY].set(gravity / jp.linalg.norm(gravity))
    log_acc = params["acc_mean"] + params["acc_std"] * out[-1]
    return Prediction(nxt, out[ws.STATE_SIZE : -1], log_acc)


def imagine(params: dict, state: jax.Array, steps: Steps, geo: kin.LegGeometry) -> Prediction:
    """Feed the model its own predictions over `steps` (time, ...) for one robot.

    Only the commands, pushes and domain are read from `steps`, never its states.
    -> Prediction with a leading time axis
    """

    def one(s, step):
        out = predict(params, push(s, step.kick), step.applied, step.domain, geo)
        return out.state, out

    return jax.lax.scan(one, state, steps)[1]


def imagine_batch(params: dict, state: jax.Array, steps: Steps, geo: kin.LegGeometry):
    """`imagine` for a batch: state (batch, ...), steps (time, batch, ...)."""
    return jax.vmap(imagine, in_axes=(None, 0, 1, None), out_axes=1)(params, state, steps, geo)


def same_episode(steps: Steps) -> jax.Array:
    """(time - 1, ...) 1.0 where state[t + 1] still belongs to the episode of state[0]."""
    return jp.cumprod(1.0 - steps.end[:-1], axis=0)


class Correction(NamedTuple):
    """What the simulator did beyond the model's prediction, per period."""

    state: jax.Array  # (..., STATE_SIZE)
    contact: jax.Array  # (..., 4)
    log_joint_acc: jax.Array  # (...,)


def corrections(params: dict, recorded: Steps, geo: kin.LegGeometry) -> Correction:
    """One-period model errors along a recorded stretch (k + 1, ...) of one robot -> (k, ...).

    Added to the model's predictions, they make it reproduce the recording exactly for the
    recorded commands, so that it only has to be right about the effect of changing them
    ("on-policy corrections", Froehlich et al. 2022). Zero once the recorded episode ended.
    """

    def one(step: Steps, nxt: jax.Array) -> Correction:
        out = predict(params, push(step.state, step.kick), step.applied, step.domain, geo)
        return Correction(
            nxt - out.state,
            step.contact - jax.nn.sigmoid(out.contact_logits),
            jp.log(step.joint_acc) - out.log_joint_acc,
        )

    inputs = jax.tree_util.tree_map(lambda x: x[:-1], recorded)
    alive = same_episode(recorded)
    fix = jax.vmap(one)(inputs, recorded.state[1:])
    return jax.tree_util.tree_map(
        lambda x: jp.where(alive.reshape(-1, *[1] * (x.ndim - 1)) > 0, x, 0.0), fix
    )


def loss(params: dict, cfg: ModelConfig, window: Steps, geo: kin.LegGeometry):
    """Error of imagining a window (k + 1, batch, ...) from its first state alone.

    State errors are in units of the typical one-period change, so slow quantities
    (height, tilt) count as much as joint velocities. Beyond a tenth of that they count
    linearly: squared, the few robots being thrown about would drown the small systematic
    errors in calm walking, which are what misleads a policy.
    """
    inputs = jax.tree_util.tree_map(lambda x: x[:-1], window)
    out = imagine_batch(params, window.state[0], inputs, geo)
    alive = same_episode(window)
    count = jp.maximum(jp.sum(alive), 1.0)
    err = (out.state - window.state[1:]) / params["scale"]
    err = jp.mean(jp.sqrt(jp.square(err) + 0.1**2) - 0.1, axis=-1)
    state_loss = jp.sum(err * alive) / count
    # softplus(z) - y z: cross entropy from logits
    logits = out.contact_logits
    ce = jp.mean(jax.nn.softplus(logits) - inputs.contact * logits, axis=-1)
    contact_loss = jp.sum(ce * alive) / count
    acc_err = (out.log_joint_acc - jp.log(inputs.joint_acc)) / params["acc_std"]
    acc_loss = jp.sum(jp.square(acc_err) * alive) / count
    return state_loss + cfg.aux_coef * (contact_loss + acc_loss), {
        "state": state_loss,
        "contact": contact_loss,
        "joint_acc": acc_loss,
    }
