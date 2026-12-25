"""Learned dynamics: one control period of the robot as a neural network (pure jax).

    next state, foot contacts = predict(params, state, servo targets, domain)

An MLP predicts the change of the state over one period, so imagined trajectories come
from feeding its output back in. It is fitted on short windows the same way (`loss`):
errors that would grow over several steps are penalised, not only the one-step error.

`ModelConfig.targets` selects what the network knows about the commands in flight:
    applied  the targets the servos act on during the period, delay already resolved
    issued   the last 0.1 s of issued targets plus the delay; it has to pick the right ones
    latest   the last issued target only, i.e. the delay is ignored
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jp

from scout_rl.loco import kinematics as kin
from scout_rl.loco import networks as nets
from scout_rl.wm import state as ws

TARGET_MODES = ("applied", "issued", "latest")
FOOT_COUNT = 4


@dataclass(frozen=True)
class ModelConfig:
    hidden: tuple = (512, 512, 512)
    targets: str = "applied"
    contact_coef: float = 0.1  # contact loss weight against the state loss


class Steps(NamedTuple):
    """Consecutive control periods; leading axes (time, env) or (time, batch).

    Targets are where the servo really drives the shaft: calibration offset included.
    """

    state: jax.Array  # (..., STATE_SIZE) at the start of the period
    kick: jax.Array  # (..., 3) base-frame velocity change from a push at the start
    applied: jax.Array  # (..., 3, 12) targets acted on at the first, middle, last substep
    issued: jax.Array  # (..., 5, 12) targets issued 0, 20, 40, 60, 80 ms before the period
    delay: jax.Array  # (...,) physics steps
    domain: jax.Array  # (..., DOMAIN_SIZE)
    contact: jax.Array  # (..., 4) foot contacts at the end of the period
    end: jax.Array  # (...,) bool: the episode ended, the next state is a new episode


def drive_features(cfg: ModelConfig, step: Steps, joint_pos: jax.Array) -> jax.Array:
    """Servo targets relative to the joints: the position error is what makes torque."""
    if cfg.targets == "applied":
        return (step.applied - joint_pos).ravel()
    if cfg.targets == "issued":
        return jp.concatenate([(step.issued - joint_pos).ravel(), step.delay[None]])
    return step.issued[0] - joint_pos


def features(cfg: ModelConfig, state: jax.Array, step: Steps, geo: kin.LegGeometry) -> jax.Array:
    """Network input for one robot (not normalised). `state` replaces step.state when imagining."""
    return jp.concatenate(
        [
            state,
            ws.foot_clearance(state, geo),
            drive_features(cfg, step, state[ws.JOINT_POS]),
            step.domain,
        ]
    )


def push(state: jax.Array, kick: jax.Array) -> jax.Array:
    return state.at[ws.LINVEL].add(kick)


def init(rng: jax.Array, cfg: ModelConfig, data: Steps, geo: kin.LegGeometry) -> dict:
    """Fresh parameters, with input and output scales measured on `data` (time, env, ...)."""
    if cfg.targets not in TARGET_MODES:
        raise ValueError(f"targets must be one of {TARGET_MODES}, got {cfg.targets!r}")
    pushed = jax.vmap(jax.vmap(push))(data.state, data.kick)
    x = jax.vmap(jax.vmap(lambda s, d: features(cfg, s, d, geo)))(pushed, data)
    delta = data.state[1:] - pushed[:-1]
    same_episode = ~data.end[:-1, :, None]
    scale = jp.sqrt(jp.mean(jp.square(delta), axis=(0, 1), where=same_episode))
    sizes = (x.shape[-1], *cfg.hidden, ws.STATE_SIZE + FOOT_COUNT)
    return {
        "net": nets.mlp_init(rng, sizes, out_scale=0.01),
        "norm": nets.norm_update(nets.norm_init(x.shape[-1]), x),
        "scale": scale,  # RMS one-period change of each state value
    }


def predict(params: dict, cfg: ModelConfig, state: jax.Array, step: Steps, geo: kin.LegGeometry):
    """One period for one robot -> (next state (STATE_SIZE,), contact logits (4,))."""
    state = push(state, step.kick)
    x = nets.norm_apply(params["norm"], features(cfg, state, step, geo), clip=10.0)
    out = nets.mlp_apply(params["net"], x)
    nxt = state + out[: ws.STATE_SIZE] * params["scale"]
    gravity = nxt[ws.GRAVITY]
    nxt = nxt.at[ws.GRAVITY].set(gravity / jp.linalg.norm(gravity))
    return nxt, out[ws.STATE_SIZE :]


def imagine(params: dict, cfg: ModelConfig, state: jax.Array, steps: Steps, geo: kin.LegGeometry):
    """Feed the model its own predictions over `steps` (time, ...) for one robot.

    Only the commands, pushes and domain are read from `steps`, never its states.
    -> (states after each period (time, STATE_SIZE), contact logits (time, 4))
    """

    def one(s, step):
        nxt, contact = predict(params, cfg, s, step, geo)
        return nxt, (nxt, contact)

    return jax.lax.scan(one, state, steps)[1]


def imagine_batch(params, cfg: ModelConfig, state, steps: Steps, geo: kin.LegGeometry):
    """`imagine` for a batch: state (batch, ...), steps (time, batch, ...)."""
    return jax.vmap(imagine, in_axes=(None, None, 0, 1, None), out_axes=1)(
        params, cfg, state, steps, geo
    )


def same_episode(steps: Steps) -> jax.Array:
    """(time - 1, ...) 1.0 where state[t + 1] still belongs to the episode of state[0]."""
    return jp.cumprod(1.0 - steps.end[:-1], axis=0)


def loss(params: dict, cfg: ModelConfig, window: Steps, geo: kin.LegGeometry):
    """Error of imagining a window (k + 1, batch, ...) from its first state alone.

    State errors are in units of the typical one-period change, so slow quantities
    (height, tilt) count as much as joint velocities.
    """
    inputs = jax.tree_util.tree_map(lambda x: x[:-1], window)
    states, logits = imagine_batch(params, cfg, window.state[0], inputs, geo)
    alive = same_episode(window)
    count = jp.maximum(jp.sum(alive), 1.0)
    err = jp.mean(jp.square((states - window.state[1:]) / params["scale"]), axis=-1)
    state_loss = jp.sum(err * alive) / count
    # softplus(z) - y z: cross entropy from logits
    ce = jp.mean(jax.nn.softplus(logits) - inputs.contact * logits, axis=-1)
    contact_loss = jp.sum(ce * alive) / count
    return state_loss + cfg.contact_coef * contact_loss, {
        "state": state_loss,
        "contact": contact_loss,
    }
