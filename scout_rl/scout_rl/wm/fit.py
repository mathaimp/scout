"""Fit the world model on simulator data and measure how far it can be trusted.

    python -m scout_rl.wm.fit --ckpt checkpoints/<run>/ckpt_<steps>.npz [--out FILE.json]
        [--targets applied issued latest] [--seeds 2] [--updates 4000] [--envs 1536]

Collects transitions with the policy (wm/collect.py), fits one model per --targets mode
and seed, then lets each imagine 32 periods (0.64 s) from held-out states and compares
that with what the simulator did. Two held-out sets, both with robots (domain draws) the
model has not seen: "disturbed" is collected like the training data, "normal" without
action noise and with the pushes of policy training.

Errors are RMS after 1, 8, 16 and 32 periods, except
  contact  share of feet whose contact is predicted right
  speed    error of the base velocity averaged over the whole imagined stretch (xy)
"hold" predicts that the state stays as it is, with all feet down: a model has to beat it to
be worth anything.

Last, the response test (wm/response.py): the policy's actions are offset by a random
constant, and the change this makes in the simulator is compared with the imagined change.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from functools import partial

import warp as wp

wp.config.log_level = wp.LOG_WARNING  # no init banner or per-module "load ... took X ms" lines
wp.init()
import jax
import jax.numpy as jp
import numpy as np
import optax

from scout_rl.loco import kinematics as kin
from scout_rl.loco import networks as nets
from scout_rl.loco.config import LocoConfig, gait_from_ckpt
from scout_rl.loco.env import LocoEnv
from scout_rl.wm import collect, response
from scout_rl.wm import model as wm
from scout_rl.wm import state as ws

HORIZON = 32
REPORT_AT = (1, 8, 16, 32)


@dataclass(frozen=True)
class FitConfig:
    updates: int = 4000
    batch: int = 2048  # windows per update
    window: int = 8  # periods imagined per window
    lr: float = 1e-3  # start of a cosine decay to 2% of it
    max_grad_norm: float = 1.0


def sample_windows(rng: jax.Array, data: wm.Steps, length: int, batch: int) -> wm.Steps:
    """`batch` random stretches of `length` periods -> leaves (length, batch, ...)."""
    k_t, k_env = jax.random.split(rng)
    n_time, n_envs = data.end.shape
    start = jax.random.randint(k_t, (batch,), 0, n_time - length + 1)
    env = jax.random.randint(k_env, (batch,), 0, n_envs)
    t = start + jp.arange(length)[:, None]
    return jax.tree_util.tree_map(lambda x: x[t, env], data)


def fit(
    rng: jax.Array, cfg: wm.ModelConfig, fit_cfg: FitConfig, data: wm.Steps, geo: kin.LegGeometry
) -> tuple[dict, np.ndarray]:
    """-> (model parameters, state loss averaged over each tenth of the run)."""
    k_init, k_run = jax.random.split(rng)
    params = wm.init(k_init, cfg, data, geo)
    schedule = optax.cosine_decay_schedule(fit_cfg.lr, fit_cfg.updates, alpha=0.02)
    opt = optax.chain(optax.clip_by_global_norm(fit_cfg.max_grad_norm), optax.adam(schedule))

    @jax.jit
    def run(params, opt_state, data, keys):
        def update(carry, key):
            params, opt_state = carry
            window = sample_windows(key, data, fit_cfg.window + 1, fit_cfg.batch)

            def net_loss(net):
                return wm.loss({**params, "net": net}, cfg, window, geo)

            (_, parts), grad = jax.value_and_grad(net_loss, has_aux=True)(params["net"])
            step, opt_state = opt.update(grad, opt_state)
            net = optax.apply_updates(params["net"], step)
            return ({**params, "net": net}, opt_state), parts["state"]

        return jax.lax.scan(update, (params, opt_state), keys)

    opt_state = opt.init(params["net"])
    losses = []
    for keys in jp.array_split(jax.random.split(k_run, fit_cfg.updates), 10):
        (params, opt_state), part = run(params, opt_state, data, keys)
        losses.append(float(jp.mean(part)))
    return params, np.array(losses)


def held_out_windows(data: wm.Steps, stride: int = 16) -> wm.Steps:
    """Every env's stretches of HORIZON periods (+ the state after) starting `stride` apart."""
    start = np.arange(0, data.end.shape[0] - HORIZON, stride)
    t = start + np.arange(HORIZON + 1)[:, None]
    return jax.tree_util.tree_map(
        lambda x: x[t].reshape(HORIZON + 1, len(start) * x.shape[1], *x.shape[2:]), data
    )


def hold(window: wm.Steps) -> tuple[jax.Array, jax.Array]:
    """The do-nothing prediction: the first state stays, all feet are down."""
    states = jp.broadcast_to(window.state[0], (HORIZON, *window.state.shape[1:]))
    return states, jp.ones((HORIZON, *window.contact.shape[1:]))


def errors(window: wm.Steps, states: jax.Array, logits: jax.Array) -> dict:
    """Metric -> list over REPORT_AT (one number for `speed`)."""
    real, alive = window.state[1:], wm.same_episode(window)
    diff = states - real

    def rms(sq):  # (time, batch) squared error -> one value per reported step
        mean = jp.sum(sq * alive, axis=1) / jp.sum(alive, axis=1)
        return [float(jp.sqrt(mean[t - 1])) for t in REPORT_AT]

    def mean_sq(part):
        return jp.mean(jp.square(diff[..., part]), axis=-1)

    cos = jp.sum(states[..., ws.GRAVITY] * real[..., ws.GRAVITY], axis=-1)
    right = jp.mean((logits > 0) == (window.contact[:-1] > 0.5), axis=-1)
    whole = alive[-1]
    drift = jp.mean(diff[..., ws.LINVEL], axis=0)[:, :2]
    return {
        "tilt_deg": rms(jp.square(jp.degrees(jp.arccos(jp.clip(cos, -1.0, 1.0))))),
        "height_mm": rms(1e6 * mean_sq(ws.HEIGHT)),
        "linvel_m_s": rms(mean_sq(ws.LINVEL)),
        "angvel_rad_s": rms(mean_sq(ws.ANGVEL)),
        "joint_deg": rms(jp.degrees(1.0) ** 2 * mean_sq(ws.JOINT_POS)),
        "contact": [
            float(jp.sum(right[t - 1] * alive[t - 1]) / jp.sum(alive[t - 1])) for t in REPORT_AT
        ],
        "speed_m_s": float(jp.sqrt(jp.sum(jp.mean(jp.square(drift), -1) * whole) / jp.sum(whole))),
    }


def report(title: str, rows: dict[str, dict]) -> None:
    """Print one held-out set: a line per metric, a column per model."""
    print(f"\n{title}: error after {' / '.join(map(str, REPORT_AT))} periods of 20 ms")
    print(f"{'':14}" + "".join(f"{name:>34}" for name in rows))
    for metric in next(iter(rows.values())):
        cells = [np.atleast_1d(row[metric]) for row in rows.values()]
        print(f"{metric:14}" + "".join(f"{' / '.join(f'{v:.3g}' for v in c):>34}" for c in cells))
    sys.stdout.flush()


def report_response(rows: dict[str, dict]) -> None:
    print(f"\neffect of offset actions over {HORIZON} periods: correlation (slope), sim vs model")
    print(f"{'':20}{'sim noise floor':>18}" + "".join(f"{name:>18}" for name in rows))
    for k, first in next(iter(rows.values())).items():
        cells = [f"{row[k]['corr']:.2f} ({row[k]['slope']:.2f})" for row in rows.values()]
        print(f"{k:20}{first['floor']:>18.3f}" + "".join(f"{c:>18}" for c in cells))
    sys.stdout.flush()


def average(rows: list[dict]) -> dict:
    """Element-wise mean of equally shaped nested dicts of numbers."""
    return jax.tree_util.tree_map(lambda *v: float(np.mean(v)), *rows)


def gather(
    env: LocoEnv, policy: collect.Policy, n_envs: int, steps: int, rng: jax.Array
) -> tuple[wm.Steps, dict[str, wm.Steps]]:
    """-> (training data from two thirds of the envs, {held-out set: windows})."""
    held = n_envs // 6
    disturbed, domain = collect.Disturbance(), env.cfg.sim.domain
    normal = collect.Disturbance(0.0, domain.push_interval_s, domain.push_vel_range)
    groups = [(n_envs - 2 * held, disturbed), (held, disturbed), (held, normal)]
    train, same, calm = collect.collect(env, policy, groups, rng, steps)
    return train, {"disturbed": held_out_windows(same), "normal": held_out_windows(calm)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="policy that drives the robots")
    p.add_argument("--targets", nargs="+", choices=wm.TARGET_MODES, default=["applied"])
    p.add_argument("--seeds", type=int, default=1, help="models per mode")
    p.add_argument("--updates", type=int, default=FitConfig.updates)
    p.add_argument("--envs", type=int, default=1536)
    p.add_argument("--steps", type=int, default=500, help="periods recorded per env")
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--offset", type=float, default=0.2, help="response test: action offset std")
    p.add_argument("--out", default="", help="also write the numbers to this JSON file")
    args = p.parse_args()

    fit_cfg = FitConfig(updates=args.updates)
    env = collect.make_env(gait_from_ckpt(LocoConfig(), args.ckpt), args.envs)
    geo = env.ctrl.geo
    t0 = time.time()
    policy, key = nets.load_actor(args.ckpt), jax.random.PRNGKey(args.data_seed)
    data, held_out = gather(env, policy, args.envs, args.steps, key)
    robots = args.envs // response.COPIES
    runs = response.paired_runs(
        env, policy, robots, HORIZON, args.offset, jax.random.fold_in(key, 1)
    )
    fallen = jp.mean(data.state[..., 2] > -jp.cos(LocoConfig.max_tilt))
    print(
        f"{data.end.size / 1e6:.2f}M periods in {time.time() - t0:.0f} s, "
        f"{100 * float(fallen):.2f}% tilted past the env's fall limit",
        flush=True,
    )

    responses = {}
    results = {name: {"hold": errors(w, *hold(w))} for name, w in held_out.items()}
    for mode in args.targets:
        cfg = wm.ModelConfig(targets=mode)
        run = jax.jit(partial(_imagine_window, cfg=cfg, geo=geo))
        per_seed = {name: [] for name in held_out}
        per_seed_response = []
        for seed in range(args.seeds):
            t0 = time.time()
            params, losses = fit(jax.random.PRNGKey(seed), cfg, fit_cfg, data, geo)
            print(
                f"{mode} seed {seed}: {time.time() - t0:.0f} s, state loss "
                + " ".join(f"{v:.3f}" for v in losses),
                flush=True,
            )
            for name, window in held_out.items():
                per_seed[name].append(errors(window, *run(params, window)))
            per_seed_response.append(response.compare(params, cfg, runs, geo))
        responses[mode] = average(per_seed_response)
        for name, rows in per_seed.items():
            results[name][mode] = average(rows)

    for name, rows in results.items():
        report(name, rows)
    report_response(responses)
    if args.out:
        with open(args.out, "w") as f:
            out = {"args": vars(args), "fit": asdict(fit_cfg)}
            json.dump({**out, "results": results, "response": responses}, f, indent=1)


def _imagine_window(params, window, cfg, geo):
    inputs = jax.tree_util.tree_map(lambda x: x[:-1], window)
    return wm.imagine_batch(params, cfg, window.state[0], inputs, geo)


if __name__ == "__main__":
    main()
