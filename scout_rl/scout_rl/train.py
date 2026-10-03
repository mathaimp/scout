"""PPO training loop for the Scout locomotion environment.

Supports both feedforward (MLP) and recurrent (GRU) actor-critics through
a unified carry-based interface: fwd(params, carry, obs) -> (carry, mean,
log_std, value). The recurrent path follows the recurrl-jax patterns —
the hidden carry runs through the rollout (reset at episode boundaries),
the carry at unroll start is stored, and update minibatches are env-
slices with the full time dimension intact (minibatch BPTT).
"""

import argparse
import os
import time
from typing import NamedTuple

import numpy as np
import warp as wp

wp.init()
import jax
import jax.numpy as jp
import optax
from flax import nnx

from scout_rl.configs.ppo import TrainConfig
from scout_rl.configs.walking import baseline
from scout_rl.env import ScoutEnv
from scout_rl.networks import ActorCritic, GruActorCritic

LOG_2PI = jp.log(2.0 * jp.pi)


class Transition(NamedTuple):
    obs: jax.Array  # (T, N, obs)
    action: jax.Array  # (T, N, act)
    log_prob: jax.Array  # (T, N)
    reward: jax.Array  # (T, N)
    value: jax.Array  # (T, N)
    done: jax.Array  # (T, N), true terminal (no bootstrap)
    end: jax.Array  # (T, N), terminal or truncation (recurrent reset)
    final_obs: jax.Array  # (T, N, obs)
    rewards: dict  # per-term raw rewards, each (T, N)
    linvel: jax.Array  # (T, N, 3) base-frame velocity
    base_height: jax.Array  # (T, N)
    contact_frac: jax.Array  # (T, N)
    gstep: jax.Array  # (T, N) global curriculum step
    domain: dict  # per-env domain draws, each (T, N)


class UpdateBatch(NamedTuple):
    # time-major structure: obs/action/etc are (T, M, ...); the recurrent
    # carry at the start of each sequence is (M, hidden)
    obs: jax.Array  # (T, M, obs)
    action: jax.Array  # (T, M, act)
    log_prob: jax.Array  # (T, M)
    value: jax.Array  # (T, M)
    adv: jax.Array  # (T, M)
    target: jax.Array  # (T, M)
    h0: jax.Array  # (M,) or (M, gru_hidden)


def gaussian_log_prob(action, mean, std):
    z = (action - mean) / std
    return jp.sum(-0.5 * z**2 - jp.log(std) - 0.5 * LOG_2PI, axis=-1)


def gaussian_entropy(std):
    return jp.sum(0.5 * LOG_2PI + 1.0 + jp.log(std), axis=-1)


class TBWriter:
    def __init__(self, logdir):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter

        self._Event = Event
        self._Summary = Summary
        self._writer = EventFileWriter(logdir)

    def scalars(self, step, kv):
        for tag, value in kv.items():
            self._writer.add_event(
                self._Event(
                    wall_time=time.time(),
                    step=step,
                    summary=self._Summary(
                        value=[self._Summary.Value(tag=tag, simple_value=float(value))]
                    ),
                )
            )
        self._writer.flush()


def _path_key(path):
    parts = [str(getattr(k, "key", k)) for k in path]
    return "/".join(parts)


def save_checkpoint(params, path, meta):
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    arrays = {_path_key(p): np.asarray(v) for p, v in leaves}
    arrays.update({f"meta/{k}": np.asarray(v) for k, v in meta.items()})
    np.savez(path, **arrays)


def load_params_like(template, path):
    flat = jax.tree_util.tree_flatten_with_path(template)[0]
    treedef = jax.tree_util.tree_flatten(template)[1]
    with np.load(path) as f:
        leaves = [jp.asarray(f[_path_key(p)]) for p, _ in flat]
    return jax.tree_util.tree_unflatten(treedef, leaves)


def load_meta(ckpt_path):
    """Checkpoint metadata with native types (int for sizes, str for net)."""
    with np.load(ckpt_path) as f:
        return {
            k.split("/", 1)[1]: f[k].item() for k in f.files if k.startswith("meta/")
        }


def build_policy(meta, seed=0):
    """Rebuild (jit-able step fn, carry init fn) from checkpoint meta."""
    if str(meta.get("net", "mlp")) == "gru":
        model = GruActorCritic(
            meta["obs_size"],
            meta["action_size"],
            meta["hidden_size"],
            gru_hidden=meta["gru_hidden"],
            rngs=nnx.Rngs(seed),
        )
        graphdef, template = nnx.split(model)

        def step(p, carry, obs):
            carry, mean, log_std, value = nnx.merge(graphdef, p)(carry, obs)
            return carry, mean, log_std, value

        return step, template, lambda n: jp.zeros((n, meta["gru_hidden"]))

    model = ActorCritic(
        meta["obs_size"], meta["action_size"], meta["hidden_size"], rngs=nnx.Rngs(seed)
    )
    graphdef, template = nnx.split(model)

    def step(p, carry, obs):
        mean, log_std, value = nnx.merge(graphdef, p)(obs)
        return carry, mean, log_std, value

    return step, template, lambda n: jp.zeros((n,))


def train(cfg: TrainConfig):
    os.makedirs(cfg.logdir, exist_ok=True)
    writer = TBWriter(cfg.logdir)

    env = ScoutEnv(cfg=baseline, n_envs=cfg.n_envs)
    obs_size, action_size = env.obs_size, env.action_size
    assert cfg.n_envs % cfg.minibatches == 0, "minibatches must divide n_envs"

    if cfg.net == "gru":
        model = GruActorCritic(
            obs_size, action_size, cfg.hidden_size, cfg.gru_hidden,
            rngs=nnx.Rngs(cfg.seed),
        )
    else:
        model = ActorCritic(
            obs_size, action_size, cfg.hidden_size, rngs=nnx.Rngs(cfg.seed)
        )
    graphdef, params = nnx.split(model)
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(cfg.lr)
    )
    opt_state = optimizer.init(params)

    env_reset = jax.jit(jax.vmap(env.reset))
    env_step = jax.jit(jax.vmap(env.step))

    def fwd(p, carry, obs):
        if cfg.net == "gru":
            return nnx.merge(graphdef, p)(carry, obs)
        mean, log_std, value = nnx.merge(graphdef, p)(obs)
        return carry, mean, jp.broadcast_to(log_std, mean.shape), value

    def init_carry(n):
        if cfg.net == "gru":
            return jp.zeros((n, cfg.gru_hidden))
        return jp.zeros((n,))

    def compute_gae(p, h0, batch):
        t, n = batch.reward.shape

        # forward pass over the whole unroll for recurrent bootstrapping:
        # next_v[t] values the observation AFTER step t with the carry
        # after step t (correct per-sample bootstrap for recurrence)
        def f(carry, xs):
            obs_t, fobs_t, end_t = xs
            carry, _, _, _ = fwd(p, carry, obs_t)
            # final_obs belongs to the just-finished episode, so bootstrap
            # before clearing the carry for the auto-reset next observation.
            _, _, _, v_next = fwd(p, carry, fobs_t)
            if cfg.net == "gru":
                carry = jp.where(end_t[:, None], 0.0, carry)
            else:
                carry = jp.where(end_t, 0.0, carry)
            return carry, v_next

        h_end, next_v = jax.lax.scan(
            f, h0, (batch.obs, batch.final_obs, batch.end)
        )
        not_done = 1.0 - batch.done
        delta = batch.reward + cfg.gamma * not_done * next_v - batch.value

        def backward(gae, x):
            d, nd = x
            adv = d + cfg.gamma * cfg.gae_lambda * nd * gae
            return adv, adv

        _, adv = jax.lax.scan(backward, jp.zeros((n,)), (delta[::-1], not_done[::-1]))
        adv = adv[::-1]
        return adv, adv + batch.value, h_end

    def loss_fn(p, mb):
        def f(carry, obs_t):
            carry, mean, log_std, value = fwd(p, carry, obs_t)
            return carry, (mean, log_std, value)

        _, (mean, log_std, value) = jax.lax.scan(f, mb.h0, mb.obs)
        m = mean.shape[0] * mean.shape[1]
        mean = mean.reshape(m, -1)
        log_std = log_std.reshape(m, -1)
        value = value.reshape(m)
        action = mb.action.reshape(m, -1)
        log_prob_old = mb.log_prob.reshape(m)
        adv = mb.adv.reshape(m)
        target = mb.target.reshape(m)
        value_old = mb.value.reshape(m)

        std = jp.exp(log_std)
        log_prob = gaussian_log_prob(action, mean, std)

        ratio = jp.exp(log_prob - log_prob_old)
        clipped = jp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
        pg_loss = -jp.mean(jp.minimum(ratio * adv, clipped * adv))

        v_clip = value_old + jp.clip(value - value_old, -cfg.clip_eps, cfg.clip_eps)
        v_loss = 0.5 * jp.mean(
            jp.maximum(jp.square(value - target), jp.square(v_clip - target))
        )

        entropy = jp.mean(gaussian_entropy(std))
        approx_kl = jp.mean(log_prob_old - log_prob)
        clip_frac = jp.mean((jp.abs(ratio - 1.0) > cfg.clip_eps).astype(jp.float32))

        loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * entropy
        return loss, dict(
            pg_loss=pg_loss,
            v_loss=v_loss,
            entropy=entropy,
            approx_kl=approx_kl,
            clip_frac=clip_frac,
        )

    def minibatch_step(carry, mb):
        p, ostate = carry
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, mb)
        updates, ostate = optimizer.update(grads, ostate, p)
        p = optax.apply_updates(p, updates)
        metrics["loss"] = loss
        metrics["grad_norm"] = optax.global_norm(grads)
        return (p, ostate), metrics

    def update(p, ostate, batch, adv, target, h0, rng):
        flat = UpdateBatch(
            obs=batch.obs,
            action=batch.action,
            log_prob=batch.log_prob,
            value=batch.value,
            adv=adv,
            target=target,
            h0=h0,
        )

        def epoch(carry, epoch_rng):
            # minibatches are env-slices with the full time dim intact
            # (minibatch BPTT — recurrl-jax pattern)
            idx = jax.random.permutation(epoch_rng, cfg.n_envs)
            # rollout tensors are time-major, whereas h0 is per-env only.
            sh = flat._replace(
                obs=flat.obs[:, idx],
                action=flat.action[:, idx],
                log_prob=flat.log_prob[:, idx],
                value=flat.value[:, idx],
                adv=flat.adv[:, idx],
                target=flat.target[:, idx],
                h0=flat.h0[idx],
            )

            def time_split(x):  # (T, N, ...) -> (mb, T, M, ...)
                y = x.reshape(x.shape[0], cfg.minibatches, -1, *x.shape[2:])
                return y.transpose(1, 0, 2, *range(3, y.ndim))

            mbs = sh._replace(
                h0=sh.h0.reshape(cfg.minibatches, -1, *sh.h0.shape[1:]),
                obs=time_split(sh.obs),
                action=time_split(sh.action),
                log_prob=time_split(sh.log_prob),
                value=time_split(sh.value),
                adv=time_split(sh.adv),
                target=time_split(sh.target),
            )
            return jax.lax.scan(minibatch_step, carry, mbs)

        (p, ostate), metrics = jax.lax.scan(
            epoch, (p, ostate), jax.random.split(rng, cfg.epochs)
        )
        return p, ostate, metrics

    @jax.jit
    def train_step(params, opt_state, env_state, ep_ret, ep_len, carry, rng):
        # rollout_step is defined here so `params` binds to this step's
        # argument (the current policy) — a module-scope closure would
        # silently keep sampling from the initial policy forever
        def rollout_step(carry, _):
            env_state, ep_ret, ep_len, sum_ret, sum_len, n_done, h, rng = carry
            rng, rng_noise = jax.random.split(rng)

            obs = env_state.obs
            h, mean, log_std, value = fwd(params, h, obs)
            std = jp.exp(log_std)
            action = mean + std * jax.random.normal(rng_noise, mean.shape)
            log_prob = gaussian_log_prob(action, mean, std)

            env_state = env_step(env_state, action)

            ends = env_state.done | env_state.info["truncation"]
            ends_f = ends.astype(jp.float32)
            sum_ret = sum_ret + jp.sum(
                jp.where(ends_f > 0, ep_ret + env_state.reward, 0.0)
            )
            sum_len = sum_len + jp.sum(jp.where(ends_f > 0, ep_len + 1.0, 0.0))
            n_done = n_done + jp.sum(ends_f)
            ep_ret = jp.where(ends_f > 0, 0.0, ep_ret + env_state.reward)
            ep_len = jp.where(ends_f > 0, 0.0, ep_len + 1.0)
            # Reset recurrent state at episode boundaries. MLP's dummy
            # carry is per-env 1-D; GRU's belief state has a hidden axis.
            h = jp.where(ends[:, None] if cfg.net == "gru" else ends, 0.0, h)

            transition = Transition(
                obs=obs,
                action=action,
                log_prob=log_prob,
                reward=env_state.reward,
                value=value,
                done=env_state.done.astype(jp.float32),
                end=ends,
                final_obs=env_state.info["final_observation"],
                rewards=env_state.info["rewards"],
                linvel=env_state.info["linvel"],
                base_height=env_state.info["base_height"],
                contact_frac=env_state.info["contact_frac"],
                gstep=env_state.info["gstep"],
                domain=env_state.info["domain"],
            )
            return (
                env_state, ep_ret, ep_len, sum_ret, sum_len, n_done, h, rng
            ), transition

        rng, update_rng = jax.random.split(rng)
        h0 = carry  # carry at unroll start, for update-time recompute
        init = (
            env_state,
            ep_ret,
            ep_len,
            jp.zeros(()),
            jp.zeros(()),
            jp.zeros(()),
            carry,
            rng,
        )
        (env_state, ep_ret, ep_len, sum_ret, sum_len, n_done, h_end, rng), batch = (
            jax.lax.scan(rollout_step, init, None, length=cfg.unroll_length)
        )

        adv, target, h_check = compute_gae(params, h0, batch)
        adv = (adv - jp.mean(adv)) / (jp.std(adv) + 1e-8)

        params, opt_state, m = update(
            params, opt_state, batch, adv, target, h0, update_rng
        )

        # weighted per-term contributions (sum equals the reported reward);
        # ramped terms use their curriculum-scaled effective weight
        dt = baseline.control_dt
        weights = baseline.reward_weights
        s = jp.clip(batch.gstep / baseline.curriculum_steps, 0.0, 1.0)
        ramped = ("feet_clearance", "feet_height")
        per_term = {
            f"rew/{k}": jp.mean(v)
            * weights.get(k, 0.0)
            * (jp.mean(s) if k in ramped else 1.0)
            * dt
            for k, v in batch.rewards.items()
        }

        metrics = dict(
            reward=jp.mean(batch.reward),
            done_rate=jp.mean(batch.done),
            ep_ret=sum_ret / jp.maximum(n_done, 1.0),
            ep_len=sum_len / jp.maximum(n_done, 1.0),
            episodes=n_done,
            linvel=jp.mean(jp.linalg.norm(batch.linvel, axis=-1)),
            base_height=jp.mean(batch.base_height),
            contact_frac=jp.mean(batch.contact_frac),
            mean_abs_action=jp.mean(jp.abs(batch.action)),
            action_std=jp.mean(jp.exp(params["log_std"].value)),
            hidden_norm=jp.mean(jp.abs(h_end)),
            **per_term,
            **{f"dr/{k}": jp.mean(v) for k, v in batch.domain.items()},
            **{k: jp.mean(v) for k, v in m.items()},
        )
        return params, opt_state, env_state, ep_ret, ep_len, h_end, rng, metrics

    total_unrolls = max(cfg.total_steps // (cfg.unroll_length * cfg.n_envs), 1)
    rng = jax.random.PRNGKey(cfg.seed)
    env_state = env_reset(jax.random.split(rng, cfg.n_envs))
    ep_ret = jp.zeros(cfg.n_envs)
    ep_len = jp.zeros(cfg.n_envs)
    carry = init_carry(cfg.n_envs)

    print(f"logdir: {cfg.logdir}")
    print(f"net: {cfg.net}  unroll: {cfg.unroll_length}  ({cfg.unroll_length * baseline.control_dt:.2f} s BPTT window)")
    print(f"{total_unrolls} unrolls x {cfg.unroll_length} steps x {cfg.n_envs} envs")
    print("compiling first train step (this can take a few minutes)...")

    t_start = time.time()
    last_log_t = t_start
    for i in range(total_unrolls):
        params, opt_state, env_state, ep_ret, ep_len, carry, rng, metrics = train_step(
            params, opt_state, env_state, ep_ret, ep_len, carry, rng
        )
        step_count = (i + 1) * cfg.unroll_length * cfg.n_envs

        if (i + 1) % cfg.log_every == 0 or i == 0 or i == total_unrolls - 1:
            m = jax.device_get(metrics)
            now = time.time()
            sps = (
                (cfg.log_every * cfg.unroll_length * cfg.n_envs)
                / max(now - last_log_t, 1e-9)
                if i > 0
                else 0.0
            )
            last_log_t = now
            print(
                f"step {step_count:>12,}  sps {sps:>10,.0f}  "
                f"ep_ret {m['ep_ret']:>8.2f}  ep_len {m['ep_len']:>7.1f}  "
                f"rew {m['reward']:.4f}  vel {m['linvel']:.3f}  "
                f"hgt {m['base_height']:.3f}  con {m['contact_frac']:.2f}  "
                f"std {m['action_std']:.3f}  done {m['done_rate']:.4f}  "
                f"ent {m['entropy']:.3f}  kl {m['approx_kl']:.4f}  "
                f"clip {m['clip_frac']:.3f}  v {m['v_loss']:.4f}  gn {m['grad_norm']:.2f}  "
                f"h {m['hidden_norm']:.3f}",
                flush=True,
            )
            writer.scalars(step_count, {k: float(v) for k, v in m.items()})

        if (i + 1) % cfg.ckpt_every == 0 or i == total_unrolls - 1:
            path = os.path.join(cfg.logdir, f"ckpt_{step_count}.npz")
            save_checkpoint(
                params,
                path,
                dict(
                    net=cfg.net,
                    hidden_size=cfg.hidden_size,
                    gru_hidden=cfg.gru_hidden if cfg.net == "gru" else 0,
                    obs_size=obs_size,
                    action_size=action_size,
                    env_steps=step_count,
                    seed=cfg.seed,
                ),
            )

    print(f"done in {time.time() - t_start:.0f}s — checkpoints in {cfg.logdir}")


def evaluate(ckpt_path, n_envs=32, seed=1234):
    meta = load_meta(ckpt_path)
    step, template, init_carry = build_policy(meta, seed=seed)
    params = load_params_like(template, ckpt_path)

    env = ScoutEnv(cfg=baseline, n_envs=n_envs)
    env_reset = jax.jit(jax.vmap(env.reset))
    env_step = jax.jit(jax.vmap(env.step))

    states = env_reset(jax.random.split(jax.random.PRNGKey(seed), n_envs))
    h = init_carry(n_envs)
    ep_ret = jp.zeros(n_envs)
    ep_len = jp.zeros(n_envs)
    sum_ret = jp.zeros(())
    sum_len = jp.zeros(())
    n_done = jp.zeros(())

    for _ in range(baseline.episode_steps):
        h, mean, _, _ = step(params, h, states.obs)
        states = env_step(states, mean)
        ends = states.done | states.info["truncation"]
        h = jp.where(ends[:, None] if str(meta.get("net", "mlp")) == "gru" else ends, 0.0, h)
        ends_f = ends.astype(jp.float32)
        sum_ret += jp.sum(jp.where(ends_f > 0, ep_ret + states.reward, 0.0))
        sum_len += jp.sum(jp.where(ends_f > 0, ep_len + 1.0, 0.0))
        n_done += jp.sum(ends_f)
        ep_ret = jp.where(ends_f > 0, 0.0, ep_ret + states.reward)
        ep_len = jp.where(ends_f > 0, 0.0, ep_len + 1.0)

    sum_ret, sum_len, n_done = jax.device_get((sum_ret, sum_len, n_done))
    print(f"checkpoint: {ckpt_path}")
    print(f"episodes finished: {int(n_done)} / {n_envs}")
    if n_done > 0:
        print(f"mean return: {float(sum_ret / n_done):.3f}")
        print(f"mean length: {float(sum_len / n_done):.1f}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--steps", type=int, default=50_000_000)
    p.add_argument("--unroll", type=int, default=40)  # >= one stride (0.4 s)
    p.add_argument("--net", choices=["gru", "mlp"], default="gru")
    p.add_argument("--lr", type=float, default=1e-4)  # keep in sync with TrainConfig
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", type=str, default="")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--ckpt-every", type=int, default=250)
    p.add_argument("--eval", type=str, default="")
    return p.parse_args()


def main():
    args = parse_args()
    if args.eval:
        evaluate(args.eval)
        return
    logdir = args.logdir or os.path.join("logs", time.strftime("ppo_%Y%m%d_%H%M%S"))
    cfg = TrainConfig(
        n_envs=args.envs,
        total_steps=args.steps,
        unroll_length=args.unroll,
        net=args.net,
        lr=args.lr,
        seed=args.seed,
        logdir=logdir,
        log_every=args.log_every,
        ckpt_every=args.ckpt_every,
    )
    train(cfg)


if __name__ == "__main__":
    main()
