"""PPO training loop for the Scout locomotion environment."""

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
from scout_rl.networks import ActorCritic

LOG_2PI = jp.log(2.0 * jp.pi)


class Transition(NamedTuple):
    obs: jax.Array  # (T, N, obs)
    action: jax.Array  # (T, N, act)
    log_prob: jax.Array  # (T, N)
    reward: jax.Array  # (T, N)
    value: jax.Array  # (T, N)
    done: jax.Array  # (T, N)
    final_obs: jax.Array  # (T, N, obs)
    rewards: dict  # per-term raw rewards, each (T, N)
    linvel: jax.Array  # (T, N, 3) base-frame velocity
    base_height: jax.Array  # (T, N)
    contact_frac: jax.Array  # (T, N)
    gstep: jax.Array  # (T, N) global curriculum step
    domain: dict  # per-env domain draws, each (T, N)


class UpdateBatch(NamedTuple):
    obs: jax.Array  # (M, obs)
    action: jax.Array  # (M, act)
    log_prob: jax.Array  # (M,)
    value: jax.Array  # (M,)
    adv: jax.Array  # (M,)
    target: jax.Array  # (M,)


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


def train(cfg: TrainConfig):
    os.makedirs(cfg.logdir, exist_ok=True)
    writer = TBWriter(cfg.logdir)

    env = ScoutEnv(cfg=baseline, n_envs=cfg.n_envs)
    obs_size, action_size = env.obs_size, env.action_size
    n_samples = cfg.unroll_length * cfg.n_envs
    assert n_samples % cfg.minibatches == 0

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

    def fwd(p, obs):
        return nnx.merge(graphdef, p)(obs)

    def compute_gae(p, batch):
        t, n = batch.reward.shape
        next_v = fwd(p, batch.final_obs.reshape(t * n, obs_size))[2].reshape(t, n)
        not_done = 1.0 - batch.done
        delta = batch.reward + cfg.gamma * not_done * next_v - batch.value

        def backward(gae, x):
            d, nd = x
            adv = d + cfg.gamma * cfg.gae_lambda * nd * gae
            return adv, adv

        _, adv = jax.lax.scan(backward, jp.zeros((n,)), (delta[::-1], not_done[::-1]))
        adv = adv[::-1]
        return adv, adv + batch.value

    def loss_fn(p, mb):
        mean, log_std, value = fwd(p, mb.obs)
        std = jp.exp(log_std)
        log_prob = gaussian_log_prob(mb.action, mean, std)

        ratio = jp.exp(log_prob - mb.log_prob)
        clipped = jp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
        pg_loss = -jp.mean(jp.minimum(ratio * mb.adv, clipped * mb.adv))

        v_clip = mb.value + jp.clip(value - mb.value, -cfg.clip_eps, cfg.clip_eps)
        v_loss = 0.5 * jp.mean(
            jp.maximum(jp.square(value - mb.target), jp.square(v_clip - mb.target))
        )

        entropy = jp.mean(gaussian_entropy(std))
        approx_kl = jp.mean(mb.log_prob - log_prob)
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

    def update(p, ostate, batch, adv, target, rng):
        flat = UpdateBatch(
            obs=batch.obs.reshape(n_samples, obs_size),
            action=batch.action.reshape(n_samples, action_size),
            log_prob=batch.log_prob.reshape(n_samples),
            value=batch.value.reshape(n_samples),
            adv=adv.reshape(n_samples),
            target=target.reshape(n_samples),
        )

        def epoch(carry, epoch_rng):
            idx = jax.random.permutation(epoch_rng, n_samples)
            shuffled = jax.tree_util.tree_map(lambda x: x[idx], flat)
            mbs = jax.tree_util.tree_map(
                lambda x: x.reshape(
                    cfg.minibatches, n_samples // cfg.minibatches, *x.shape[1:]
                ),
                shuffled,
            )
            return jax.lax.scan(minibatch_step, carry, mbs)

        (p, ostate), metrics = jax.lax.scan(
            epoch, (p, ostate), jax.random.split(rng, cfg.epochs)
        )
        return p, ostate, metrics

    @jax.jit
    def train_step(params, opt_state, env_state, ep_ret, ep_len, rng):
        # rollout_step is defined here so `params` binds to this step's
        # argument (the current policy) — a module-scope closure would
        # silently keep sampling from the initial policy forever
        def rollout_step(carry, _):
            env_state, ep_ret, ep_len, sum_ret, sum_len, n_done, rng = carry
            rng, rng_noise = jax.random.split(rng)

            obs = env_state.obs
            mean, log_std, value = fwd(params, obs)
            std = jp.exp(log_std)
            action = mean + std * jax.random.normal(rng_noise, mean.shape)
            log_prob = gaussian_log_prob(action, mean, std)

            env_state = env_step(env_state, action)

            ends = (env_state.done | env_state.info["truncation"]).astype(
                jp.float32
            )
            sum_ret = sum_ret + jp.sum(
                jp.where(ends > 0, ep_ret + env_state.reward, 0.0)
            )
            sum_len = sum_len + jp.sum(jp.where(ends > 0, ep_len + 1.0, 0.0))
            n_done = n_done + jp.sum(ends)
            ep_ret = jp.where(ends > 0, 0.0, ep_ret + env_state.reward)
            ep_len = jp.where(ends > 0, 0.0, ep_len + 1.0)

            transition = Transition(
                obs=obs,
                action=action,
                log_prob=log_prob,
                reward=env_state.reward,
                value=value,
                done=env_state.done.astype(jp.float32),
                final_obs=env_state.info["final_observation"],
                rewards=env_state.info["rewards"],
                linvel=env_state.info["linvel"],
                base_height=env_state.info["base_height"],
                contact_frac=env_state.info["contact_frac"],
                gstep=env_state.info["gstep"],
                domain=env_state.info["domain"],
            )
            return (env_state, ep_ret, ep_len, sum_ret, sum_len, n_done, rng), transition

        rng, update_rng = jax.random.split(rng)
        carry = (
            env_state,
            ep_ret,
            ep_len,
            jp.zeros(()),
            jp.zeros(()),
            jp.zeros(()),
            rng,
        )
        (env_state, ep_ret, ep_len, sum_ret, sum_len, n_done, rng), batch = (
            jax.lax.scan(rollout_step, carry, None, length=cfg.unroll_length)
        )

        adv, target = compute_gae(params, batch)
        adv = (adv - jp.mean(adv)) / (jp.std(adv) + 1e-8)

        params, opt_state, m = update(params, opt_state, batch, adv, target, update_rng)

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
            **per_term,
            **{f"dr/{k}": jp.mean(v) for k, v in batch.domain.items()},
            **{k: jp.mean(v) for k, v in m.items()},
        )
        return params, opt_state, env_state, ep_ret, ep_len, rng, metrics

    total_unrolls = max(cfg.total_steps // (cfg.unroll_length * cfg.n_envs), 1)
    rng = jax.random.PRNGKey(cfg.seed)
    env_state = env_reset(jax.random.split(rng, cfg.n_envs))
    ep_ret = jp.zeros(cfg.n_envs)
    ep_len = jp.zeros(cfg.n_envs)

    print(f"logdir: {cfg.logdir}")
    print(f"{total_unrolls} unrolls x {cfg.unroll_length} steps x {cfg.n_envs} envs")
    print("compiling first train step (this can take a few minutes)...")

    t_start = time.time()
    last_log_t = t_start
    for i in range(total_unrolls):
        params, opt_state, env_state, ep_ret, ep_len, rng, metrics = train_step(
            params, opt_state, env_state, ep_ret, ep_len, rng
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
                f"clip {m['clip_frac']:.3f}  v {m['v_loss']:.4f}  gn {m['grad_norm']:.2f}",
                flush=True,
            )
            writer.scalars(step_count, {k: float(v) for k, v in m.items()})

        if (i + 1) % cfg.ckpt_every == 0 or i == total_unrolls - 1:
            path = os.path.join(cfg.logdir, f"ckpt_{step_count}.npz")
            save_checkpoint(
                params,
                path,
                dict(
                    hidden_size=cfg.hidden_size,
                    obs_size=obs_size,
                    action_size=action_size,
                    env_steps=step_count,
                    seed=cfg.seed,
                ),
            )

    print(f"done in {time.time() - t_start:.0f}s — checkpoints in {cfg.logdir}")


def evaluate(ckpt_path, n_envs=32, seed=1234):
    with np.load(ckpt_path) as f:
        meta = {k.split("/", 1)[1]: int(f[k]) for k in f.files if k.startswith("meta/")}
    env = ScoutEnv(cfg=baseline, n_envs=n_envs)
    model = ActorCritic(
        meta["obs_size"],
        meta["action_size"],
        meta["hidden_size"],
        rngs=nnx.Rngs(seed),
    )
    graphdef, template = nnx.split(model)
    params = load_params_like(template, ckpt_path)

    def fwd(p, obs):
        return nnx.merge(graphdef, p)(obs)

    env_reset = jax.jit(jax.vmap(env.reset))
    env_step = jax.jit(jax.vmap(env.step))

    states = env_reset(jax.random.split(jax.random.PRNGKey(seed), n_envs))
    ep_ret = jp.zeros(n_envs)
    ep_len = jp.zeros(n_envs)
    sum_ret = jp.zeros(())
    sum_len = jp.zeros(())
    n_done = jp.zeros(())

    for _ in range(baseline.episode_steps):
        mean, _, _ = fwd(params, states.obs)
        states = env_step(states, mean)
        ends = (states.done | states.info["truncation"]).astype(jp.float32)
        sum_ret += jp.sum(jp.where(ends > 0, ep_ret + states.reward, 0.0))
        sum_len += jp.sum(jp.where(ends > 0, ep_len + 1.0, 0.0))
        n_done += jp.sum(ends)
        ep_ret = jp.where(ends > 0, 0.0, ep_ret + states.reward)
        ep_len = jp.where(ends > 0, 0.0, ep_len + 1.0)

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
    p.add_argument("--unroll", type=int, default=20)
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
        lr=args.lr,
        seed=args.seed,
        logdir=logdir,
        log_every=args.log_every,
        ckpt_every=args.ckpt_every,
    )
    train(cfg)


if __name__ == "__main__":
    main()
