"""Phase-2 networks (pure JAX): estimator + actor, privileged critic.

    actor input  = normalize(history obs) ++ stop_grad(estimator(history))
    estimator    -> [base velocity (3), foot contacts (4), height (1)]
    critic input = normalize(privileged obs)

The estimator is trained supervised in sim (concurrent state estimation);
on the robot it is part of the deployed actor and needs only IMU history.
"""

import json

import jax
import jax.numpy as jp
import numpy as np


# ------------------------------------------------------------------ MLP
def mlp_init(rng, sizes, out_scale=1.0):
    params = []
    keys = jax.random.split(rng, len(sizes) - 1)
    for i, (k, n_in, n_out) in enumerate(zip(keys, sizes[:-1], sizes[1:], strict=True)):
        last = i == len(sizes) - 2
        gain = out_scale if last else jp.sqrt(2.0)
        w = jax.nn.initializers.orthogonal(gain)(k, (n_in, n_out))
        params.append({"w": w, "b": jp.zeros(n_out)})
    return params


def mlp_apply(params, x):
    for layer in params[:-1]:
        x = jax.nn.elu(x @ layer["w"] + layer["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


# ------------------------------------------------------------------ normalizer
def norm_init(size):
    return {"mean": jp.zeros(size), "var": jp.ones(size), "count": jp.array(1e-4)}


def norm_update(stats, x):
    """Batched Welford/Chan update with x of shape (..., size)."""
    x = x.reshape(-1, x.shape[-1])
    b_mean, b_var, b_n = jp.mean(x, 0), jp.var(x, 0), x.shape[0]
    n = stats["count"] + b_n
    delta = b_mean - stats["mean"]
    mean = stats["mean"] + delta * b_n / n
    m2 = stats["var"] * stats["count"] + b_var * b_n + jp.square(delta) * stats["count"] * b_n / n
    return {"mean": mean, "var": m2 / n, "count": n}


def norm_apply(stats, x, clip=5.0):
    return jp.clip((x - stats["mean"]) / jp.sqrt(stats["var"] + 1e-8), -clip, clip)


# ------------------------------------------------------------------ model
def init_params(rng, obs_size, critic_size, action_size, est_size, ppo):
    k = jax.random.split(rng, 3)
    return {
        "est": mlp_init(k[0], (obs_size, *ppo.est_hidden, est_size)),
        "actor": mlp_init(k[1], (obs_size + est_size, *ppo.actor_hidden, action_size), 0.01),
        "critic": mlp_init(k[2], (critic_size, *ppo.critic_hidden, 1), 1.0),
        "log_std": jp.full(action_size, jp.log(ppo.init_std)),
    }


def actor_forward(params, norm, obs):
    """-> (action mean, estimator output)."""
    x = norm_apply(norm["actor"], obs)
    est = mlp_apply(params["est"], x)
    mean = mlp_apply(params["actor"], jp.concatenate([x, jax.lax.stop_gradient(est)], -1))
    return mean, est


def critic_forward(params, norm, critic_obs):
    return mlp_apply(params["critic"], norm_apply(norm["critic"], critic_obs))[..., 0]


# ------------------------------------------------------------------ checkpoints
def _flatten(tree, prefix=""):
    out = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            out.update(_flatten(v, f"{prefix}{k}/"))
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            out.update(_flatten(v, f"{prefix}{i}/"))
    else:
        out[prefix[:-1]] = np.asarray(tree)
    return out


def _unflatten(flat):
    root = {}
    for key, v in flat.items():
        node, parts = root, key.split("/")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = jp.asarray(v)

    def fix(n):  # dicts with all-digit keys -> lists
        if isinstance(n, dict):
            if n and all(k.isdigit() for k in n):
                return [fix(n[str(i)]) for i in range(len(n))]
            return {k: fix(v) for k, v in n.items()}
        return n

    return fix(root)


def save(path, params, norm, meta: dict):
    arrays = {f"params/{k}": v for k, v in _flatten(params).items()}
    arrays.update({f"norm/{k}": v for k, v in _flatten(norm).items()})
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez(path, **arrays)


def load(path):
    with np.load(path) as f:
        params = _unflatten({k[7:]: f[k] for k in f.files if k.startswith("params/")})
        norm = _unflatten({k[5:]: f[k] for k in f.files if k.startswith("norm/")})
        meta = json.loads(str(f["meta"]))
    return params, norm, meta


def load_actor(path):
    """Deterministic deployable policy: actor obs (..., H*38) -> action."""
    params, norm, _ = load(path)

    @jax.jit
    def policy(obs):
        return actor_forward(params, norm, obs)[0]

    return policy
