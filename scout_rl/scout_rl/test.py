import time
import types

import warp as wp

wp.init()
import jax
import jax.numpy as jp

from scout_rl import observations as obs_fn
from scout_rl import rewards as rew_fn
from scout_rl import termination as term_fn
from scout_rl.configs.walking import baseline
from scout_rl.env import ScoutEnv


def check_feet_air_time_reward():
    # swing of 0.3s ending in touchdown with nonzero command
    air_time = jp.array([0.3, 0.0, 0.0, 0.0])
    first_contact = jp.array([1.0, 0.0, 0.0, 0.0])
    command = jp.array([0.5, 0.0, 0.0])
    reward = rew_fn.feet_air_time(air_time, first_contact, command)
    expected = jp.clip(0.3 - 0.1, 0.0, 0.5 - 0.1)
    assert jp.allclose(reward, expected), f"{reward} != {expected}"
    print("feet_air_time reward check ok")


def check_local_linvel():
    # yawed 90 degrees: world x velocity is base -y (lateral) velocity
    yaw = jp.pi / 2
    rot = jp.array(
        [
            [jp.cos(yaw), -jp.sin(yaw), 0.0],
            [jp.sin(yaw), jp.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    data = types.SimpleNamespace(
        site_xmat=rot.reshape(1, 9), sensordata=jp.array([1.0, 0.0, 0.0])
    )
    local = obs_fn.get_local_linvel(data, 0, jp.array([0, 1, 2]))
    assert jp.allclose(local, jp.array([0.0, -1.0, 0.0]), atol=1e-6), local
    print("local linvel frame check ok")


def check_fallen_threshold():
    # gravity z is -cos(tilt); fallen past cfg.max_base_tilt
    max_tilt = baseline.max_base_tilt
    boundary = -jp.cos(max_tilt)
    upright = jp.array([0.0, 0.0, -1.0])
    tilted_past = jp.array([0.0, jp.sin(max_tilt), boundary + 1e-6])
    tilted_inside = jp.array([0.0, jp.sin(max_tilt), boundary - 1e-6])
    assert not term_fn.fallen(upright, max_tilt)
    assert term_fn.fallen(tilted_past, max_tilt)
    assert not term_fn.fallen(tilted_inside, max_tilt)
    print("fallen threshold check ok")


def main():
    check_feet_air_time_reward()
    check_local_linvel()
    check_fallen_threshold()

    env = ScoutEnv(cfg=baseline, n_envs=4 * 1024)

    print("testing single env...")
    rng = jax.random.PRNGKey(0)

    state = env.reset(rng)
    print("reset ok")
    print("  obs shape:  ", state.obs.shape)
    print("  reward:     ", state.reward)
    print("  done:       ", state.done)
    print("  command:    ", state.info["command"])

    # step with zero action
    action = jp.zeros(env.action_size)
    state = env.step(state, action)
    print("step ok")
    print("  obs shape:  ", state.obs.shape)
    print("  reward:     ", state.reward)
    print("  done:       ", state.done)

    print("\ntesting vmapped env...")
    n_envs = 1024 * 4

    reset_fn = jax.jit(jax.vmap(env.reset))
    step_fn = jax.jit(jax.vmap(env.step))

    rngs = jax.random.split(rng, n_envs)
    states = reset_fn(rngs)
    print("vmapped reset ok")
    print("  obs shape:  ", states.obs.shape)  # should be (4096, 49)

    actions = jp.zeros((n_envs, env.action_size))
    states = step_fn(states, actions)
    print("vmapped step ok")
    print("  obs shape:  ", states.obs.shape)
    print("  reward mean:", jp.mean(states.reward))
    print("  done sum:   ", jp.sum(states.done))

    print("\ntesting auto-reset...")
    states = reset_fn(rngs)
    steps = []
    done_count = 0
    trunc_count = 0
    for _ in range(baseline.episode_steps + 10):
        states = step_fn(states, actions)
        steps.append(states.info["step"])
        done_count += int(jp.sum(states.done))
        trunc_count += int(jp.sum(states.info["truncation"]))

    steps = jp.stack(steps)
    print(f"  episode ends (done):  {done_count}")
    print(f"  episode ends (trunc): {trunc_count}")
    print(f"  step counter range:   [{int(jp.min(steps))}, {int(jp.max(steps))}]")
    assert done_count + trunc_count > 0, "no episode ended"
    assert jp.max(steps) <= baseline.episode_steps, "step counter exceeded limit"
    assert not jp.any(jp.isnan(states.obs)), "obs NaN after auto-reset"
    print("auto-reset check ok")

    print("\ntesting rollout speed...")
    # warmup
    states = reset_fn(rngs)
    states = step_fn(states, actions)
    states.obs.block_until_ready()

    # time 100 steps
    start = time.time()
    for _ in range(100):
        states = step_fn(states, actions)
    states.obs.block_until_ready()
    elapsed = time.time() - start

    steps_per_sec = (100 * n_envs) / elapsed
    print(f"  steps/sec: {steps_per_sec:,.0f}")
    print(f"  time per step: {elapsed / 100 * 1000:.2f} ms")


if __name__ == "__main__":
    main()
