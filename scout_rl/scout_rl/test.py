import warp as wp

wp.init()
import jax
import jax.numpy as jp

from scout_rl.env import ScoutEnv
from scout_rl.configs.walking import baseline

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

print("\ntesting rollout speed...")
import time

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
