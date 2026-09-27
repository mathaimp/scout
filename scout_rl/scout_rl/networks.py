"""Actor-critic network for Scout locomotion PPO."""

import jax
import jax.numpy as jp
from flax import nnx


class ActorCritic(nnx.Module):
    """Separate policy and value MLPs with a learned diagonal-Gaussian std."""

    def __init__(self, obs_size, action_size, hidden_size=256, rngs=None):
        rngs = rngs or nnx.Rngs(0)
        hidden_init = jax.nn.initializers.orthogonal(jp.sqrt(2.0))

        self.actor_1 = nnx.Linear(
            obs_size, hidden_size, kernel_init=hidden_init, rngs=rngs
        )
        self.actor_2 = nnx.Linear(
            hidden_size, hidden_size, kernel_init=hidden_init, rngs=rngs
        )
        self.actor_mean = nnx.Linear(
            hidden_size,
            action_size,
            kernel_init=jax.nn.initializers.orthogonal(0.01),
            rngs=rngs,
        )
        # std ~1.0: broad exploration so advantage-action correlations
        # have diverse velocity samples to learn from
        self.log_std = nnx.Param(jp.zeros((action_size,)))

        self.critic_1 = nnx.Linear(
            obs_size, hidden_size, kernel_init=hidden_init, rngs=rngs
        )
        self.critic_2 = nnx.Linear(
            hidden_size, hidden_size, kernel_init=hidden_init, rngs=rngs
        )
        self.critic_out = nnx.Linear(hidden_size, 1, rngs=rngs)

    def __call__(self, obs):
        a = jp.tanh(self.actor_1(obs))
        a = jp.tanh(self.actor_2(a))
        mean = self.actor_mean(a)

        v = jp.tanh(self.critic_1(obs))
        v = jp.tanh(self.critic_2(v))
        value = self.critic_out(v)[..., 0]

        return mean, self.log_std.value, value
