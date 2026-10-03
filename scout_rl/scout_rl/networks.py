"""Actor-critic networks for Scout locomotion PPO."""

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


class GruActorCritic(nnx.Module):
    """GRU-trunk actor-critic with a learned diagonal-Gaussian std.

    The recurrent trunk is a belief state: from observation history it
    can estimate what isn't instrumented (lateral velocity, gait phase
    error) and carry rhythm information — Lee-et-al-style belief
    encoding with Mini-Pupper-style CPG capacity. One step:
    (carry, obs) -> (carry, mean, log_std, value).
    """

    def __init__(
        self,
        obs_size,
        action_size,
        hidden_size=256,
        gru_hidden=128,
        rngs=None,
    ):
        rngs = rngs or nnx.Rngs(0)
        self.gru = nnx.GRUCell(
            in_features=obs_size, hidden_features=gru_hidden, rngs=rngs
        )
        hidden_init = jax.nn.initializers.orthogonal(jp.sqrt(2.0))

        self.actor_1 = nnx.Linear(
            gru_hidden, hidden_size, kernel_init=hidden_init, rngs=rngs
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
        self.log_std = nnx.Param(jp.zeros((action_size,)))

        self.critic_1 = nnx.Linear(
            gru_hidden, hidden_size, kernel_init=hidden_init, rngs=rngs
        )
        self.critic_2 = nnx.Linear(
            hidden_size, hidden_size, kernel_init=hidden_init, rngs=rngs
        )
        self.critic_out = nnx.Linear(hidden_size, 1, rngs=rngs)

    def initial_carry(self, batch_size: int) -> jax.Array:
        return jp.zeros((batch_size, self.gru.hidden_features))

    def __call__(self, carry, obs):
        carry, h = self.gru(carry, obs)

        a = jp.tanh(self.actor_1(h))
        a = jp.tanh(self.actor_2(a))
        mean = self.actor_mean(a)

        v = jp.tanh(self.critic_1(h))
        v = jp.tanh(self.critic_2(v))
        value = self.critic_out(v)[..., 0]

        return carry, mean, jp.broadcast_to(self.log_std.value, mean.shape), value
