from typing import Any
import jax
from mujoco import mjx
from typing import NamedTuple


class State(NamedTuple):
    data: mjx.Data  # MJX physics state
    obs: jax.Array  # observation vector seen by policy
    reward: jax.Array  # scalar reward
    done: jax.Array  # episode termination flag
    info: dict[str, Any]  # command, last_action, step, rng, metrics
