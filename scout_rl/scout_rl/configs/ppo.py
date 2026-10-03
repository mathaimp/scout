from dataclasses import dataclass


@dataclass
class TrainConfig:
    # parallelism / total work
    n_envs: int = 4096
    total_steps: int = 50_000_000  # env steps summed over all envs

    # ppo
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 1e-3
    value_coef: float = 0.5
    epochs: int = 3  # cooled from 5: clip_frac 0.43 indicated update thrashing
    minibatches: int = 32
    lr: float = 1e-4  # cooled from 3e-4: approx_kl ran ~0.04, target ~0.01
    max_grad_norm: float = 1.0

    # network — GRU default (belief state + CPG capacity, v9); the BPTT
    # window must span a full stride (0.4 s at 100 Hz) for the recurrence
    # to encode phase
    net: str = "gru"
    hidden_size: int = 256
    gru_hidden: int = 128
    unroll_length: int = 40

    # logging / checkpoints
    logdir: str = ""  # empty -> logs/ppo_<timestamp>
    log_every: int = 5  # unrolls between TB writes / progress lines
    ckpt_every: int = 250  # unrolls between checkpoints
    seed: int = 0
