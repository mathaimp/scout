"""Debug the heading-hold loop internals during a forward walk."""

import jax
import jax.numpy as jp
import warp as wp

wp.init()

from scout_rl.configs.walking import baseline
from scout_rl.env import ScoutEnv
from scout_rl import gait as gait_fn


def q2y(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return jp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    import sys
    from dataclasses import replace

    if len(sys.argv) > 1 and sys.argv[1] == "off":
        cfg = replace(baseline, yaw_hold_kp=0.0, yaw_hold_ki=0.0)
        print("# corrector DISABLED")
    else:
        cfg = baseline
        print("# corrector enabled")

    N = 1024
    env = ScoutEnv(cfg=cfg, n_envs=N)
    reset = jax.jit(jax.vmap(env.reset))
    step = jax.jit(jax.vmap(env.step))
    rngs = jax.random.split(jax.random.PRNGKey(0), N)

    if len(sys.argv) > 2:
        cmd = [float(v) for v in sys.argv[2].split(",")]
    else:
        cmd = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]

    st = reset(rngs)
    c = jp.broadcast_to(jp.asarray(cmd), (N, 6))
    st.info["command"] = c
    for t in range(2000):
        st = step(st, jp.zeros((N, env.action_size)))
        st.info["command"] = c
        if t % 200 == 199:
            yaw = q2y(st.data.qpos[:, 3:7])
            err = gait_fn.wrap_to_pi(yaw - st.info["yaw_ref"])
            gyro = st.data.sensordata[:, env._gyro_idx][:, 2]

            def m(a):
                return float(jax.device_get(jp.mean(a)))

            print(
                f"t={t+1:4d}  yaw={m(yaw):+.4f}  ref={m(st.info['yaw_ref']):+.4f}  "
                f"err={m(err):+.4f}  integ={m(st.info['yaw_integ']):+.4f}  "
                f"dfilt={m(st.info['yaw_dfilt']):+.4f}  gyro_z={m(gyro):+.4f}  "
                f"acc={m(st.info['yaw_acc']):+.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
