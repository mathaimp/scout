"""Look at the robot model: held still in mid-air at the stand pose, no physics.

    python -m scout_rl.view_model              # visuals + foot collision caps
    python -m scout_rl.view_model --collision  # also the box collision geoms

Orbit with the mouse (left drag rotate, right drag pan, scroll zoom).
Geom groups (toggle with the number keys in the viewer):
  1-2  visual meshes            3  box collision geoms (legs, body)
  4    foot collision caps (translucent blue: what the feet collide with)
Press H to see convex hulls of the mesh geoms (what MuJoCo actually uses).
"""

import argparse
import os
import time

import mujoco
import mujoco.viewer

from scout_rl import constants as C
from scout_rl.loco.play import _preload_nix_gl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--collision", action="store_true", help="also show the box collision geoms (group 3)")
    p.add_argument("--height", type=float, default=0.35, help="base height in the air (m)")
    args = p.parse_args()

    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ.setdefault("MUJOCO_GL", "glx")
    _preload_nix_gl()

    m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    d.qpos[:] = m.key_qpos[0]
    d.qpos[2] = args.height
    mujoco.mj_forward(m, d)  # kinematics only; nothing is ever stepped

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.opt.geomgroup[4] = 1  # foot caps
        viewer.opt.geomgroup[3] = int(args.collision)
        viewer.cam.lookat[:] = d.qpos[:3]
        viewer.cam.distance = 0.8
        print(__doc__, flush=True)
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.03)


if __name__ == "__main__":
    main()
