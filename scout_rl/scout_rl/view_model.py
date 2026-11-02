"""Look at the robot model: held still in mid-air at the stand pose, no physics.

    python -m scout_rl.view_model              # visuals + foot collision caps
    python -m scout_rl.view_model --collision  # also the box collision geoms
    python -m scout_rl.view_model --terrain [--level 9]  # on the training terrain, above a tile of that level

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
import numpy as np

from scout_rl import constants as C
from scout_rl.loco.play import _preload_nix_gl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument(
        "--collision", action="store_true", help="also show the box collision geoms (group 3)"
    )
    p.add_argument("--height", type=float, default=0.35, help="base height above the ground (m)")
    p.add_argument(
        "--terrain",
        action="store_true",
        help="the training terrain (sim/terrain.py) instead of the plane",
    )
    p.add_argument(
        "--level",
        type=int,
        default=None,
        help="difficulty row to hover over with --terrain (default: top)",
    )
    args = p.parse_args()

    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ.setdefault("MUJOCO_GL", "glx")
    _preload_nix_gl()

    x = y = ground = 0.0
    if args.terrain:
        from scout_rl.sim.config import TerrainConfig
        from scout_rl.sim.terrain import Terrain

        cfg = TerrainConfig()
        terrain = Terrain(cfg)
        m = terrain.build_model()
        level = cfg.levels - 1 if args.level is None else args.level
        k = np.flatnonzero(terrain.tiles["level"] == level)[0]
        (x, y), ground = terrain.tiles["centre"][k], terrain.tiles["ground"][k]
        print(
            f"level {level} tile at ({x:.1f}, {y:.1f}); {cfg.levels} levels x {cfg.copies} tiles of {cfg.tile} m"
        )
    else:
        m = mujoco.MjModel.from_xml_path(C.SCENE_XML)
    d = mujoco.MjData(m)
    d.qpos[:] = m.key_qpos[0]
    d.qpos[:3] = [x, y, ground + args.height]
    mujoco.mj_forward(m, d)  # kinematics only; nothing is ever stepped

    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.opt.geomgroup[4] = 1  # foot caps
        viewer.opt.geomgroup[3] = int(args.collision)
        viewer.cam.lookat[:] = d.qpos[:3]
        viewer.cam.distance = 3.0 if args.terrain else 0.8
        print(__doc__, flush=True)
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.03)


if __name__ == "__main__":
    main()
