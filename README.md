# Scout

Scout is a small quadruped (about 3 kg, 12 hobby servos) that walks with a learned policy. This
repo holds the robot model, the reinforcement-learning code, the ROS 2 Jazzy packages that run
the policy in Gazebo, and the ESP32 firmware for the real robot.

The servos report neither position nor torque. The policy therefore works from the IMU and its
own past commands only, and training simulates what makes cheap servos hard to control: command
delay, deadband, backlash and limited torque.

## Status

| Part | State |
|---|---|
| Walking on flat ground (MuJoCo, Gazebo) | works: 0.6 m/s forward, 0.4 m/s back, 0.3 m/s sideways, 0.8 rad/s turning |
| Lidar odometry and Nav2 in Gazebo | works, without a map |
| World-model training (`scout_rl/wm`) | experimental, flat ground only |
| Real robot | stands up and lies down; walking is not connected yet |

## How it works

The policy does not move the joints directly. Fifty times a second it adjusts a trot generator
(step frequency, step height and an offset for each foot). Inverse kinematics turns the foot
paths into servo targets at 500 Hz. With zero policy output, the plain trot remains.

```
gamepad --> scout_teleop --+
                           +--> twist_mux --> /cmd_vel --> loco_node --> /joint_targets --> Gazebo
Nav2 (scout_nav) ----------+                      /imu -------^
```

`loco_node` runs the same controller code as training (`scout_rl/loco/runtime.py`).

## Packages

| Folder | Contents |
|---|---|
| `scout_rl` | simulator (MuJoCo MJX), policy training, evaluation and stress tests |
| `scout_control` | `loco_node` (runs the policy) and the adapter that feeds Gazebo |
| `scout_teleop` | gamepad control |
| `scout_gazebo` | Gazebo worlds, sensor bridges, joint controllers |
| `scout_nav` | lidar-inertial odometry (RKO-LIO) and Nav2 configuration |
| `scout_description` | robot model (URDF/xacro), optional RealSense D455 and Livox Mid-360 |
| `scout_hardware` | pose commands for the real robot |
| `scout_msgs` | joint target and locomotion mode messages |
| `livox_gz_sim` | Livox lidar simulation for Gazebo (git submodule) |
| `firmware` | ESP32 programs (PlatformIO, not built by colcon) |

## Setup

You need 64-bit x86 Linux, [pixi](https://pixi.sh), and an NVIDIA GPU for training. ROS 2, Gazebo
and all other dependencies come from pixi. The setup is developed on NixOS, where `flake.nix` and
`.envrc` provide pixi and the GPU driver libraries; other distributions are untested.

1. Clone into the `src` folder of a colcon workspace. The build expects this layout.

   ```
   mkdir -p scout_ws/src && cd scout_ws/src
   git clone --recurse-submodules git@github.com:mathaimp/scout.git
   cd scout
   ```

2. Enter the environment: `direnv allow` (Nix with direnv) or `pixi shell`.

3. Build, then re-enter the environment (`direnv reload`, or leave and rerun `pixi shell`) so that
   it picks up the built packages.

   ```
   pixi run build
   ```

All commands below run inside this environment.

**Trained policies are not in git.** `sim.launch.py` and `play` load the checkpoint named by
`DEFAULT_POLICY` in `scout_rl/scout_rl/constants.py` unless you give another one. On a fresh clone,
copy a checkpoint to that path or [train one](#training) and pass it with `ckpt:=` or `--ckpt`.

## Simulation in Gazebo

```
ros2 launch scout_description description.launch.py    # robot model in RViz, no physics
ros2 launch scout_control sim.launch.py                # Gazebo, policy and gamepad
```

Options of `sim.launch.py`:

| Option | Default | Meaning |
|---|---|---|
| `ckpt:=PATH` | default policy | checkpoint, absolute or relative to `scout_rl/` |
| `world:=depot.world` | `empty.world` | a file in `scout_gazebo/worlds`; the depot is downloaded on first use |
| `lidar:=true` | `false` | add the Livox Mid-360 |
| `camera:=true` | `false` | add the RealSense D455 |
| `gui:=false` | `true` | run without the Gazebo window |
| `joy:=false` | `true` | run without the gamepad nodes |

Gamepad (Xbox layout):

| Control | Action |
|---|---|
| A | start walking mode |
| Left stick / right stick | move / turn |
| B (hold) | stand still |
| X | emergency stop |
| Start | back to standby, also after an emergency stop |
| Y | heading hold on or off |
| LB / RB | slower / faster |

Without a gamepad, switch to walking mode and send velocities on the topic Nav2 uses:

```
ros2 topic pub --once /loco/mode_request scout_msgs/msg/LocoMode "{mode: 1, heading_hold: true}"
ros2 topic pub -r 10 /nav/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}}"
```

### Navigation

Run each command in its own terminal. Start the odometry while the robot stands still.

```
ros2 launch scout_control sim.launch.py lidar:=true world:=depot.world
ros2 launch scout_nav odometry.launch.py
ros2 launch scout_nav nav2.launch.py rviz:=true
```

Switch to walking mode (A, or the mode request above), then set a goal in RViz with "Nav2 Goal".
The gamepad overrides Nav2 while a stick or B is in use.

## Training

Run these from the `scout_rl/` folder. Checkpoints go to `checkpoints/<run>/`, logs to
`logs/<run>/`. Every tool explains its options with `--help`, and in more detail at the top of its
source file.

```
python -m scout_rl.loco.train --name my_run                      # PPO on flat ground
python -m scout_rl.loco.train --name my_run --terrain            # PPO on rough terrain
python -m scout_rl.loco.train --name my_run --init CHECKPOINT    # continue from a policy
```

Metrics go to Weights & Biases; `--wandb-mode disabled` turns that off.

```
python -m scout_rl.loco.play --ckpt CHECKPOINT       # drive it in the MuJoCo viewer
python -m scout_rl.loco.evaluate --ckpt CHECKPOINT   # tracking, falls, smoothness
python -m scout_rl.loco.stress --ckpt CHECKPOINT     # conditions beyond the training range
python -m scout_rl.loco.diag stand CHECKPOINT        # why it behaves as it does
python -m scout_rl.loco.scoreboard --ckpt CHECKPOINT # pass or fail: smooth walking, exact turning
```

### World-model training (experimental)

Instead of PPO's trial and error, this learns a neural model of the simulated robot and improves
the policy by following the gradient of the reward through it. It starts from an existing
checkpoint, and the result loads in all the tools above.

```
python -m scout_rl.wm.fit --ckpt CHECKPOINT                  # how accurate is the model?
python -m scout_rl.wm.train --name my_wm --init CHECKPOINT   # improve the policy
```

`--set section.name=value` changes any gait, command, steering or reward setting for the run, for
example `--set rewards.ang_vel_xy=-6`. The run saves its settings next to its checkpoints, and
every tool reads the gait and steering from there.

On a 4 GB GPU, set `XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.65` for
`wm.train`, and run one GPU job at a time.

## Real robot

The ESP32 drives the 12 servos and receives joint goals from ROS 2 over USB (micro-ROS).

**Before powering the servos:** lay the robot down. The firmware moves to the lying pose at full
speed when it starts. Keep servo power off while flashing.

From the repo root:

```
pixi run -e firmware esp32-upload               # build and flash firmware/scout_esp32
pixi run -e firmware esp32-upload zero_servos   # all joints at zero, for mounting the servo horns
pixi run -e firmware esp32-upload imu_check     # print BNO055 IMU readings over serial
pixi run -e firmware esp32-monitor              # serial output
```

With `scout_esp32` flashed, start the micro-ROS agent (adjust the port), then send a pose from a
second terminal:

```
docker run -it --rm -v /dev:/dev -v /dev/shm:/dev/shm --privileged --net=host \
    microros/micro-ros-agent:jazzy serial --dev /dev/ttyUSB0
ros2 run scout_hardware pose stand    # or: lie
```

## Development

From the repo root:

```
pixi run ruff format .
pixi run ruff check .
pixi run python -m pytest scout_control/test
```

From `scout_rl/`, with a GPU for the full set of checks (`test_loco` also needs the default
policy's checkpoint):

```
python -m scout_rl.test_sim
python -m scout_rl.test_loco
python -m scout_rl.test_wm
python -m scout_rl.test_scoreboard
```

## Credits and licences

The robot is inspired by OpenQuadruped, and its meshes come from that project
([spot_mini_mini](https://github.com/OpenQuadruped/spot_mini_mini), MIT, copyright 2020 Maurice
Rahme). The licence is kept beside the meshes, and the notice for the SpotMicro design by KDY0523
(CC BY 3.0) is in `scout_description/stl`.

Everything else in this repo is under the [MIT licence](LICENSE), as is `livox_gz_sim`.
