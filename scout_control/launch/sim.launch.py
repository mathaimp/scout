"""Gazebo + the scout_rl locomotion stack, driven by a gamepad.

    ros2 launch scout_control sim.launch.py [ckpt:=checkpoints/<run>/ckpt_<steps>.npz] [gui:=false] [joy:=false]
        [camera:=true] [lidar:=true] [world:=depot.world]

ckpt: absolute, or relative to scout_rl/; unset = scout_rl's default policy
(constants.DEFAULT_POLICY).

Gamepad: A walk, B (hold) stand still, X e-stop, Start back to STANDBY
(also re-arms after an e-stop), Y heading hold on/off, LB/RB speed scale,
left stick move, right stick X turn. The gamepad overrides Nav2 through twist_mux
(stick or B in use); Nav2 drives again 0.5 s after the sticks are released.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    ckpt = LaunchConfiguration("ckpt")
    gui = LaunchConfiguration("gui")
    joy = LaunchConfiguration("joy")
    camera = LaunchConfiguration("camera")
    lidar = LaunchConfiguration("lidar")
    world = LaunchConfiguration("world")
    sim = {"use_sim_time": True}
    cpu_jax = {"JAX_PLATFORMS": "cpu"}
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "ckpt",
                default_value="",
                description="policy checkpoint (.npz): absolute or relative to scout_rl/; "
                "empty = scout_rl's default policy",
            ),
            DeclareLaunchArgument("gui", default_value="true"),
            DeclareLaunchArgument("joy", default_value="true", description="start joy + teleop"),
            DeclareLaunchArgument(
                "camera", default_value="false", description="add the RealSense D455"
            ),
            DeclareLaunchArgument(
                "lidar", default_value="false", description="add the Livox Mid-360"
            ),
            DeclareLaunchArgument(
                "world",
                default_value="empty.world",
                description="world file in scout_gazebo/worlds",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [FindPackageShare("scout_gazebo"), "launch", "gazebo.launch.py"]
                    )
                ),
                launch_arguments={
                    "gui": gui,
                    "camera": camera,
                    "lidar": lidar,
                    "world": PathJoinSubstitution(
                        [FindPackageShare("scout_gazebo"), "worlds", world]
                    ),
                }.items(),
            ),
            # the policy runs on CPU, as on the robot (and JAX would otherwise
            # preallocate most of the GPU that Gazebo renders with)
            Node(
                package="scout_control",
                executable="loco_node",
                output="screen",
                parameters=[sim, {"ckpt": ckpt}],
                additional_env=cpu_jax,
            ),
            Node(
                package="scout_control",
                executable="gazebo_streamer",
                output="screen",
                parameters=[sim],
            ),
            Node(
                package="joy", executable="joy_node", condition=IfCondition(joy), parameters=[sim]
            ),
            Node(
                package="scout_teleop",
                executable="teleop_node",
                output="screen",
                condition=IfCondition(joy),
                parameters=[sim],
                remappings=[("cmd_vel", "teleop/cmd_vel")],
                additional_env=cpu_jax,
            ),
            # the only /cmd_vel publisher: the gamepad (teleop, only while a stick or B is in
            # use) overrides Nav2 (scout_nav nav2.launch.py); each input lapses 0.5 s after
            # its last message. E-stop and standby bypass it (/loco/mode_request)
            Node(
                package="twist_mux",
                executable="twist_mux",
                output="screen",
                parameters=[
                    sim,
                    {
                        "use_stamped": False,  # loco_node takes Twist
                        "topics": {
                            "joystick": {
                                "topic": "teleop/cmd_vel",
                                "timeout": 0.5,
                                "priority": 100,
                            },
                            "navigation": {"topic": "nav/cmd_vel", "timeout": 0.5, "priority": 10},
                        },
                    },
                ],
                remappings=[("cmd_vel_out", "cmd_vel")],
            ),
        ]
    )
