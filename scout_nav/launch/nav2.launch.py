"""Nav2 in the odom frame (no map), beside sim.launch.py lidar:=true and odometry.launch.py.

    ros2 launch scout_nav nav2.launch.py [rviz:=true]

Nav2's own navigation_launch.py with config/nav2.yaml. Goals go in the odom frame
(RViz "Nav2 Goal" with the fixed frame odom). loco_node only walks in WALK mode:
    ros2 topic pub --once /loco/mode_request scout_msgs/msg/LocoMode "{mode: 1, heading_hold: true}"
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("rviz", default_value="false", description="start RViz"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [FindPackageShare("nav2_bringup"), "launch", "navigation_launch.py"]
                    )
                ),
                launch_arguments={
                    "params_file": PathJoinSubstitution(
                        [FindPackageShare("scout_nav"), "config", "nav2.yaml"]
                    ),
                    "use_sim_time": "true",
                }.items(),
            ),
            # Nav2's RViz config, with the fixed frame set to odom
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=[
                    "-d",
                    PathJoinSubstitution(
                        [FindPackageShare("nav2_bringup"), "rviz", "nav2_default_view.rviz"]
                    ),
                    "-f",
                    "odom",
                ],
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(LaunchConfiguration("rviz")),
                output="screen",
            ),
        ]
    )
