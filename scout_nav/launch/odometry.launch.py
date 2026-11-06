"""Lidar-inertial odometry (RKO-LIO) on the Mid-360, beside sim.launch.py lidar:=true.

    ros2 launch scout_nav odometry.launch.py [rviz:=true]

Start it with the robot standing still (RKO-LIO's initialization_phase is on).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument("rviz", default_value="false", description="start RViz"),
            Node(
                package="scout_nav",
                executable="imu_converter",
                parameters=[{"use_sim_time": True}],
                output="screen",
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    PathJoinSubstitution(
                        [FindPackageShare("rko_lio"), "launch", "odometry.launch.py"]
                    )
                ),
                launch_arguments={
                    "config_file": PathJoinSubstitution(
                        [FindPackageShare("scout_nav"), "config", "rko_lio.yaml"]
                    ),
                    "autodetect": "false",
                    "rviz": LaunchConfiguration("rviz"),
                }.items(),
            ),
        ]
    )
