from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessStart


def generate_launch_description():

    joy = Node(package="joy", executable="joy_node")

    teleop = Node(package="scout_teleop", executable="teleop_node")

    switch = Node(package="scout_control", executable="switch_movement")

    gz_interface = Node(package="scout_control", executable="scout_gazebo")

    return LaunchDescription(
        [
            joy,
            RegisterEventHandler(
                OnProcessStart(
                    target_action=joy,
                    on_start=[teleop],
                )
            ),
            RegisterEventHandler(
                OnProcessStart(
                    target_action=teleop,
                    on_start=[switch],
                )
            ),
            RegisterEventHandler(
                OnProcessStart(
                    target_action=switch,
                    on_start=[gz_interface],
                )
            ),
        ]
    )
