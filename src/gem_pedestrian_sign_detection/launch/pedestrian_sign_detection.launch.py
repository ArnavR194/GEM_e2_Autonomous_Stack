"""
YOLO stop-sign (and optionally pedestrian) detector -> /perception/obstacles for gem_stop_logic.

    ros2 launch gem_pedestrian_sign_detection pedestrian_sign_detection.launch.py
    ros2 launch gem_pedestrian_sign_detection pedestrian_sign_detection.launch.py use_sim_time:=true
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    config = os.path.join(get_package_share_directory('gem_pedestrian_sign_detection'),
                          'config', 'pedestrian_sign_detection.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(
            package='gem_pedestrian_sign_detection',
            executable='pedestrian_sign_node',
            name='pedestrian_sign_node',
            output='screen',
            parameters=[config, {'use_sim_time': LaunchConfiguration('use_sim_time')}],
        ),
    ])
