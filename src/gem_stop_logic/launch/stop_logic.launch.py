import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('gem_stop_logic'),
                          'config', 'stop_logic.yaml')
    return LaunchDescription([
        Node(package='gem_stop_logic', executable='stop_logic', name='stop_logic',
             output='screen', parameters=[config]),
    ])
