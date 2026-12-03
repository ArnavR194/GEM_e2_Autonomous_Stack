import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _node(context, config):
    overrides = {'use_sim_time': LaunchConfiguration('use_sim_time')}
    # cruise_speed:=X (m/s) overrides cruise_speed_mps from the yaml; '' keeps the yaml value
    cruise = LaunchConfiguration('cruise_speed').perform(context).strip()
    if cruise:
        overrides['cruise_speed_mps'] = float(cruise)
    return [Node(package='gem_stop_logic', executable='stop_logic', name='stop_logic',
                 output='screen', parameters=[config, overrides])]


def generate_launch_description():
    config = os.path.join(get_package_share_directory('gem_stop_logic'),
                          'config', 'stop_logic.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('cruise_speed', default_value='',
                              description="cruise speed (m/s); '' = cruise_speed_mps from the yaml"),
        OpaqueFunction(function=_node, args=[config]),
    ])
