"""
Launch the LiteAnyStereoV2 (LAS2) node.

The node is sensor agnostic: every camera specific setting, including the input topic
names, lives in one config YAML. engine_path is machine specific, so it is not in the
YAML and must be given here. The camera driver is NOT started here; launch it separately.

  ros2 launch las2_ros2 las2.launch.py engine_path:=/path/to/model.engine
  ros2 launch las2_ros2 las2.launch.py engine_path:=/path/to/model.engine config_file:=d405.yaml
  ros2 launch las2_ros2 las2.launch.py engine_path:=/path/to/model.engine config_file:=~/my.yaml
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _resolve_config(value):
    # A bare file name (no directory part) refers to this package's config/ directory.
    if os.path.dirname(value) == '':
        return os.path.join(get_package_share_directory('las2_ros2'), 'config', value)
    return os.path.expanduser(value)


def _setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    config_file = _resolve_config(arg('config_file'))
    if not os.path.isfile(config_file):
        raise RuntimeError(f'Config file not found: {config_file}')

    engine_path = os.path.expanduser(arg('engine_path'))
    if not os.path.isfile(engine_path):
        raise RuntimeError(f'TensorRT engine not found: {engine_path}')

    return [
        Node(
            package='las2_ros2',
            executable='las2_node',
            name='las2_node',
            namespace=arg('output_namespace'),
            parameters=[config_file, {'engine_path': engine_path}],
            output='screen',
            emulate_tty=True,
        )
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'engine_path',
            description='TensorRT engine file (required, machine specific)'),
        DeclareLaunchArgument(
            'config_file', default_value='d405.yaml',
            description='Parameter YAML: a file name in this package\'s config/ or a path'),
        DeclareLaunchArgument(
            'output_namespace', default_value='las2',
            description='Namespace of this node and its outputs (/las2/depth/image, ...)'),
        OpaqueFunction(function=_setup),
    ])
