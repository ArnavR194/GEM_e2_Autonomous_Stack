from glob import glob
import os

from setuptools import find_packages, setup


package_name = 'gem_stop_logic'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md']),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team DJ_AH',
    maintainer_email='gem@todo.todo',
    description='Stop-sign and pedestrian behavior FSM for camera lane following',
    license='TODO: License declaration',
    entry_points={'console_scripts': [
        'stop_logic = gem_stop_logic.stop_logic_node:main',
    ]},
)
