from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'gem_lane_detection'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob(os.path.join('config', '*'))),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*.py'))),
        (os.path.join('share', package_name, 'models'), glob(os.path.join('models', '*.pth'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team DJ_AH',
    maintainer_email='gem@todo.todo',
    description='Camera lane detection (MP1 SimpleENet / classical) -> centreline waypoints for pure pursuit',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'lane_detection = gem_lane_detection.lane_detection_node:main',
        ],
    },
)
