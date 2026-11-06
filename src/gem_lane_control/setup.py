from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'gem_lane_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config'), glob(os.path.join('config', '*.yaml'))),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*.py'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team DJ_AH',
    maintainer_email='gem@todo.todo',
    description='Pure pursuit + speed PID following the camera lane path (/lane/path)',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'lane_pure_pursuit = gem_lane_control.lane_pure_pursuit:main',
        ],
    },
)
