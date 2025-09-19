from setuptools import setup
import os
from glob import glob

package_name = 'yolo_detector_ros'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # 包含启动文件
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py'))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='user',
    maintainer_email='user@example.com',
    description='基于YOLO的检测系统ROS2接口',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'detector_node = yolo_detector_ros.detector_node:main',
            'image_publisher = yolo_detector_ros.image_publisher_node:main',
        ],
    },
) 