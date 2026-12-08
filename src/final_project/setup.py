from glob import glob

from setuptools import find_packages, setup

package_name = 'final_project'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='robo',
    maintainer_email='vodanglong3103@gmail.com',
    description='Teach and repeat: follow a leader, mark waypoints by gesture, navigate back',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'follower = final_project.follower:main',
            'gestures = final_project.gestures:main',
            'leader_filter = final_project.leader_filter:main',
            'repeat = final_project.repeat:main',
        ],
    },
)
