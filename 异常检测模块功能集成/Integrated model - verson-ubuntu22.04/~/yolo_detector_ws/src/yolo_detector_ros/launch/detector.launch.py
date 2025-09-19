from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition

def generate_launch_description():
    # 声明启动参数
    enable_fire_arg = DeclareLaunchArgument(
        'enable_fire', default_value='true',
        description='启用火焰烟雾检测'
    )
    
    enable_plate_arg = DeclareLaunchArgument(
        'enable_plate', default_value='true',
        description='启用车牌检测'
    )
    
    enable_face_arg = DeclareLaunchArgument(
        'enable_face', default_value='true',
        description='启用人脸检测'
    )
    
    conf_arg = DeclareLaunchArgument(
        'conf', default_value='0.3',
        description='置信度阈值'
    )
    
    # 图像源参数
    image_path_arg = DeclareLaunchArgument(
        'image_path', default_value='',
        description='输入图像路径'
    )
    
    video_path_arg = DeclareLaunchArgument(
        'video_path', default_value='',
        description='输入视频路径'
    )
    
    use_camera_arg = DeclareLaunchArgument(
        'use_camera', default_value='false',
        description='是否使用摄像头'
    )
    
    camera_id_arg = DeclareLaunchArgument(
        'camera_id', default_value='0',
        description='摄像头ID'
    )
    
    # 创建主检测节点
    detector_node = Node(
        package='yolo_detector_ros',
        executable='detector_node',
        name='yolo_detector',
        parameters=[{
            'enable_fire': LaunchConfiguration('enable_fire'),
            'enable_plate': LaunchConfiguration('enable_plate'),
            'enable_face': LaunchConfiguration('enable_face'),
            'conf': LaunchConfiguration('conf'),
            'fire_model': 'models/fire_smoke_best.pt',
            'plate_model': 'models/plate_best.pt',
            'face_model': 'models/yolov8n-face.pt',
            'whitelist': 'whitelist.txt',
            'plate_interval': 60,
            'face_interval': 60,
            'anomaly_interval': 60,
            'known_object_display_time': 3,
        }],
        output='screen'
    )
    
    # 图像发布节点
    image_publisher_node = Node(
        package='yolo_detector_ros',
        executable='image_publisher',
        name='image_publisher',
        parameters=[{
            'image_path': LaunchConfiguration('image_path'),
            'video_path': LaunchConfiguration('video_path'),
            'use_camera': LaunchConfiguration('use_camera'),
            'camera_id': LaunchConfiguration('camera_id'),
            'publish_rate': 30.0,
        }],
        output='screen'
    )
    
    return LaunchDescription([
        enable_fire_arg,
        enable_plate_arg,
        enable_face_arg,
        conf_arg,
        image_path_arg,
        video_path_arg,
        use_camera_arg,
        camera_id_arg,
        detector_node,
        image_publisher_node
    ]) 