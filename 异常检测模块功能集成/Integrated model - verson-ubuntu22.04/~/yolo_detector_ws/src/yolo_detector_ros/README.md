# YOLO检测系统ROS2接口

这个包提供了一个基于YOLOv8的多功能检测系统的ROS2接口，支持以下功能：

- 火焰烟雾检测
- 车牌检测与识别
- 人脸检测与识别

## 安装依赖

```bash
# 安装python依赖
pip install -r requirements.txt

# 安装ROS2依赖
sudo apt install ros-humble-cv-bridge
```

## 模型准备

将以下模型文件放入`models`目录：

- `fire_smoke_best.pt` - 火焰烟雾检测模型
- `plate_best.pt` - 车牌检测模型 
- `yolov8n-face.pt` - 人脸检测模型
- `shape_predictor_68_face_landmarks.dat` - dlib面部特征点检测器
- `dlib_face_recognition_resnet_model_v1.dat` - dlib人脸识别模型

## 使用方法

### 编译包

```bash
cd ~/yolo_detector_ws
colcon build --packages-select yolo_detector_msgs yolo_detector_ros
source install/setup.bash
```

### 启动检测系统

从摄像头输入：

```bash
ros2 launch yolo_detector_ros detector.launch.py use_camera:=true camera_id:=0
```

从视频文件输入：

```bash
ros2 launch yolo_detector_ros detector.launch.py video_path:=/path/to/your/video.mp4
```

从图像文件输入：

```bash
ros2 launch yolo_detector_ros detector.launch.py image_path:=/path/to/your/image.jpg
```

### 订阅主题

- `/yolo_detections` - 检测结果（自定义消息类型）
- `/processed_image` - 处理后的图像（带有检测框）

### 参数设置

- `enable_fire` - 启用火焰烟雾检测 (默认: true)
- `enable_plate` - 启用车牌检测 (默认: true)
- `enable_face` - 启用人脸检测 (默认: true)
- `conf` - 检测置信度阈值 (默认: 0.3)

## 许可证

[待定] 