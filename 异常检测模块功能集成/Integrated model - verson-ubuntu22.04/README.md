# 集成异常检测识别系统

这是一个基于YOLOv8的异常情况检测识别系统，可同时对火焰烟雾、车牌、人脸等目标进行实时检测和识别。系统支持图片、视频文件以及摄像头实时流的处理，适用于安防监控、巡检机器人等场景。

## 主要功能

- **火焰烟雾检测**：识别画面中的火焰和烟雾，并保存异常信息
- **车牌检测与识别**：检测和识别车牌号码，支持蓝牌和绿牌（新能源）车牌识别，可通过白名单管理已登记车牌
- **人脸检测与识别**：检测人脸并与已知人脸库进行匹配识别，可自定义添加已知人脸
- **多种输入支持**：支持图片文件、视频文件以及摄像头实时流作为输入源
- **图形用户界面**：提供友好的GUI操作界面，方便用户使用和管理
- **异常记录管理**：对检测到的异常情况进行记录和存储，支持查看历史异常

## 系统架构

- **检测核心**：集成YOLOv8模型，用于目标检测
- **OCR识别**：使用PaddleOCR进行车牌文字识别
- **人脸识别**：结合dlib进行人脸特征提取和匹配
- **图形界面**：基于PyQt5开发的用户操作界面

## 目录结构

```
├── integrated_detection_system.py  # 核心检测系统
├── detection_ui.py                 # 图形用户界面
├── requirements.txt                # 依赖库列表
├── model/                          # 模型文件目录
│   ├── fire_smoke_best.pt          # 火焰烟雾检测模型
│   ├── plate_best.pt               # 车牌检测模型
│   ├── yolov8n-face.pt             # 人脸检测模型
│   ├── shape_predictor_68_face_landmarks.dat    # dlib人脸关键点检测模型
│   └── dlib_face_recognition_resnet_model_v1.dat # dlib人脸识别模型
├── know-face/                      # 已知人脸特征库
├── unknown-faces/                  # 未知人脸存储
├── logs/                           # 日志文件
├── results/                        # 检测结果输出
├── history/                        # 历史异常信息
└── whitelist.txt                   # 车牌白名单
```

## 安装与使用

### 环境要求

- Python 3.8+ 
- CUDA 支持（推荐，但非必需）
- 足够的存储空间用于模型和数据

请参考 [安装指南](INSTALL.md) 进行系统部署和运行。

## 使用方法

1. 启动图形界面：
```bash
python detection_ui.py
```

2. 命令行方式运行检测系统：
```bash
python integrated_detection_system.py --source 0  # 使用摄像头
python integrated_detection_system.py --source image.jpg  # 检测图片
python integrated_detection_system.py --source video.mp4  # 检测视频
```

更多参数选项：
```
--enable-fire           # 启用火焰烟雾检测
--enable-plate          # 启用车牌检测
--enable-face           # 启用人脸检测
--conf 0.4              # 设置检测置信度阈值
--save                  # 保存检测结果
--whitelist whitelist.txt  # 指定车牌白名单文件
```

## 许可证

本项目采用 [MIT许可证](LICENSE) 