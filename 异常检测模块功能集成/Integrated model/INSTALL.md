# Ubuntu 22.04 安装部署指南

本指南将详细说明如何在 Ubuntu 22.04 系统上部署和运行集成异常检测识别系统。

## 1. 系统要求

- Ubuntu 22.04 LTS
- Python 3.8+ (Ubuntu 22.04 默认为 Python 3.10)
- 至少 8GB 内存
- 至少 10GB 可用存储空间
- 推荐：NVIDIA GPU 及 CUDA 支持 (至少 4GB 显存)

## 2. 安装基础依赖

首先更新系统并安装必要的系统依赖：

```bash
# 更新系统
sudo apt update
sudo apt upgrade -y

# 安装基础依赖
sudo apt install -y python3-pip python3-dev python3-venv git cmake build-essential libsm6 libxext6 libxrender-dev libgl1-mesa-glx libglib2.0-0 libgtk2.0-dev
```

## 3. 创建并激活虚拟环境

```bash
# 创建项目目录
mkdir -p ~/integrated_detection
cd ~/integrated_detection

# 创建虚拟环境
python3 -m venv venv

# 激活虚拟环境
source venv/bin/activate
```

## 4. 安装 PyTorch 和 CUDA (如有 NVIDIA GPU)

根据您的 CUDA 版本安装对应的 PyTorch 版本。如果没有 GPU，可以安装 CPU 版本。

### 查看 CUDA 版本（如果已安装）

```bash
nvidia-smi
```

### 安装 PyTorch (以 CUDA 11.8 为例)

```bash
# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 或者仅 CPU 版本
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

## 5. 安装项目代码

```bash
# 克隆仓库（如果您使用的是 Git）
# git clone https://your-repository-url.git .

# 或者下载并解压项目代码到当前目录
# 确保当前目录包含 integrated_detection_system.py 和 detection_ui.py 文件
```

## 6. 安装项目依赖

```bash
# 安装依赖
pip install -r requirements.txt

# 注意：如果 dlib 安装失败，请单独安装：
pip install dlib-bin  # 预编译版本

# 如果预编译版本不可用，则需要从源码编译：
# pip install dlib
```

## 7. 安装 PaddlePaddle

PaddleOCR 依赖于 PaddlePaddle，需要根据您的系统配置安装合适的版本：

```bash
# GPU 版本 (CUDA 11.2)
python -m pip install paddlepaddle-gpu==2.5.0.post117 -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html

# CPU 版本
# python -m pip install paddlepaddle==2.5.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 8. 创建必要的目录结构

```bash
# 创建所需的文件夹
mkdir -p model know-face unknown-faces logs results history
```

## 9. 下载所需模型文件

您需要下载以下模型文件到 `model` 目录：

1. 火焰烟雾检测模型 (`fire_smoke_best.pt`)
2. 车牌检测模型 (`plate_best.pt`)
3. 人脸检测模型 (`yolov8n-face.pt`)
4. dlib人脸关键点检测模型 (`shape_predictor_68_face_landmarks.dat`)
5. dlib人脸识别模型 (`dlib_face_recognition_resnet_model_v1.dat`)

```bash
cd model

# 下载dlib模型
wget http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
bunzip2 shape_predictor_68_face_landmarks.dat.bz2

wget http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2
bunzip2 dlib_face_recognition_resnet_model_v1.dat.bz2

# 下载YOLOv8n-face模型
pip install -U ultralytics
python -c "from ultralytics import YOLO; YOLO('yolov8n-face.pt')"

# 注意：火焰烟雾和车牌检测模型需要从训练好的模型中获取
# 将这些模型放在model目录下
```

## 10. 创建空白的车牌白名单文件

```bash
touch whitelist.txt
```

## 11. 运行程序

### 使用图形界面

```bash
# 确保已激活虚拟环境
source ~/integrated_detection/venv/bin/activate

# 运行GUI程序
python detection_ui.py
```

### 使用命令行

```bash
# 使用摄像头
python integrated_detection_system.py --source 0

# 使用图片文件
python integrated_detection_system.py --source path/to/image.jpg

# 使用视频文件
python integrated_detection_system.py --source path/to/video.mp4
```

## 12. 故障排除

### PyQt5安装问题

如果安装PyQt5时出现问题，可以使用系统包管理器安装：

```bash
sudo apt install -y python3-pyqt5
```

### 显示问题

如果在无GUI环境中运行，但需要显示图像，可能需要安装：

```bash
sudo apt install -y x11-apps
```

### dlib编译问题

如果dlib安装有问题，尝试安装预编译版本或使用Anaconda环境：

```bash
# 使用预编译版本
pip install dlib-bin

# 或者安装编译依赖
sudo apt install -y libopenblas-dev liblapack-dev
```

### PaddleOCR依赖问题

如果PaddleOCR安装出现问题：

```bash
# 确保安装了Cython
pip install Cython

# 然后再安装PaddleOCR
pip install "paddleocr>=2.0.1"
```

### CUDA不可用问题

如果程序无法识别CUDA：

```bash
# 检查CUDA环境变量
echo $LD_LIBRARY_PATH

# 可能需要添加CUDA路径
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64
```

## 13. 性能优化

- 对于低配置设备，可以使用更小的模型，如`yolov8n.pt`而不是更大的版本
- 可以通过降低处理分辨率来提高处理速度
- 调整`--conf`参数可以控制检测灵敏度 