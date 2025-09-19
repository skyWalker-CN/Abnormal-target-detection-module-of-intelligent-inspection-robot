#!/bin/bash

# 检查虚拟环境
if [ -d "venv" ]; then
    echo "正在激活虚拟环境..."
    source venv/bin/activate
else
    echo "未检测到虚拟环境，请先按照INSTALL.md中的说明设置环境"
    exit 1
fi

# 检查所需目录
for dir in model know-face unknown-faces logs results history; do
    if [ ! -d "$dir" ]; then
        echo "创建目录: $dir"
        mkdir -p $dir
    fi
done

# 检查白名单文件
if [ ! -f "whitelist.txt" ]; then
    echo "创建空白名单文件..."
    touch whitelist.txt
fi

# 检查模型文件
required_models=(
    "model/fire_smoke_best.pt"
    "model/plate_best.pt"
    "model/yolov8n-face.pt"
    "model/shape_predictor_68_face_landmarks.dat"
    "model/dlib_face_recognition_resnet_model_v1.dat"
)

missing_models=0
for model in "${required_models[@]}"; do
    if [ ! -f "$model" ]; then
        echo "警告: 缺少模型文件 $model"
        missing_models=1
    fi
done

if [ $missing_models -eq 1 ]; then
    echo "某些模型文件缺失，请按照INSTALL.md中的说明下载所需模型"
    echo "是否继续启动程序? (y/n)"
    read response
    if [ "$response" != "y" ]; then
        exit 1
    fi
fi

# 启动程序
if [ "$1" == "cli" ]; then
    # 命令行模式
    shift
    echo "启动命令行模式..."
    python integrated_detection_system.py "$@"
else
    # 默认使用GUI
    echo "启动图形用户界面..."
    python detection_ui.py
fi

# 完成
echo "程序已退出" 