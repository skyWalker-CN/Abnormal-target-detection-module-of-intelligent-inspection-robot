import os
import cv2
import numpy as np
from ultralytics import YOLO
import dlib
from PIL import Image, ImageDraw, ImageFont
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="人脸注册工具")
    parser.add_argument('--source', type=str, default='rec-face',
                        help='包含人脸图片的文件夹路径')
    parser.add_argument('--face-model', type=str, default='model/yolov8n-face.pt', 
                        help='人脸检测模型权重文件路径')
    parser.add_argument('--output', type=str, default='know-face', 
                        help='保存人脸特征的文件夹')
    parser.add_argument('--view', action='store_true', 
                        help='显示处理过程')
    return parser.parse_args()

def main():
    # 解析命令行参数
    args = parse_args()
    
    # 配置路径
    dlib_shape_predictor_path = "model/shape_predictor_68_face_landmarks.dat"
    dlib_face_recognition_model_path = "model/dlib_face_recognition_resnet_model_v1.dat"
    source_folder = "C:/Users/yu/Desktop/Integrated model/rec-face"
    known_faces_folder = "C:/Users/yu/Desktop/Integrated model/know-face"
    
    # 检查目录和文件是否存在
    if not os.path.exists(source_folder):
        print(f"❌ 源文件夹不存在: {source_folder}")
        print(f"   请创建此文件夹并放入人脸图片")
        os.makedirs(source_folder, exist_ok=True)
        return
    
    # 创建保存特征的文件夹
    os.makedirs(known_faces_folder, exist_ok=True)
    
    # 检查模型文件
    model_files = [
        (dlib_shape_predictor_path, "dlib人脸特征点检测模型"),
        (dlib_face_recognition_model_path, "dlib人脸识别模型"),
        (args.face_model, "YOLOv8人脸检测模型")
    ]
    
    for file_path, description in model_files:
        if not os.path.exists(file_path):
            print(f"❌ {description}文件不存在: {file_path}")
            return
    
    # 加载模型
    print("正在加载模型...")
    try:
        # 加载YOLO模型
        yolo_model = YOLO(args.face_model)
        yolo_model.conf = 0.5  # 较高的置信度阈值

        # 加载dlib模型
        sp = dlib.shape_predictor(dlib_shape_predictor_path)
        face_rec_model = dlib.face_recognition_model_v1(dlib_face_recognition_model_path)
        
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 加载字体
    font = None
    if args.view:
        font_path = r"C:\Windows\Fonts\simhei.ttf"
        if os.path.exists(font_path):
            font = ImageFont.truetype(font_path, 24)
        else:
            font = ImageFont.load_default()
    
    # 获取源文件夹中的所有图片
    image_files = []
    for fname in os.listdir(source_folder):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_files.append(os.path.join(source_folder, fname))
    
    if not image_files:
        print(f"❌ 未找到任何图片文件在: {source_folder}")
        return
    
    print(f"找到 {len(image_files)} 个图片文件")
    
    # 处理每个图片
    success_count = 0
    for image_path in image_files:
        print(f"正在处理: {os.path.basename(image_path)}")
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ 无法读取图像: {image_path}")
            continue
        
        # 使用YOLO检测人脸
        results = yolo_model(image)
        
        if len(results[0].boxes) == 0:
            print(f"⚠️ 未检测到人脸: {image_path}")
            continue
        
        # 如果检测到多个人脸，使用最大的人脸
        boxes = results[0].boxes.xyxy.cpu().numpy()
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        largest_idx = np.argmax(areas)
        box = boxes[largest_idx]
        
        x1, y1, x2, y2 = map(int, box)
        
        # 显示检测结果
        if args.view:
            img_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 255, 0), width=3)
            draw.text((x1, y1 - 30), "Detected Face", font=font, fill=(255, 255, 0))
            cv2.imshow("Detected Face", cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR))
            cv2.waitKey(1000)
        
        # 提取人脸区域
        face_img = image[y1:y2, x1:x2]
        face_img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        
        # 使用dlib进行特征提取
        try:
            # 定义矩形区域
            rect = dlib.rectangle(0, 0, face_img.shape[1], face_img.shape[0])
            
            # 检测特征点
            shape = sp(face_img_rgb, rect)
            
            # 计算128维特征向量
            face_descriptor = face_rec_model.compute_face_descriptor(face_img_rgb, shape)
            face_feature = np.array(face_descriptor)
            
            # 获取文件名（不含扩展名）作为人名
            person_name = os.path.splitext(os.path.basename(image_path))[0]
            
            # 保存特征向量
            output_path = os.path.join(known_faces_folder, f"{person_name}.npy")
            np.save(output_path, face_feature)
            
            print(f"✅ 已保存人脸特征: {person_name}")
            success_count += 1
            
        except Exception as e:
            print(f"❌ 特征提取失败: {e}")
    
    # 关闭窗口
    if args.view:
        cv2.destroyAllWindows()
    
    print("\n处理完成!")
    print(f"总计处理: {len(image_files)} 个图片")
    print(f"成功提取: {success_count} 个人脸特征")
    print(f"特征已保存至: {known_faces_folder}")

if __name__ == "__main__":
    main() 