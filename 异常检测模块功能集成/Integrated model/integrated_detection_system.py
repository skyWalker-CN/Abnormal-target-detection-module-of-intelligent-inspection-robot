import os
import argparse
import cv2
import numpy as np
import time
import torch
import re
import csv
import dlib
from pathlib import Path
from ultralytics import YOLO
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from collections import deque

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def parse_args():
    parser = argparse.ArgumentParser(description="集成检测系统（火焰烟雾、车牌、人脸）")
    parser.add_argument('--source', type=str, default='test.jpg',
                        help='输入源: 图片路径, 视频路径或摄像头(0)')
    parser.add_argument('--fire-model', type=str, default='fire_smoke_best.pt',
                        help='火焰烟雾检测模型权重文件路径')
    parser.add_argument('--plate-model', type=str, default='plate_best.pt',
                        help='车牌检测模型权重文件路径')
    parser.add_argument('--face-model', type=str, default='yolov8n-face.pt',
                        help='人脸检测模型权重文件路径')
    parser.add_argument('--conf', type=float, default=0.3,
                        help='置信度阈值')
    parser.add_argument('--save', action='store_true',
                        help='是否保存检测结果')
    parser.add_argument('--output', type=str, default='results',
                        help='保存检测结果的文件夹')
    parser.add_argument('--whitelist', type=str, default='whitelist.txt',
                        help='车牌白名单文件路径')
    parser.add_argument('--enable-fire', action='store_true', default=True,
                        help='启用火焰烟雾检测')
    parser.add_argument('--enable-plate', action='store_true', default=True,
                        help='启用车牌检测')
    parser.add_argument('--enable-face', action='store_true', default=True,
                        help='启用人脸检测')
    parser.add_argument('--plate-interval', type=int, default=60,
                        help='车牌检测间隔时间(秒)，在此时间内同一车牌只显示一次')
    parser.add_argument('--face-interval', type=int, default=60,
                        help='人脸检测间隔时间(秒)，在此时间内同一人脸只显示一次')
    parser.add_argument('--anomaly-interval', type=int, default=60,
                        help='异常去重时间间隔(秒)，在此时间内同一异常只保存一次')
    parser.add_argument('--known-object-display-time', type=int, default=3,
                        help='已登记车牌和已知人脸的显示时间(秒)')
    return parser.parse_args()

class IntegratedDetectionSystem:
    def __init__(self, args):
        self.args = args
        
        # 创建输出文件夹
        if args.save:
            os.makedirs(args.output, exist_ok=True)
        
        # 路径配置
        self.dlib_shape_predictor_path = "model/shape_predictor_68_face_landmarks.dat"
        self.dlib_face_recognition_model_path = "model/dlib_face_recognition_resnet_model_v1.dat"
        self.known_faces_folder = "know-face"
        self.unknown_face_folder = "unknown-faces"
        self.log_folder = "logs"
        self.history_folder = "history"  # 新增：历史异常信息存储文件夹
        
        # 初始化文件夹
        for folder in [self.unknown_face_folder, self.log_folder, args.output, self.history_folder]:
            os.makedirs(folder, exist_ok=True)
        
        # 加载白名单
        self.whitelist = self.load_whitelist(args.whitelist)
        
        # 识别日志队列
        self.log_queue = deque(maxlen=5)
        self.recent_log = {}
        self.seen_plates = set()  # 用于车牌去重
        
        # 添加检测间隔控制相关变量
        self.plate_interval_time = args.plate_interval if hasattr(args, 'plate_interval') else 10  # 车牌检测间隔时间（秒）
        self.face_interval_time = args.face_interval if hasattr(args, 'face_interval') else 10   # 人脸检测间隔时间（秒）
        self.plate_display_records = {}  # 存储车牌最后一次显示的时间
        self.face_display_records = {}   # 存储人脸最后一次显示的时间
        
        # 新增：已知目标短时显示控制
        self.registered_object_display_time = args.known_object_display_time  # 已登记车牌和已知人脸显示时间（秒）
        self.registered_object_cooldown = 60  # It's already set as face/plate interval (使用现有的间隔时间)
        self.registered_plate_timestamps = {}  # 存储已登记车牌的检测时间戳
        self.registered_face_timestamps = {}   # 存储已知人脸的检测时间戳
        
        # 新增：记录异常保存时间
        self.anomaly_save_records = {}  # 记录异常保存时间
        self.anomaly_save_interval = args.anomaly_interval if hasattr(args, 'anomaly_interval') else 60  # 秒，异常去重时间窗口
        
        # 加载模型
        print("正在加载模型...")
        self.load_models()
        
    def load_whitelist(self, whitelist_path):
        """加载车牌白名单"""
        if not os.path.exists(whitelist_path):
            print(f"警告: 白名单文件 {whitelist_path} 不存在，将创建一个空白名单")
            with open(whitelist_path, 'w', encoding='utf-8') as f:
                pass
            return set()
        
        with open(whitelist_path, 'r', encoding='utf-8') as f:
            plates = set(line.strip() for line in f if line.strip())
        
        print(f"已加载 {len(plates)} 个白名单车牌")
        return plates
    
    def load_models(self):
        """加载所有需要的模型"""
        # 加载字体
        font_path = r"C:\Windows\Fonts\simhei.ttf"
        if not os.path.exists(font_path):
            # Linux或Mac系统可能的字体路径
            font_path = "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"
        
        if not os.path.exists(font_path):
            print("警告: 找不到合适的字体文件，将使用默认字体")
            self.font = ImageFont.load_default()
        else:
            self.font = ImageFont.truetype(font_path, 30)
        
        # 火焰烟雾检测模型
        if self.args.enable_fire:
            try:
                self.fire_model = YOLO(self.args.fire_model)
                self.fire_model.conf = self.args.conf
                print("✅ 火焰烟雾检测模型加载成功")
            except Exception as e:
                print(f"❌ 火焰烟雾检测模型加载失败: {e}")
                self.args.enable_fire = False
        
        # 车牌检测模型
        if self.args.enable_plate:
            try:
                self.plate_model = YOLO(self.args.plate_model)
                self.plate_model.conf = self.args.conf
                # 加载OCR模型
                self.ocr_model = PaddleOCR(use_angle_cls=True, lang='ch')
                print("✅ 车牌检测模型和OCR模型加载成功")
            except Exception as e:
                print(f"❌ 车牌检测模型或OCR模型加载失败: {e}")
                self.args.enable_plate = False
        
        # 人脸检测模型
        if self.args.enable_face:
            try:
                self.face_model = YOLO(self.args.face_model)
                self.face_model.conf = self.args.conf
                
                # dlib模型
                self.sp = dlib.shape_predictor(self.dlib_shape_predictor_path)
                self.face_rec_model = dlib.face_recognition_model_v1(self.dlib_face_recognition_model_path)
                
                # 加载已知人脸
                self.known_faces, self.known_names = self.load_known_faces()
                print(f"✅ 人脸检测模型加载成功，已加载 {len(self.known_names)} 个已知人脸")
            except Exception as e:
                print(f"❌ 人脸检测模型加载失败: {e}")
                self.args.enable_face = False
    
    def load_known_faces(self):
        """加载已知人脸特征"""
        known_faces, known_names = [], []
        try:
            for file in os.listdir(self.known_faces_folder):
                if file.endswith(".npy"):
                    known_faces.append(np.load(os.path.join(self.known_faces_folder, file)))
                    known_names.append(os.path.splitext(file)[0])
        except Exception as e:
            print(f"加载已知人脸出错: {e}")
        return known_faces, known_names
    
    def is_valid_plate(self, plate_text):
        """判断是否是完整、合法的车牌号格式"""
        # 如果车牌号太短，直接返回False
        if len(plate_text) < 7:
            return False
        
        # 常规蓝牌(油车)：例如"粤B·A7654"
        blue_pattern = r"^[\u4e00-\u9fa5][A-Z]·?[A-Z0-9]{5}$"
        
        # 绿牌(电车)多种格式
        # 格式1: 粤B·12345D - 最后一位是字母
        green_pattern1 = r"^[\u4e00-\u9fa5][A-Z]·?[0-9]{5}[A-Z]$"
        # 格式2: 粤BD12345 - 第三位是字母
        green_pattern2 = r"^[\u4e00-\u9fa5][A-Z][A-Z][0-9]{5}$"
        # 格式3: 苏E·FY1875 - 中间有字母组合
        green_pattern3 = r"^[\u4e00-\u9fa5][A-Z]·?[A-Z]{2}[0-9]{4}$"
        # 格式4: 新能源8位车牌 - 如"粤BD12345F"
        green_pattern4 = r"^[\u4e00-\u9fa5][A-Z][A-Z0-9][0-9]{4}[A-Z0-9]$"
        # 格式5: 新能源8位车牌 - 如"粤B·12345DF"
        green_pattern5 = r"^[\u4e00-\u9fa5][A-Z]·?[0-9]{5}[A-Z]{1,2}$"
        # 格式6: 带横杠的新能源车牌 - 如"粤B-12345D"
        green_pattern6 = r"^[\u4e00-\u9fa5][A-Z][-·]?[0-9]{5}[A-Z]$"
        
        # 通用格式 - 省略了分隔符的常规车牌
        general_pattern = r"^[\u4e00-\u9fa5][A-Z][A-Z0-9]{5,6}$"
        
        # 新能源通用格式(8位)
        ev_general_pattern = r"^[\u4e00-\u9fa5][A-Z][-·]?[A-Z0-9]{5,6}$"
        
        if (re.match(blue_pattern, plate_text) or
            re.match(green_pattern1, plate_text) or
            re.match(green_pattern2, plate_text) or
            re.match(green_pattern3, plate_text) or
            re.match(green_pattern4, plate_text) or
            re.match(green_pattern5, plate_text) or
            re.match(green_pattern6, plate_text) or
            re.match(general_pattern, plate_text) or
            re.match(ev_general_pattern, plate_text)):
            return True
        
        return False
    
    def extract_face_features(self, image, x1, y1, x2, y2, min_size=60):
        """提取人脸特征"""
        try:
            # 裁剪人脸区域
            face_img = image[y1:y2, x1:x2]
            
            if face_img.shape[0] < min_size or face_img.shape[1] < min_size:
                return None
            
            # 转换为RGB格式
            face_img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            
            # 使用dlib进行特征提取
            rect = dlib.rectangle(0, 0, face_img.shape[1], face_img.shape[0])
            shape = self.sp(face_img_rgb, rect)
            descriptor = self.face_rec_model.compute_face_descriptor(face_img_rgb, shape)
            
            return np.array(descriptor)
        except Exception as e:
            print(f"提取人脸特征失败: {e}")
            return None
    
    def recognize_face(self, feature, threshold=0.5):
        """识别人脸，返回人名和距离"""
        if feature is None:
            return "特征提取失败", 1.0
        
        if not self.known_faces:
            return "未知", 1.0
        
        distances = [np.linalg.norm(feature - known) for known in self.known_faces]
        min_dist = min(distances)
        name = self.known_names[distances.index(min_dist)] if min_dist < threshold else "未知"
        
        return name, min_dist
    
    def write_log(self, log_type, name, distance=None, frame_idx=0, csv_writer=None):
        """记录识别日志"""
        current_time = datetime.now()
        time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
        
        # 防止短时间内重复记录同一目标
        key = f"{log_type}_{name}"
        if key in self.recent_log:
            last_seen_time = self.recent_log[key]
            if (current_time - last_seen_time).total_seconds() < 1:
                return
        
        self.recent_log[key] = current_time
        
        # 添加到界面显示队列
        if distance is not None:
            log_entry = f"{current_time.strftime('%H:%M:%S')} - {log_type}: {name} ({distance:.2f})"
        else:
            log_entry = f"{current_time.strftime('%H:%M:%S')} - {log_type}: {name}"
        
        self.log_queue.append(log_entry)
        
        # 写入CSV日志
        if csv_writer is not None:
            if distance is not None:
                csv_writer.writerow([frame_idx, log_type, name, f"{distance:.3f}"])
            else:
                csv_writer.writerow([frame_idx, log_type, name, ""])
    
    def process_frame(self, frame, frame_idx=0, csv_writer=None):
        """
        处理单帧图像，进行火焰烟雾、车牌和人脸检测
        
        返回:
        - 处理后的图像
        - 检测结果字典
        """
        # 创建PIL图像用于绘制
        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        detections = {
            'fire': [],
            'smoke': [],
            'plates': [],
            'faces': []
        }
        
        # 1. 火焰烟雾检测
        if self.args.enable_fire:
            fire_results = self.fire_model(frame)
            
            for result in fire_results:
                for det in result.boxes.data:  # det是一个tensor
                    x1, y1, x2, y2, conf, cls = det.cpu().numpy()
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    cls = int(cls)
                    
                    # 获取类别名称
                    class_name = result.names[cls]
                    
                    # 确定颜色 (火焰为红色，烟雾为灰色)
                    color = (255, 0, 0) if '火' in class_name or 'fire' in class_name.lower() else (128, 128, 128)
                    
                    # 绘制边界框
                    draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)
                    
                    # 准备标签文本
                    label = f"{class_name} {conf:.2f}"
                    
                    # 绘制标签文本
                    draw.text((x1, y1 - 10), label, font=self.font, fill=color)
                    
                    # 记录检测结果
                    if '火' in class_name or 'fire' in class_name.lower():
                        detections['fire'].append((x1, y1, x2, y2, conf))
                        log_type = "火焰"
                        # 保存火焰异常图像
                        self.save_anomaly_image(frame, 'fire', bbox=[x1, y1, x2, y2])
                    else:
                        detections['smoke'].append((x1, y1, x2, y2, conf))
                        log_type = "烟雾"
                        # 保存烟雾异常图像
                        self.save_anomaly_image(frame, 'smoke', bbox=[x1, y1, x2, y2])
                    
                    # 记录日志
                    self.write_log(log_type, class_name, conf, frame_idx, csv_writer)
        
        # 2. 车牌检测与识别
        if self.args.enable_plate:
            plate_results = self.plate_model(frame)
            
            # 添加调试计数
            plates_detected = 0
            valid_plates = 0
            
            for result in plate_results:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                labels = result.boxes.cls.cpu().numpy()
                
                # 更新检测数量
                plates_detected += len(boxes)
                
                for idx, (box, score, label) in enumerate(zip(boxes, scores, labels)):
                    x1, y1, x2, y2 = map(int, box)
                    
                    # 裁剪车牌区域进行OCR识别
                    crop_img = frame[y1:y2, x1:x2]
                    
                    # 对车牌图像进行预处理，增强OCR识别效果
                    # 1. 转为灰度图
                    gray_img = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
                    # 2. 对比度增强
                    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                    enhanced_img = clahe.apply(gray_img)
                    # 3. 去噪
                    denoised_img = cv2.fastNlMeansDenoising(enhanced_img, None, 10, 7, 21)
                    # 4. 转回BGR，提供给OCR
                    processed_img = cv2.cvtColor(denoised_img, cv2.COLOR_GRAY2BGR)
                    
                    # 尝试两种图像处理方式，提高识别准确率
                    ocr_results = []
                    # 使用原始图像
                    original_result = self.ocr_model.ocr(crop_img, cls=True)
                    if original_result and len(original_result) > 0 and original_result[0] is not None:
                        ocr_results.extend(original_result)
                    
                    # 使用处理后的图像
                    processed_result = self.ocr_model.ocr(processed_img, cls=True)
                    if processed_result and len(processed_result) > 0 and processed_result[0] is not None:
                        ocr_results.extend(processed_result)
                    
                    # 选择最佳识别结果
                    plate_number = "unknown"
                    ocr_confidence = 0.0
                    
                    for result in ocr_results:
                        if result is None or result[0] is None or len(result[0]) < 2:
                            continue
                        text = result[0][1][0]
                        conf = result[0][1][1]
                        
                        # 过滤掉太短的结果
                        if len(text) < 5:
                            continue
                            
                        # 更新为置信度更高的结果
                        if conf > ocr_confidence:
                            plate_number = text
                            ocr_confidence = conf
                    
                    # 清洗车牌名
                    plate_number_clean = re.sub(r'[\\/:*?"<>|]', '', plate_number)
                    
                    # 替换常见误识别 - OCR可能会把某些字符错误识别
                    # 中文省份替换字典
                    province_dict = {
                        '苏': '苏', '浙': '浙', '粤': '粤', '京': '京', '闽': '闽',
                        '津': '津', '渝': '渝', '冀': '冀', '晋': '晋', '蒙': '蒙',
                        '辽': '辽', '吉': '吉', '黑': '黑', '沪': '沪', '皖': '皖',
                        '赣': '赣', '鲁': '鲁', '豫': '豫', '鄂': '鄂', '湘': '湘',
                        '桂': '桂', '琼': '琼', '川': '川', '贵': '贵', '云': '云',
                        '藏': '藏', '陕': '陕', '甘': '甘', '青': '青', '宁': '宁',
                        '新': '新', '临': '临'
                    }
                    
                    # 替换常见错误
                    plate_number_clean = re.sub(r'[oO]', '0', plate_number_clean)
                    plate_number_clean = re.sub(r'[lI]', '1', plate_number_clean)
                    plate_number_clean = re.sub(r'[zZ]', '2', plate_number_clean)
                    plate_number_clean = re.sub(r'[bB]', '8', plate_number_clean)
                    plate_number_clean = re.sub(r'[sS]', '5', plate_number_clean)
                    
                    # 规范分隔符（点、中点等统一为中间点）
                    plate_number_clean = re.sub(r'[.\-·]', '·', plate_number_clean)
                    
                    # 判断是否为新能源车牌的标志
                    is_new_energy = len(plate_number_clean) >= 8 or re.search(r'[0-9]{5}[A-Z]', plate_number_clean)
                    
                    # 输出调试信息 (仅在控制台)
                    if frame_idx % 30 == 0:  # 每30帧输出一次以减少信息量
                        print(f"[车牌调试] 原始: {plate_number} -> 清洗: {plate_number_clean}, 置信度: {ocr_confidence:.2f}")
                    
                    # 判断是否是合法车牌格式
                    if self.is_valid_plate(plate_number_clean):
                        valid_plates += 1
                        # 检查是否在白名单中
                        status = "已登记" if plate_number_clean in self.whitelist else "未登记"
                        
                        # 检测时间
                        current_time = datetime.now()
                        
                        # 根据车牌状态使用不同的显示逻辑
                        if status == "已登记":  # 已登记车牌短时间显示
                            should_display = False
                            
                            # 检查是否在间隔期内
                            if plate_number_clean in self.plate_display_records:
                                last_display_time = self.plate_display_records[plate_number_clean]
                                elapsed_seconds = (current_time - last_display_time).total_seconds()
                                
                                # 如果超过了间隔时间，可以重新显示
                                if elapsed_seconds >= self.plate_interval_time:
                                    should_display = True
                                    # 更新检测时间戳
                                    self.registered_plate_timestamps[plate_number_clean] = current_time
                                    # 更新显示记录
                                    self.plate_display_records[plate_number_clean] = current_time
                            else:
                                # 首次检测到
                                should_display = True
                                # 更新检测时间戳
                                self.registered_plate_timestamps[plate_number_clean] = current_time
                                # 更新显示记录
                                self.plate_display_records[plate_number_clean] = current_time
                            
                            # 检查是否在短时显示时间内
                            if plate_number_clean in self.registered_plate_timestamps:
                                time_since_detection = (current_time - self.registered_plate_timestamps[plate_number_clean]).total_seconds()
                                # 在短时显示时间内显示
                                should_display = time_since_detection <= self.registered_object_display_time
                        else:  # 未登记车牌始终显示
                            should_display = True
                            
                            # 保存异常图像
                            self.save_anomaly_image(frame, 'unknown_plate', plate_number_clean, bbox=[x1, y1, x2, y2])
                        
                        # 车牌去重
                        if plate_number_clean not in self.seen_plates:
                            self.seen_plates.add(plate_number_clean)
                        
                        # 只有应该显示时才添加到检测结果和记录日志
                        if should_display:
                            detections['plates'].append((x1, y1, x2, y2, plate_number_clean, status))
                            # 记录日志
                            self.write_log("车牌", f"{plate_number_clean} ({status})", ocr_confidence, frame_idx, csv_writer)
                        
                        # 只有应该显示时才绘制边界框和文字
                        if should_display:
                            # 设置不同状态的文字颜色 (已登记为绿色，未登记为红色)
                            text_color = (0, 180, 0) if status == "已登记" else (255, 0, 0)
                            
                            # 使用不同颜色标注不同类型的车牌（蓝牌和绿牌）
                            border_color = (0, 255, 0)  # 默认绿色边框
                            if is_new_energy:
                                # 新能源车牌用绿色突出显示
                                border_color = (0, 255, 0)  # 绿色边框
                                plate_type = "新能源"
                            else:
                                # 普通蓝牌
                                border_color = (255, 150, 0)  # 橙色边框
                                plate_type = "普通"
                            
                            draw.rectangle([(x1, y1), (x2, y2)], outline=border_color, width=3)
                            status_text = f"{plate_number_clean} ({status})"
                            draw.text((x1, y1 - 35), status_text, font=self.font, fill=text_color)
                    else:
                        # 只绘制框，不显示文字
                        draw.rectangle([(x1, y1), (x2, y2)], outline=(220, 220, 0), width=2)
                        # 在无效车牌上方显示原始识别文本，帮助调试
                        if plate_number != "unknown" and ocr_confidence > 0.5:
                            debug_text = f"{plate_number} (无效格式)"
                            draw.text((x1, y1 - 35), debug_text, font=self.font, fill=(150, 150, 150))
            
            # 输出检测和有效车牌数量的统计信息
            if frame_idx % 60 == 0:  # 每60帧输出一次统计
                print(f"[车牌统计] 帧:{frame_idx}, 检测:{plates_detected}, 有效:{valid_plates}, 已识别:{len(self.seen_plates)}种")
        
        # 3. 人脸检测与识别
        if self.args.enable_face:
            face_results = self.face_model(frame)
            
            for result in face_results:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                
                for idx, (box, score) in enumerate(zip(boxes, scores)):
                    x1, y1, x2, y2 = map(int, box)
                    
                    # 提取人脸特征
                    face_feature = self.extract_face_features(frame, x1, y1, x2, y2)
                    
                    # 识别人脸
                    name, dist = self.recognize_face(face_feature)
                    
                    # 检测时间
                    current_time = datetime.now()
                    
                    # 根据人脸状态使用不同的显示逻辑
                    if name != "未知" and name != "特征提取失败":  # 已知人脸短时间显示
                        should_display = False
                        
                        # 检查是否在间隔期内
                        if name in self.face_display_records:
                            last_display_time = self.face_display_records[name]
                            elapsed_seconds = (current_time - last_display_time).total_seconds()
                            
                            # 如果超过了间隔时间，可以重新显示
                            if elapsed_seconds >= self.face_interval_time:
                                should_display = True
                                # 更新检测时间戳
                                self.registered_face_timestamps[name] = current_time
                                # 更新显示记录
                                self.face_display_records[name] = current_time
                        else:
                            # 首次检测到
                            should_display = True
                            # 更新检测时间戳
                            self.registered_face_timestamps[name] = current_time
                            # 更新显示记录
                            self.face_display_records[name] = current_time
                        
                        # 检查是否在短时显示时间内
                        if name in self.registered_face_timestamps:
                            time_since_detection = (current_time - self.registered_face_timestamps[name]).total_seconds()
                            # 在短时显示时间内显示
                            should_display = time_since_detection <= self.registered_object_display_time
                    else:  # 未知人脸始终显示
                        should_display = True
                        
                        # 保存异常图像
                        self.save_anomaly_image(frame, 'unknown_face', bbox=[x1, y1, x2, y2])
                    
                    # 只有应该显示时才绘制边界框和文字
                    if should_display:
                        # 绘制边界框
                        color = (0, 255, 0) if name != "未知" and name != "特征提取失败" else (255, 0, 0)
                        draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)
                        
                        # 绘制标签
                        label = f"{name} ({dist:.2f})" if name != "特征提取失败" else name
                        draw.text((x1, max(0, y1 - 30)), label, font=self.font, fill=(255, 255, 0))
                        
                        # 保存未知人脸
                        if name == "未知" and self.args.save:
                            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                            save_path = os.path.join(self.unknown_face_folder, f"unknown_{timestamp}_{frame_idx}.jpg")
                            face_img = frame[y1:y2, x1:x2]
                            cv2.imwrite(save_path, face_img)
                        
                        # 记录到检测结果
                        detections['faces'].append((x1, y1, x2, y2, name, dist))
                        
                        # 记录日志
                        self.write_log("人脸", name, dist, frame_idx, csv_writer)
        
        # 绘制日志信息
        x_log, y_log = 10, img_pil.height - 140
        for i, log in enumerate(reversed(self.log_queue)):
            draw.text((x_log, y_log + i * 25), log, font=self.font, fill=(255, 255, 0))
        
        # 将PIL图像转回OpenCV格式
        result_frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        
        return result_frame, detections
    
    def process_image(self, image_path):
        """处理单张图片"""
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"无法读取图像: {image_path}")
            return
        
        # 获取图片文件名（不含扩展名）
        image_name = os.path.splitext(os.path.basename(image_path))[0]
        
        # 创建CSV日志
        log_path = None
        csv_file = None
        csv_writer = None
        
        if self.args.save:
            log_path = os.path.join(self.args.output, f"{image_name}_log.csv")
            csv_file = open(log_path, mode='w', newline='', encoding='utf-8-sig')
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(['Frame', 'Type', 'Detection', 'Confidence'])
        
        print("正在处理图片...")
        
        # 处理检测结果
        annotated_image, detections = self.process_frame(image.copy(), 0, csv_writer)
        
        # 关闭CSV文件
        if csv_file:
            csv_file.close()
        
        # 显示结果
        cv2.imshow("Integrated Detection System", annotated_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # 保存结果
        if self.args.save:
            output_path = os.path.join(self.args.output, os.path.basename(image_path))
            cv2.imwrite(output_path, annotated_image)
            print(f"检测结果已保存至: {output_path}")
            print(f"日志文件已保存至: {log_path}")
        
        # 打印检测统计
        print(f"检测结果统计:")
        print(f"- 火焰: {len(detections['fire'])}")
        print(f"- 烟雾: {len(detections['smoke'])}")
        print(f"- 车牌: {len(detections['plates'])}")
        print(f"- 人脸: {len(detections['faces'])}")
    
    def process_video(self, source, is_camera=False):
        """处理视频或摄像头"""
        # 打开视频流
        cap = cv2.VideoCapture(int(source) if source.isnumeric() else source)
        if not cap.isOpened():
            print(f"无法打开视频源: {source}")
            return
        
        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS) if not is_camera else 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 设置视频写入器
        video_writer = None
        if self.args.save:
            output_dir = self.args.output
            os.makedirs(output_dir, exist_ok=True)
            output_name = os.path.basename(source) if not source.isnumeric() else "camera_output.mp4"
            output_path = os.path.join(output_dir, output_name)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # 设置CSV日志文件
        log_path = None
        csv_file = None
        csv_writer = None
        
        if self.args.save:
            log_name = os.path.splitext(os.path.basename(source))[0] + "_log.csv" if not source.isnumeric() else "camera_log.csv"
            log_path = os.path.join(self.args.output, log_name)
            csv_file = open(log_path, mode='w', newline='', encoding='utf-8-sig')
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(['Frame', 'Type', 'Detection', 'Confidence'])
        
        # 重置已识别车牌集合
        self.seen_plates = set()
        
        # 处理帧
        frame_count = 0
        start_time = time.time()
        last_reset_time = time.time()
        
        print(f"开始处理视频 {'(摄像头)' if is_camera else ''}...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # 每隔30秒重置一次已识别车牌集合（对于长视频或摄像头）
            current_time = time.time()
            if current_time - last_reset_time > 30 and is_camera:
                self.seen_plates = set()
                last_reset_time = current_time
            
            # 处理当前帧
            annotated_frame, _ = self.process_frame(
                frame.copy(), 
                frame_idx=frame_count,
                csv_writer=csv_writer
            )
            
            # 计算FPS
            if frame_count % 10 == 0:  # 每10帧更新一次FPS
                elapsed_time = time.time() - start_time
                fps_real = 10 / elapsed_time if elapsed_time > 0 else 0
                start_time = time.time()
                fps_text = f"FPS: {fps_real:.1f}"
            else:
                fps_text = f"FPS: {fps:.1f}" if not is_camera else "处理中..."
            
            # 添加FPS信息
            cv2.putText(annotated_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # 显示结果
            cv2.imshow("Integrated Detection System", annotated_frame)
            
            # 保存结果
            if self.args.save and video_writer is not None:
                video_writer.write(annotated_frame)
            
            # 按'q'键退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # 释放资源
        cap.release()
        if video_writer is not None:
            video_writer.release()
        if csv_file is not None:
            csv_file.close()
        cv2.destroyAllWindows()
        
        if self.args.save:
            print(f"视频检测结果已保存至: {output_path}")
            print(f"日志文件已保存至: {log_path}")
    
    def run(self):
        """运行检测系统"""
        # 处理输入源
        source = self.args.source
        
        # 判断输入源类型 - 优先检查是否为图片
        if os.path.isfile(source) and source.lower().endswith(('jpg', 'jpeg', 'png', 'bmp')):
            # 图片文件
            print(f"检测到图片输入源: {source}")
            self.process_image(source)
        elif os.path.isfile(source) and source.lower().endswith(('mp4', 'avi', 'mov', 'mkv')):
            # 视频文件
            print(f"检测到视频输入源: {source}")
            self.process_video(source, False)
        elif source.isnumeric() or source.lower().startswith(('rtsp://', 'rtmp://', 'http://')):
            # 摄像头或视频流
            is_camera = source.isnumeric()
            print(f"检测到{'摄像头' if is_camera else '视频流'}输入源: {source}")
            self.process_video(source, is_camera)
        else:
            # 如果提供的source不存在或不是支持的格式，尝试将其视为图片处理
            if os.path.isfile(source):
                print(f"未知文件格式，尝试作为图片处理: {source}")
                self.process_image(source)
            else:
                print(f"不支持的输入源: {source}")
                print("请确保输入源是一个有效的图片文件、视频文件或摄像头编号")

    def save_anomaly_image(self, frame, anomaly_type, detection_info=None, bbox=None):
        """保存异常图像到历史记录，增加去重功能，并添加标注信息
        
        Args:
            frame: 当前帧图像
            anomaly_type: 异常类型 ('fire', 'smoke', 'unknown_plate', 'unknown_face')
            detection_info: 检测信息，用于文件名
            bbox: 边界框坐标 [x1, y1, x2, y2]，用于标注异常区域
        """
        try:
            # 生成唯一标识
            if anomaly_type in ['fire', 'smoke']:
                # 如果有边界框，仅计算边界框内区域的哈希值，提高精度
                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                    # 确保坐标在有效范围内
                    h, w = frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    # 裁剪区域
                    roi = frame[y1:y2, x1:x2]
                    # 缩小图像以加快哈希计算
                    roi_small = cv2.resize(roi, (32, 32))
                    # 计算区域哈希值
                    img_hash = str(hash(roi_small.tobytes()))
                else:
                    # 缩小全图以加快哈希计算
                    frame_small = cv2.resize(frame, (64, 64))
                    img_hash = str(hash(frame_small.tobytes()))
                
                unique_id = f"{anomaly_type}_{img_hash}"
            elif anomaly_type == 'unknown_plate':
                plate_number = detection_info if detection_info else "unknown"
                unique_id = f"{anomaly_type}_{plate_number}"
            elif anomaly_type == 'unknown_face':
                # 使用人脸区域的哈希值作为唯一标识
                if bbox is not None:
                    x1, y1, x2, y2 = bbox
                    # 确保坐标在有效范围内
                    h, w = frame.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    # 裁剪区域并缩小以加快哈希计算
                    face_roi = frame[y1:y2, x1:x2]
                    face_small = cv2.resize(face_roi, (32, 32))
                    face_hash = str(hash(face_small.tobytes()))
                    unique_id = f"{anomaly_type}_{face_hash}"
                else:
                    # 缩小全图以加快哈希计算
                    frame_small = cv2.resize(frame, (64, 64))
                    img_hash = str(hash(frame_small.tobytes()))
                    unique_id = f"{anomaly_type}_{img_hash}"
            else:
                return

            # 检查去重
            now = time.time()
            last_time = self.anomaly_save_records.get(unique_id, 0)
            if now - last_time < self.anomaly_save_interval:
                # 距离上次保存不足设定的时间间隔，跳过保存
                return
            self.anomaly_save_records[unique_id] = now

            # 生成时间戳
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            time_display = datetime.now().strftime("%H:%M:%S")
            
            # 根据异常类型生成文件名和标注信息
            if anomaly_type == 'fire':
                filename = f"火焰_{timestamp}.jpg"
                label_text = "火焰"
                color = (255, 0, 0)  # 红色
            elif anomaly_type == 'smoke':
                filename = f"烟雾_{timestamp}.jpg"
                label_text = "烟雾"
                color = (128, 128, 128)  # 灰色
            elif anomaly_type == 'unknown_plate':
                plate_number = detection_info if detection_info else "unknown"
                filename = f"未登记车牌_{plate_number}_{timestamp}.jpg"
                label_text = f"车牌: {plate_number} (未登记)"
                color = (255, 0, 0)  # 红色
            elif anomaly_type == 'unknown_face':
                filename = f"未知人脸_{timestamp}.jpg"
                label_text = "未知人脸"
                color = (255, 0, 0)  # 红色
            else:
                return
            
            # 添加标注信息到图像
            # 转换为PIL图像用于绘制
            img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            
            # 如果提供了边界框坐标，绘制边界框
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                # 绘制边界框
                draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)
                
                # 在边界框上方添加标签文本
                draw.text((x1, max(0, y1 - 30)), label_text, font=self.font, fill=color)
                
                # 在底部添加时间戳
                draw.text((10, img_pil.height - 30), f"{time_display} - {label_text}", font=self.font, fill=(255, 255, 0))
            else:
                # 如果没有边界框，只在底部添加标签和时间
                draw.text((10, img_pil.height - 30), f"{time_display} - {label_text}", font=self.font, fill=(255, 255, 0))
            
            # 将PIL图像转回OpenCV格式
            annotated_frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
            
            # 保存图像
            save_path = os.path.join(self.history_folder, filename)
            cv2.imwrite(save_path, annotated_frame)
            
        except Exception as e:
            print(f"保存异常图像失败: {e}")

def main():
    # 解析命令行参数
    args = parse_args()
    
    # 提示默认检测目标为图片
    print("=" * 60)
    print("异常情况检测系统 - 默认检测目标为图片文件")
    print("支持图片、视频和摄像头输入，使用--source参数指定输入源")
    print("例如: python integrated_detection_system.py --source test.jpg")
    print("=" * 60)
    
    # 创建并运行检测系统
    detection_system = IntegratedDetectionSystem(args)
    detection_system.run()

if __name__ == "__main__":
    main() 