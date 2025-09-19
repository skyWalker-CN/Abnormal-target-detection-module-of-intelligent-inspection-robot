import sys
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                           QLabel, QPushButton, QFileDialog, QComboBox, QSlider,
                           QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox,
                           QTabWidget, QLineEdit, QGroupBox, QSplitter, QCheckBox,
                           QSpinBox, QDoubleSpinBox, QListWidget, QListWidgetItem,
                           QProgressDialog)
from PyQt5.QtGui import QImage, QPixmap, QFont, QIcon
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QSize, QThread
import shutil
from PIL import Image
from datetime import datetime
import csv
from integrated_detection_system import IntegratedDetectionSystem

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray, dict)
    
    def __init__(self, detection_system, source, is_camera=False):
        super().__init__()
        self.detection_system = detection_system
        self.source = source
        self.is_camera = is_camera
        self.running = True
        
    def run(self):
        # 打开视频流
        cap = cv2.VideoCapture(int(self.source) if self.source.isnumeric() else self.source)
        if not cap.isOpened():
            print(f"无法打开视频源: {self.source}")
            return
        
        # 处理帧
        frame_count = 0
        
        while self.running:
            ret, frame = cap.read()
            if not ret:
                if self.is_camera:
                    continue
                else:
                    break
            
            frame_count += 1
            
            # 处理当前帧
            annotated_frame, detections = self.detection_system.process_frame(
                frame.copy(), 
                frame_idx=frame_count,
                csv_writer=None
            )
            
            self.change_pixmap_signal.emit(annotated_frame, detections)
            
        # 释放资源
        cap.release()
        
    def stop(self):
        self.running = False
        self.wait()


class DetectionUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("巡检机器人异常检测系统")
        self.resize(1200, 800)
        
        # 初始化检测系统
        import argparse
        self.args = argparse.Namespace(
            source='0',
            fire_model='fire_smoke_best.pt',
            plate_model='plate_best.pt',
            face_model='yolov8n-face.pt',
            conf=0.3,
            save=False,
            output='results',
            whitelist='whitelist.txt',
            enable_fire=True,
            enable_plate=True,
            enable_face=True,
            plate_interval=60,
            face_interval=60,
            anomaly_interval=60,
            known_object_display_time=3
        )
        
        self.detection_system = None
        self.video_thread = None
        self.current_image = None
        self.detection_results = None
        
        self.init_ui()
        self.load_detection_system()
    
    def init_ui(self):
        # 创建中央窗口部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 创建主布局
        main_layout = QHBoxLayout(central_widget)
        
        # 创建左右分割部件
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        # 左侧面板 - 控制区
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # 创建检测模式组
        mode_group = QGroupBox("检测模式")
        mode_layout = QVBoxLayout(mode_group)
        
        # 检测模式选择下拉框
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["图片检测", "视频检测", "摄像头实时监测"])
        self.mode_combo.currentIndexChanged.connect(self.on_mode_changed)
        mode_layout.addWidget(self.mode_combo)
        
        # 文件选择按钮
        self.file_button = QPushButton("选择文件")
        self.file_button.clicked.connect(self.select_file)
        mode_layout.addWidget(self.file_button)
        
        # 摄像头选择
        camera_layout = QHBoxLayout()
        camera_layout.addWidget(QLabel("摄像头ID:"))
        self.camera_id = QSpinBox()
        self.camera_id.setMinimum(0)
        self.camera_id.setMaximum(10)
        self.camera_id.setValue(0)
        camera_layout.addWidget(self.camera_id)
        mode_layout.addLayout(camera_layout)
        
        # 开始/停止按钮
        button_layout = QHBoxLayout()
        self.start_button = QPushButton("开始检测")
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button = QPushButton("停止检测")
        self.stop_button.clicked.connect(self.stop_detection)
        self.stop_button.setEnabled(False)
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        mode_layout.addLayout(button_layout)
        
        left_layout.addWidget(mode_group)
        
        # 检测选项组
        option_group = QGroupBox("检测选项")
        option_layout = QVBoxLayout(option_group)
        
        # 启用检测选项
        self.enable_fire = QCheckBox("启用火焰烟雾检测")
        self.enable_fire.setChecked(True)
        self.enable_plate = QCheckBox("启用车牌检测")
        self.enable_plate.setChecked(True)
        self.enable_face = QCheckBox("启用人脸检测")
        self.enable_face.setChecked(True)
        
        option_layout.addWidget(self.enable_fire)
        option_layout.addWidget(self.enable_plate)
        option_layout.addWidget(self.enable_face)
        
        # 置信度滑块
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("置信度阈值:"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(1)
        self.conf_slider.setMaximum(100)
        self.conf_slider.setValue(30)  # 默认0.3
        self.conf_slider.valueChanged.connect(self.on_conf_changed)
        conf_layout.addWidget(self.conf_slider)
        self.conf_value = QLabel("0.30")
        conf_layout.addWidget(self.conf_value)
        option_layout.addLayout(conf_layout)
        
        # 保存结果选项
        self.save_results = QCheckBox("保存检测结果")
        self.save_results.setChecked(False)
        option_layout.addWidget(self.save_results)
        
        left_layout.addWidget(option_group)
        
        # 添加选项卡区域
        tabs = QTabWidget()
        
        # 白名单选项卡
        whitelist_tab = QWidget()
        whitelist_layout = QVBoxLayout(whitelist_tab)
        
        # 白名单表格
        self.whitelist_table = QTableWidget(0, 1)
        self.whitelist_table.setHorizontalHeaderLabels(["车牌号"])
        self.whitelist_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        whitelist_layout.addWidget(self.whitelist_table)
        
        # 白名单操作按钮
        wl_button_layout = QHBoxLayout()
        self.add_plate_edit = QLineEdit()
        self.add_plate_edit.setPlaceholderText("输入车牌号")
        wl_button_layout.addWidget(self.add_plate_edit)
        
        self.add_plate_button = QPushButton("添加")
        self.add_plate_button.clicked.connect(self.add_plate)
        wl_button_layout.addWidget(self.add_plate_button)
        
        self.remove_plate_button = QPushButton("删除")
        self.remove_plate_button.clicked.connect(self.remove_plate)
        wl_button_layout.addWidget(self.remove_plate_button)
        
        # 批量导入按钮
        self.import_plate_button = QPushButton("批量导入")
        self.import_plate_button.clicked.connect(self.import_plates)
        wl_button_layout.addWidget(self.import_plate_button)
        # 导出按钮
        self.export_plate_button = QPushButton("导出")
        self.export_plate_button.clicked.connect(self.export_plates)
        wl_button_layout.addWidget(self.export_plate_button)
        
        whitelist_layout.addLayout(wl_button_layout)
        
        # 添加检测间隔时间设置
        interval_group = QGroupBox("检测间隔设置")
        interval_layout = QVBoxLayout(interval_group)
        
        # 车牌检测间隔
        plate_interval_layout = QHBoxLayout()
        plate_interval_layout.addWidget(QLabel("车牌检测间隔时间(秒):"))
        self.plate_interval_spin = QSpinBox()
        self.plate_interval_spin.setMinimum(0)
        self.plate_interval_spin.setMaximum(300)
        self.plate_interval_spin.setValue(60)
        self.plate_interval_spin.valueChanged.connect(self.on_plate_interval_changed)
        plate_interval_layout.addWidget(self.plate_interval_spin)
        interval_layout.addLayout(plate_interval_layout)
        
        # 人脸检测间隔
        face_interval_layout = QHBoxLayout()
        face_interval_layout.addWidget(QLabel("人脸检测间隔时间(秒):"))
        self.face_interval_spin = QSpinBox()
        self.face_interval_spin.setMinimum(0)
        self.face_interval_spin.setMaximum(300)
        self.face_interval_spin.setValue(60)
        self.face_interval_spin.valueChanged.connect(self.on_face_interval_changed)
        face_interval_layout.addWidget(self.face_interval_spin)
        interval_layout.addLayout(face_interval_layout)
        
        # 异常去重间隔
        anomaly_interval_layout = QHBoxLayout()
        anomaly_interval_layout.addWidget(QLabel("异常去重时间间隔(秒):"))
        self.anomaly_interval_spin = QSpinBox()
        self.anomaly_interval_spin.setMinimum(0)
        self.anomaly_interval_spin.setMaximum(3600)
        self.anomaly_interval_spin.setValue(60)
        self.anomaly_interval_spin.valueChanged.connect(self.on_anomaly_interval_changed)
        anomaly_interval_layout.addWidget(self.anomaly_interval_spin)
        interval_layout.addLayout(anomaly_interval_layout)
        
        # 已知目标显示时间
        known_display_layout = QHBoxLayout()
        known_display_layout.addWidget(QLabel("已知目标显示时间(秒):"))
        self.known_display_spin = QSpinBox()
        self.known_display_spin.setMinimum(1)
        self.known_display_spin.setMaximum(10)
        self.known_display_spin.setValue(3)
        self.known_display_spin.valueChanged.connect(self.on_known_display_changed)
        known_display_layout.addWidget(self.known_display_spin)
        interval_layout.addLayout(known_display_layout)
        
        # 添加间隔时间组到左边面板
        left_layout.addWidget(interval_group)
        
        # 人脸选项卡
        face_tab = QWidget()
        face_layout = QVBoxLayout(face_tab)
        
        # 已知人脸列表
        self.face_list = QListWidget()
        self.face_list.setIconSize(QSize(64, 64))
        face_layout.addWidget(self.face_list)
        
        # 人脸操作按钮
        face_button_layout = QHBoxLayout()
        
        self.face_name_edit = QLineEdit()
        self.face_name_edit.setPlaceholderText("输入人脸姓名")
        face_button_layout.addWidget(self.face_name_edit)
        
        self.add_face_button = QPushButton("添加人脸")
        self.add_face_button.clicked.connect(self.add_face)
        face_button_layout.addWidget(self.add_face_button)
        
        self.remove_face_button = QPushButton("删除人脸")
        self.remove_face_button.clicked.connect(self.remove_face)
        face_button_layout.addWidget(self.remove_face_button)
        
        self.batch_face_button = QPushButton("批量导入人脸")
        self.batch_face_button.clicked.connect(self.batch_import_faces)
        face_button_layout.addWidget(self.batch_face_button)
        
        face_layout.addLayout(face_button_layout)
        
        # 添加选项卡
        tabs.addTab(whitelist_tab, "车牌白名单")
        tabs.addTab(face_tab, "已知人脸")
        
        left_layout.addWidget(tabs)
        
        # 右侧面板 - 显示区
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # 显示标签
        self.display_label = QLabel()
        self.display_label.setAlignment(Qt.AlignCenter)
        self.display_label.setMinimumSize(640, 480)
        self.display_label.setStyleSheet("background-color: black;")
        right_layout.addWidget(self.display_label)
        
        # 检测结果标签
        self.result_label = QLabel("等待检测...")
        self.result_label.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.result_label)
        
        # 将面板添加到分割器
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        
        # 设置分割器初始大小
        splitter.setSizes([300, 900])
        
        # 加载初始配置
        self.on_mode_changed(0)
        
    def load_detection_system(self):
        """加载检测系统"""
        try:
            self.detection_system = IntegratedDetectionSystem(self.args)
            self.load_whitelist()
            self.load_faces()
            self.result_label.setText("检测系统加载完成")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载检测系统失败: {str(e)}")
    
    def load_whitelist(self):
        """从文件加载白名单"""
        try:
            self.whitelist_table.setRowCount(0)
            if os.path.exists(self.args.whitelist):
                with open(self.args.whitelist, 'r', encoding='utf-8') as f:
                    for line in f:
                        plate = line.strip()
                        if plate:
                            row = self.whitelist_table.rowCount()
                            self.whitelist_table.insertRow(row)
                            self.whitelist_table.setItem(row, 0, QTableWidgetItem(plate))
        except Exception as e:
            QMessageBox.warning(self, "警告", f"加载白名单失败: {str(e)}")
    
    def load_faces(self):
        """加载已知人脸"""
        try:
            self.face_list.clear()
            face_folder = "know-face"
            if not os.path.exists(face_folder):
                os.makedirs(face_folder)
                
            for file in os.listdir(face_folder):
                if file.endswith(".npy"):
                    name = os.path.splitext(file)[0]
                    # 查找对应的图片文件
                    face_img = None
                    for img_ext in ['.jpg', '.png', '.jpeg']:
                        img_path = os.path.join(face_folder, name + img_ext)
                        if os.path.exists(img_path):
                            face_img = img_path
                            break
                    
                    item = QListWidgetItem(name)
                    
                    if face_img:
                        icon = QIcon(face_img)
                        item.setIcon(icon)
                    
                    self.face_list.addItem(item)
        except Exception as e:
            QMessageBox.warning(self, "警告", f"加载人脸失败: {str(e)}")
    
    def on_mode_changed(self, index):
        """检测模式变更"""
        if index == 0:  # 图片
            self.file_button.setEnabled(True)
            self.camera_id.setEnabled(False)
        elif index == 1:  # 视频
            self.file_button.setEnabled(True)
            self.camera_id.setEnabled(False)
        else:  # 摄像头
            self.file_button.setEnabled(False)
            self.camera_id.setEnabled(True)
    
    def on_conf_changed(self, value):
        """置信度变更"""
        conf = value / 100.0
        self.conf_value.setText(f"{conf:.2f}")
        if self.detection_system:
            self.args.conf = conf
            self.detection_system.args.conf = conf
            if hasattr(self.detection_system, 'fire_model'):
                self.detection_system.fire_model.conf = conf
            if hasattr(self.detection_system, 'plate_model'):
                self.detection_system.plate_model.conf = conf
            if hasattr(self.detection_system, 'face_model'):
                self.detection_system.face_model.conf = conf
    
    def select_file(self):
        """选择文件"""
        mode = self.mode_combo.currentIndex()
        if mode == 0:  # 图片
            file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")
        else:  # 视频
            file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov *.mkv)")
        
        if file_path:
            self.args.source = file_path
            self.result_label.setText(f"已选择文件: {os.path.basename(file_path)}")
    
    def start_detection(self):
        """开始检测"""
        # 直接默认全部检测开启，无需复选框
        self.args.enable_fire = True
        self.args.enable_plate = True
        self.args.enable_face = True
        self.args.save = self.save_results.isChecked() if hasattr(self, 'save_results') else False
        self.args.plate_interval = self.plate_interval_spin.value()
        self.args.face_interval = self.face_interval_spin.value()
        self.args.anomaly_interval = self.anomaly_interval_spin.value()
        self.args.known_object_display_time = self.known_display_spin.value()
        self.detection_system.args = self.args
        self.detection_system.plate_interval_time = self.args.plate_interval
        self.detection_system.face_interval_time = self.args.face_interval
        self.detection_system.anomaly_save_interval = self.args.anomaly_interval
        self.detection_system.registered_object_display_time = self.args.known_object_display_time
        # 重新加载模型（需要的话）
        self.detection_system.load_models()
        
        mode = self.mode_combo.currentIndex()
        if mode == 0:  # 图片
            if not os.path.isfile(self.args.source) or not self.args.source.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                QMessageBox.warning(self, "警告", "请选择有效的图片文件")
                return
            
            try:
                # 读取图像
                image = cv2.imread(self.args.source)
                if image is None:
                    QMessageBox.warning(self, "警告", f"无法读取图像: {self.args.source}")
                    return
                
                # 处理检测结果
                annotated_image, detections = self.detection_system.process_frame(image.copy())
                
                # 显示结果
                self.update_display(annotated_image, detections)
                
                # 保存结果
                if self.args.save:
                    output_dir = self.args.output
                    os.makedirs(output_dir, exist_ok=True)
                    output_path = os.path.join(output_dir, os.path.basename(self.args.source))
                    cv2.imwrite(output_path, annotated_image)
                    self.result_label.setText(f"检测结果已保存至: {output_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"处理图片失败: {str(e)}")
                
        elif mode == 1 or mode == 2:  # 视频或摄像头
            # 停止当前线程
            if self.video_thread is not None:
                self.stop_detection()
            
            if mode == 1 and (not os.path.isfile(self.args.source) or not self.args.source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))):
                QMessageBox.warning(self, "警告", "请选择有效的视频文件")
                return
            
            if mode == 2:
                self.args.source = str(self.camera_id.value())
            
            try:
                # 创建视频处理线程
                self.video_thread = VideoThread(self.detection_system, self.args.source, mode == 2)
                self.video_thread.change_pixmap_signal.connect(self.update_display)
                self.video_thread.start()
                
                # 更新UI状态
                self.start_button.setEnabled(False)
                self.stop_button.setEnabled(True)
                self.mode_combo.setEnabled(False)
                self.file_button.setEnabled(False)
                self.camera_id.setEnabled(False)
                
                self.result_label.setText("正在检测中...")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"启动视频检测失败: {str(e)}")
    
    def stop_detection(self):
        """停止检测"""
        if self.video_thread is not None and self.video_thread.isRunning():
            self.video_thread.stop()
            self.video_thread = None
        
        # 更新UI状态
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.mode_combo.setEnabled(True)
        self.on_mode_changed(self.mode_combo.currentIndex())
        
        self.result_label.setText("检测已停止")
    
    def update_display(self, image, detections):
        """更新显示区域"""
        self.current_image = image
        self.detection_results = detections
        
        # 转换图像格式用于显示
        h, w, ch = image.shape
        bytes_per_line = ch * w
        convert_to_Qt_format = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        qt_img = convert_to_Qt_format.rgbSwapped()
        
        # 调整大小以适应显示区域
        display_w = self.display_label.width()
        display_h = self.display_label.height()
        scaled_img = qt_img.scaled(display_w, display_h, Qt.KeepAspectRatio)
        
        # 显示图像
        self.display_label.setPixmap(QPixmap.fromImage(scaled_img))
        
        # 更新检测结果汇总
        if detections:
            result_text = f"检测结果: 火焰({len(detections['fire'])}), 烟雾({len(detections['smoke'])}), "
            result_text += f"车牌({len(detections['plates'])}), 人脸({len(detections['faces'])})"
            self.result_label.setText(result_text)
    
    def add_plate(self):
        """添加车牌到白名单"""
        plate = self.add_plate_edit.text().strip()
        if not plate:
            return
        
        # 检查是否已存在
        for row in range(self.whitelist_table.rowCount()):
            if self.whitelist_table.item(row, 0).text() == plate:
                QMessageBox.information(self, "提示", "该车牌已在白名单中")
                return
        
        # 添加到表格
        row = self.whitelist_table.rowCount()
        self.whitelist_table.insertRow(row)
        self.whitelist_table.setItem(row, 0, QTableWidgetItem(plate))
        
        # 保存到文件
        self.save_whitelist()
        
        # 清空输入框
        self.add_plate_edit.clear()
    
    def remove_plate(self):
        """从白名单删除车牌"""
        selected_rows = self.whitelist_table.selectedItems()
        if not selected_rows:
            QMessageBox.information(self, "提示", "请先选择要删除的车牌")
            return
        
        # 确认删除
        reply = QMessageBox.question(self, "确认删除", "确定要删除选中的车牌吗?",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            # 记录要删除的行索引
            rows_to_remove = set()
            for item in selected_rows:
                rows_to_remove.add(item.row())
            
            # 从后向前删除行，避免索引变化
            for row in sorted(list(rows_to_remove), reverse=True):
                self.whitelist_table.removeRow(row)
            
            # 保存到文件
            self.save_whitelist()
    
    def save_whitelist(self):
        """保存白名单到文件"""
        try:
            with open(self.args.whitelist, 'w', encoding='utf-8') as f:
                for row in range(self.whitelist_table.rowCount()):
                    plate = self.whitelist_table.item(row, 0).text()
                    f.write(f"{plate}\n")
            
            # 更新检测系统的白名单
            if self.detection_system:
                self.detection_system.whitelist = self.detection_system.load_whitelist(self.args.whitelist)
        except Exception as e:
            QMessageBox.warning(self, "警告", f"保存白名单失败: {str(e)}")
    
    def add_face(self):
        """添加人脸到已知人脸库"""
        name = self.face_name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "警告", "请输入人脸姓名")
            return
        
        # 选择人脸图片
        file_path, _ = QFileDialog.getOpenFileName(self, "选择人脸图片", "", "图片文件 (*.jpg *.jpeg *.png)")
        if not file_path:
            return
        
        try:
            # 检查人脸名是否已存在
            face_folder = "know-face"
            npy_path = os.path.join(face_folder, f"{name}.npy")
            if os.path.exists(npy_path):
                reply = QMessageBox.question(self, "确认覆盖", f"名为 {name} 的人脸已存在，要覆盖吗？",
                                         QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if reply == QMessageBox.No:
                    return
            
            # 确保目录存在
            os.makedirs(face_folder, exist_ok=True)
            
            # 保存图片副本
            img_ext = os.path.splitext(file_path)[1]
            img_path = os.path.join(face_folder, f"{name}{img_ext}")
            shutil.copy(file_path, img_path)
            
            # 读取图片并提取特征
            image = cv2.imread(file_path)
            if image is None:
                QMessageBox.warning(self, "警告", "无法读取图片")
                return
            
            # 使用检测系统的人脸检测器检测人脸
            if not hasattr(self.detection_system, 'face_model'):
                QMessageBox.warning(self, "警告", "人脸检测模型未加载")
                return
                
            results = self.detection_system.face_model(image)
            if len(results) == 0 or len(results[0].boxes) == 0:
                QMessageBox.warning(self, "警告", "未在图片中检测到人脸")
                return
            
            # 使用最大的脸
            boxes = results[0].boxes.xyxy.cpu().numpy()
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            largest_idx = np.argmax(areas)
            x1, y1, x2, y2 = map(int, boxes[largest_idx])
            
            # 提取特征
            feature = self.detection_system.extract_face_features(image, x1, y1, x2, y2)
            if feature is None:
                QMessageBox.warning(self, "警告", "提取人脸特征失败")
                return
            
            # 保存特征
            np.save(npy_path, feature)
            
            # 更新列表
            self.load_faces()
            self.face_name_edit.clear()
            
            # 更新检测系统的已知人脸
            self.detection_system.known_faces, self.detection_system.known_names = self.detection_system.load_known_faces()
            
            QMessageBox.information(self, "成功", f"已添加人脸: {name}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"添加人脸失败: {str(e)}")
    
    def remove_face(self):
        """删除已知人脸"""
        selected_items = self.face_list.selectedItems()
        if not selected_items:
            QMessageBox.information(self, "提示", "请先选择要删除的人脸")
            return
        
        # 确认删除
        reply = QMessageBox.question(self, "确认删除", "确定要删除选中的人脸吗?",
                                   QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            face_folder = "know-face"
            for item in selected_items:
                name = item.text()
                
                # 删除特征文件
                npy_path = os.path.join(face_folder, f"{name}.npy")
                if os.path.exists(npy_path):
                    os.remove(npy_path)
                
                # 删除图片文件
                for ext in ['.jpg', '.jpeg', '.png']:
                    img_path = os.path.join(face_folder, f"{name}{ext}")
                    if os.path.exists(img_path):
                        os.remove(img_path)
            
            # 更新列表
            self.load_faces()
            
            # 更新检测系统的已知人脸
            self.detection_system.known_faces, self.detection_system.known_names = self.detection_system.load_known_faces()
    
    def import_plates(self):
        """批量导入车牌白名单"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择车牌白名单文件", "", "文本文件 (*.txt);;CSV文件 (*.csv)")
        if not file_path:
            return
            
        try:
            imported_plates = []
            # 读取文件
            if file_path.lower().endswith('.csv'):
                with open(file_path, 'r', encoding='utf-8-sig') as f:
                    csv_reader = csv.reader(f)
                    for row in csv_reader:
                        if row and len(row) > 0:
                            plate = row[0].strip()
                            if plate:
                                imported_plates.append(plate)
            else:  # 文本文件
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        plate = line.strip()
                        if plate:
                            imported_plates.append(plate)
            
            # 添加到表格
            current_plates = set()
            # 获取当前表格中的车牌
            for row in range(self.whitelist_table.rowCount()):
                current_plates.add(self.whitelist_table.item(row, 0).text())
            
            # 添加新的车牌
            added_count = 0
            for plate in imported_plates:
                if plate not in current_plates:
                    row = self.whitelist_table.rowCount()
                    self.whitelist_table.insertRow(row)
                    self.whitelist_table.setItem(row, 0, QTableWidgetItem(plate))
                    current_plates.add(plate)
                    added_count += 1
            
            # 保存到文件
            self.save_whitelist()
            
            QMessageBox.information(self, "导入成功", f"成功导入 {added_count} 个车牌")
        except Exception as e:
            QMessageBox.critical(self, "导入失败", f"导入车牌失败: {str(e)}")
    
    def export_plates(self):
        """导出车牌白名单"""
        file_path, _ = QFileDialog.getSaveFileName(self, "导出车牌白名单", "", "文本文件 (*.txt);;CSV文件 (*.csv)")
        if not file_path:
            return
            
        try:
            # 写入文件
            if file_path.lower().endswith('.csv'):
                with open(file_path, 'w', newline='', encoding='utf-8-sig') as f:
                    csv_writer = csv.writer(f)
                    for row in range(self.whitelist_table.rowCount()):
                        plate = self.whitelist_table.item(row, 0).text()
                        csv_writer.writerow([plate])
            else:  # 文本文件
                with open(file_path, 'w', encoding='utf-8') as f:
                    for row in range(self.whitelist_table.rowCount()):
                        plate = self.whitelist_table.item(row, 0).text()
                        f.write(f"{plate}\n")
            
            QMessageBox.information(self, "导出成功", f"成功导出 {self.whitelist_table.rowCount()} 个车牌")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"导出车牌失败: {str(e)}")
    
    def batch_import_faces(self):
        """批量导入人脸"""
        # 选择包含人脸图片的目录
        dir_path = QFileDialog.getExistingDirectory(self, "选择人脸图片目录")
        if not dir_path:
            return
        
        # 确保目标目录存在
        face_folder = "know-face"
        os.makedirs(face_folder, exist_ok=True)
        
        # 获取所有图片文件
        image_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            image_files.extend([os.path.join(dir_path, f) for f in os.listdir(dir_path) 
                               if f.lower().endswith(ext)])
        
        if not image_files:
            QMessageBox.warning(self, "警告", "选择的目录中没有找到图片文件")
            return
        
        # 显示处理进度条
        progress = QProgressDialog("正在处理人脸图片...", "取消", 0, len(image_files), self)
        progress.setWindowTitle("批量导入人脸")
        progress.setWindowModality(Qt.WindowModal)
        progress.show()
        
        # 处理所有图片
        processed = 0
        success = 0
        
        try:
            for i, img_path in enumerate(image_files):
                if progress.wasCanceled():
                    break
                
                # 更新进度
                progress.setValue(i)
                progress.setLabelText(f"正在处理: {os.path.basename(img_path)}")
                
                # 从文件名获取人名
                basename = os.path.basename(img_path)
                name = os.path.splitext(basename)[0]
                
                # 读取图片
                image = cv2.imread(img_path)
                if image is None:
                    continue
                
                # 检测人脸
                results = self.detection_system.face_model(image)
                if len(results) == 0 or len(results[0].boxes) == 0:
                    continue
                
                # 使用最大的脸
                boxes = results[0].boxes.xyxy.cpu().numpy()
                areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                largest_idx = np.argmax(areas)
                x1, y1, x2, y2 = map(int, boxes[largest_idx])
                
                # 提取特征
                feature = self.detection_system.extract_face_features(image, x1, y1, x2, y2)
                if feature is None:
                    continue
                
                # 保存特征
                npy_path = os.path.join(face_folder, f"{name}.npy")
                np.save(npy_path, feature)
                
                # 保存图片副本
                img_ext = os.path.splitext(img_path)[1]
                dest_img_path = os.path.join(face_folder, f"{name}{img_ext}")
                shutil.copy(img_path, dest_img_path)
                
                success += 1
                processed += 1
            
            # 更新列表
            self.load_faces()
            
            # 更新检测系统的已知人脸
            self.detection_system.known_faces, self.detection_system.known_names = self.detection_system.load_known_faces()
            
            progress.setValue(len(image_files))
            QMessageBox.information(self, "导入完成", f"批量导入完成\n处理: {processed} 个图片\n成功: {success} 个人脸")
        
        except Exception as e:
            progress.cancel()
            QMessageBox.critical(self, "错误", f"批量导入人脸失败: {str(e)}")
    
    def on_plate_interval_changed(self, value):
        """车牌检测间隔时间变更"""
        self.args.plate_interval = value
        if self.detection_system:
            self.detection_system.plate_interval_time = value
    
    def on_face_interval_changed(self, value):
        """人脸检测间隔时间变更"""
        self.args.face_interval = value
        if self.detection_system:
            self.detection_system.face_interval_time = value
    
    def on_anomaly_interval_changed(self, value):
        """异常去重时间间隔变更"""
        self.args.anomaly_interval = value
        if self.detection_system:
            self.detection_system.anomaly_save_interval = value
    
    def on_known_display_changed(self, value):
        """已知目标显示时间变更"""
        self.args.known_object_display_time = value
        if self.detection_system:
            self.detection_system.registered_object_display_time = value
    
    def closeEvent(self, event):
        """窗口关闭事件"""
        # 停止视频线程
        if self.video_thread is not None and self.video_thread.isRunning():
            self.video_thread.stop()
        
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = DetectionUI()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main() 