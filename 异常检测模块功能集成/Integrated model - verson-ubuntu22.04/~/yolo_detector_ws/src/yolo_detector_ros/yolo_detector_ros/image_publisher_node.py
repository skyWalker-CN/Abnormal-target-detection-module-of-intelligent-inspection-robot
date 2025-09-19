#!/usr/bin/env python3
import os
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import numpy as np

class ImagePublisherNode(Node):
    def __init__(self):
        super().__init__('image_publisher_node')
        
        # 声明参数
        self.declare_parameter('image_path', '')
        self.declare_parameter('video_path', '')
        self.declare_parameter('use_camera', False)
        self.declare_parameter('camera_id', 0)
        self.declare_parameter('publish_rate', 30.0)  # Hz
        
        # 获取参数
        self.image_path = self.get_parameter('image_path').value
        self.video_path = self.get_parameter('video_path').value
        self.use_camera = self.get_parameter('use_camera').value
        self.camera_id = self.get_parameter('camera_id').value
        self.publish_rate = self.get_parameter('publish_rate').value
        
        # 创建发布者
        self.publisher = self.create_publisher(Image, 'input_image', 10)
        
        # CV桥接器
        self.bridge = CvBridge()
        
        # 视频捕获对象
        self.cap = None
        
        # 初始化图像源
        if self.image_path and os.path.exists(self.image_path):
            self.get_logger().info(f"使用静态图像: {self.image_path}")
            self.img = cv2.imread(self.image_path)
            if self.img is None:
                self.get_logger().error(f"无法读取图像: {self.image_path}")
                return
            
            # 创建定时器发布静态图像
            self.timer = self.create_timer(1.0 / self.publish_rate, self.publish_static_image)
            
        elif self.video_path and os.path.exists(self.video_path):
            self.get_logger().info(f"使用视频文件: {self.video_path}")
            self.cap = cv2.VideoCapture(self.video_path)
            if not self.cap.isOpened():
                self.get_logger().error(f"无法打开视频: {self.video_path}")
                return
            
            # 创建定时器发布视频帧
            self.timer = self.create_timer(1.0 / self.publish_rate, self.publish_video_frame)
            
        elif self.use_camera:
            self.get_logger().info(f"使用摄像头: {self.camera_id}")
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                self.get_logger().error(f"无法打开摄像头: {self.camera_id}")
                return
            
            # 创建定时器发布摄像头帧
            self.timer = self.create_timer(1.0 / self.publish_rate, self.publish_video_frame)
            
        else:
            self.get_logger().error("未指定有效的图像源")
    
    def publish_static_image(self):
        """发布静态图像"""
        try:
            # 转换图像为ROS格式
            img_msg = self.bridge.cv2_to_imgmsg(self.img, "bgr8")
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = "camera"
            
            # 发布图像
            self.publisher.publish(img_msg)
            self.get_logger().debug("发布静态图像")
        except Exception as e:
            self.get_logger().error(f"发布图像失败: {e}")
    
    def publish_video_frame(self):
        """发布视频或摄像头帧"""
        if self.cap is None or not self.cap.isOpened():
            self.get_logger().error("视频捕获已关闭")
            return
        
        try:
            ret, frame = self.cap.read()
            if not ret:
                # 如果是视频文件，到达结尾时重新开始
                if self.video_path:
                    self.get_logger().info("视频结束，重新开始播放")
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = self.cap.read()
                    if not ret:
                        self.get_logger().error("无法重新读取视频")
                        return
                else:
                    self.get_logger().error("无法读取摄像头帧")
                    return
            
            # 转换图像为ROS格式
            img_msg = self.bridge.cv2_to_imgmsg(frame, "bgr8")
            img_msg.header.stamp = self.get_clock().now().to_msg()
            img_msg.header.frame_id = "camera"
            
            # 发布图像
            self.publisher.publish(img_msg)
            self.get_logger().debug("发布视频帧")
        except Exception as e:
            self.get_logger().error(f"发布视频帧失败: {e}")
    
    def destroy_node(self):
        # 清理资源
        if self.cap is not None:
            self.cap.release()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    image_publisher = ImagePublisherNode()
    rclpy.spin(image_publisher)
    image_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()