import rclpy
from rclpy.node import Node
from yolo_detector_msgs.msg import DetectionArray

class DetectionSubscriberNode(Node):
    def __init__(self):
        super().__init__('detection_subscriber_node')
        self.subscription = self.create_subscription(
            DetectionArray,
            'yolo_detections',
            self.detection_callback,
            10)
    
    def detection_callback(self, msg):
        self.get_logger().info(f'收到 {len(msg.detections)} 个检测结果')
        for i, detection in enumerate(msg.detections):
            self.get_logger().info(f'检测 {i+1}: 类型={detection.type}, 标签={detection.label}, 状态={detection.status}')

def main(args=None):
    rclpy.init(args=args)
    subscriber = DetectionSubscriberNode()
    rclpy.spin(subscriber)
    subscriber.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()