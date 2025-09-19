string type            # 检测类型: fire, smoke, plate, face
int32[] bbox            # 边界框 [x1, y1, x2, y2]
float32 confidence      # 置信度
string label            # 标签信息
string status           # 状态信息 (已登记/未登记，针对车牌和人脸) 