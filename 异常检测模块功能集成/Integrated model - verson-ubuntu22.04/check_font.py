#!/usr/bin/env python3
"""
字体检查和测试工具
"""
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import subprocess

def check_system_fonts():
    """检查系统中的字体"""
    print("检查系统字体...")
    
    # 尝试使用fc-list命令列出系统字体
    try:
        result = subprocess.run(['fc-list', ':lang=zh'], stdout=subprocess.PIPE, text=True)
        fonts = result.stdout.split('\n')
        print(f"系统中的中文字体数量: {len(fonts)}")
        
        # 显示前5个
        for i, font in enumerate(fonts[:5]):
            if font.strip():
                print(f"  {i+1}. {font}")
        
        if len(fonts) > 5:
            print(f"  ...以及{len(fonts)-5}个其他字体")
    except Exception as e:
        print(f"无法列出系统字体: {e}")
    
    # 检查常见字体路径
    common_font_paths = [
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc", 
        "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    ]
    
    print("\n检查常见中文字体路径:")
    for path in common_font_paths:
        if os.path.exists(path):
            print(f"  ✅ {path}")
        else:
            print(f"  ❌ {path}")

def test_font_rendering():
    """测试字体渲染"""
    print("\n测试字体渲染...")
    
    # 创建一个空白图像
    img = np.ones((500, 800, 3), np.uint8) * 255
    
    # 转换为PIL图像
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    
    # 测试文本
    test_text = "测试文本 粤F06627"
    
    # 尝试找到可用的中文字体
    font_paths = [
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/wqy-microhei/wqy-microhei.ttc", 
        "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    ]
    
    # 测试默认字体
    try:
        print("  测试默认字体...")
        default_font = ImageFont.load_default()
        draw.text((50, 50), test_text + " (默认字体)", font=default_font, fill=(0, 0, 0))
        draw.text((50, 100), "Default Font Test", font=default_font, fill=(0, 0, 0))
    except Exception as e:
        print(f"  默认字体渲染失败: {e}")
    
    # 测试找到的第一个中文字体
    font_found = False
    for i, font_path in enumerate(font_paths):
        if os.path.exists(font_path):
            try:
                print(f"  测试字体: {font_path}")
                font = ImageFont.truetype(font_path, 30)
                draw.text((50, 150 + i*50), test_text + f" (字体 {i+1})", font=font, fill=(255, 0, 0))
                font_found = True
            except Exception as e:
                print(f"  字体 {font_path} 渲染失败: {e}")
    
    if not font_found:
        print("  未找到可用的中文字体")
    
    # 转回OpenCV格式并保存
    result_img = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    output_path = "font_test_result.jpg"
    cv2.imwrite(output_path, result_img)
    print(f"\n测试结果已保存到: {output_path}")
    
    # 尝试显示结果图像
    try:
        cv2.imshow("Font Test", result_img)
        print("按任意键关闭窗口...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"无法显示图像: {e}")

def main():
    """主函数"""
    print("=== 中文字体检查和测试工具 ===\n")
    
    # 检查系统字体
    check_system_fonts()
    
    # 测试字体渲染
    test_font_rendering()
    
    # 提供安装建议
    print("\n如果测试失败，请尝试安装中文字体:")
    print("  sudo apt update")
    print("  sudo apt install fonts-noto-cjk fonts-wqy-microhei fonts-wqy-zenhei")

if __name__ == "__main__":
    main() 