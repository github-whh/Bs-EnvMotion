import numpy as np
from PIL import Image
import matplotlib.cm as cm

def apply_viridis(gray):
    """
    将灰度图映射为 viridis 彩色图
    参数: gray - 灰度图numpy数组 (0~255 或 0~1)
    返回: RGB彩色图 numpy数组 (H, W, 3), uint8类型
    """
    # 归一化到 [0,1]
    if gray.max() > 1:
        gray = gray.astype(np.float32) / 255.0
    else:
        gray = gray.astype(np.float32)
    gray = np.clip(gray, 0, 1)

    # viridis 着色
    rgba = cm.viridis(gray)
    rgb = (rgba[..., :3] * 255 + 0.5).astype(np.uint8)
    return rgb

def add_building_blue(building_mask_path, image_path, use_viridis=True):
    """
    核心封装函数：建筑位置永远变为柔和蓝色，背景可选viridis渲染
    
    参数：
        building_mask_path: building.png 路径
        image_path: 需要处理的图片路径
        use_viridis: True=背景应用viridis彩色渲染，False=背景保持原图灰度
    
    返回：
        处理完成的RGB图像 numpy数组 (H, W, 3), uint8
    """
    # 1. 读取建筑mask —— 【修复点】只要像素>0就是建筑（通用二值图）
    building = np.array(Image.open(building_mask_path).convert('L'))
    mask = (building > 0)  # 👈 修复这里！！！

    # 打印查看（方便调试）
    print(f"建筑像素数量: {mask.sum()}")

    # 2. 读取待处理灰度图
    gray_img = np.array(Image.open(image_path).convert('L'))

    # 3. 处理背景：可选viridis / 保持灰度
    if use_viridis:
        rgb_img = apply_viridis(gray_img)
    else:
        rgb_img = np.stack([gray_img, gray_img, gray_img], axis=-1)

    # 4. 建筑位置强制变柔和蓝色
    soft_blue = np.array([0, 0, 255], dtype=np.uint8)
    rgb_img[mask] = soft_blue

    return rgb_img

# ------------------- 使用示例 -------------------
if __name__ == '__main__':
    BUILDING_PATH = "/home/haohan/OpenSTL/OpenSTL/specific/building.png"
    INPUT_IMAGE = "/home/haohan/OpenSTL/OpenSTL/specific/building.png"
    OUTPUT_PATH = "/home/haohan/OpenSTL/OpenSTL/specific/building_blue.png"

    # False = 保持灰度背景 + 建筑变蓝
    result_image = add_building_blue(BUILDING_PATH, INPUT_IMAGE, use_viridis=False)

    # 保存
    Image.fromarray(result_image).save(OUTPUT_PATH)
    print(f"处理完成，已保存到：{OUTPUT_PATH}")