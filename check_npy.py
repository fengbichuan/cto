
import numpy as np
import os

# --- 1. 修改这里 ---
# 替换成你 img.npy 文件的【绝对路径】
# 根据你的日志，它应该在 '/home/fengbichuan/Experiment/ISIC-2018/isic2018/NumpyData/img.npy' 或类似位置
NPY_FILE_PATH = '/home/fengbichuan/data/NumpyData/img.npy'

# --- 2. 运行脚本 ---
if not os.path.exists(NPY_FILE_PATH):
    print(f"错误: 找不到文件 {NPY_FILE_PATH}")
    print("请检查路径是否正确。")
else:
    print(f"正在加载: {NPY_FILE_PATH} ...")
    
    # 加载 .npy 文件
    imgs = np.load(NPY_FILE_PATH)
    
    # 打印数组的完整形状
    print(f"Numpy 数组的完整形状 (shape): {imgs.shape}")
    
    # 假设形状是 (N, H, W, C)
    if imgs.ndim == 4:
        print(f"这代表:")
        print(f"  图像数量 (N): {imgs.shape[0]}")
        print(f"  图像高度 (H): {imgs.shape[1]}")
        print(f"  图像宽度 (W): {imgs.shape[2]}")
        print(f"  图像通道 (C): {imgs.shape[3]}")
        
        print("\n" + "="*30)
        print(f"🔥 你的 .npy 文件中的图像尺寸是: {imgs.shape[1]} x {imgs.shape[2]}")
        print("="*30)
    else:
        print(f"无法识别的形状维度: {imgs.ndim}。期望是 4D (N, H, W, C)。")