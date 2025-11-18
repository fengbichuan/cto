from skimage.morphology import dilation, disk
from MedISeg.unet2d.NetworkTrainer.utils.losses_imbalance import IOULoss,WCELoss
from MedISeg.unet2d.NetworkTrainer.utils.util import *
import torch
import torch.nn.functional as F
import numpy as np

# (新函数：添加到 util.py)
def get_single_bnd(gt_2d):
    """
    为数据加载器 (Dataset) 优化的版本。
    gt_2d: 输入的单个mask, 形状为 (H, W)，值可以为 0-255
    返回 (H, W) 的边缘 NumPy 数组
    """
    # 1. 确保 mask 是 0 或 1
    #    (注意：我们不再需要 .copy()，因为 get_gt_bnd 已经做了)
    gt_2d_binary = (gt_2d > 0).astype(np.uint8)
    
    # 2. 创建一个空的 2D 边缘图
    bnd_2d = np.zeros_like(gt_2d_binary).astype(np.uint8) # bnd 形状为 (H, W)
    
    # 3. 遍历所有类别（通常 gt_2d_binary.max() 只是 1）
    #    (这是从你原始的 get_gt_bnd 循环中提取的逻辑)
    for j in range(1, gt_2d_binary.max() + 1):
        
        _gt_2d_j = (gt_2d_binary == j).astype(np.uint8)
        
        # 4. 在 2D 数组上安全地使用 2D disk(2)
        _gt_dil_2d = dilation(_gt_2d_j, disk(2))
        
        # 5. 计算 2D 边界坐标 (布尔值数组)
        _bnd_2d_coords = (_gt_dil_2d - _gt_2d_j == 1)
        
        # 6. 使用 2D 坐标索引来更新 2D 的 bnd_2d
        bnd_2d[_bnd_2d_coords] = 1
            
    return bnd_2d # 返回 (H, W)

def get_gt_bnd(gt):
    """
    (*** 已修复 ***)
    gt: 输入的批次, 形状为 (B, H, W) 或 (B, H, W, C)
    始终返回 (B, H, W)
    """
    # 1. 确保 gt 是 (B, H, W)
    if gt.ndim == 4:
        gt = gt[..., 0] # 取第0个通道
        
    gt = (gt > 0).astype(np.uint8).copy()
    bnd = np.zeros_like(gt).astype(np.uint8) # bnd 形状为 (B, H, W)
    
    # 2. 遍历批次 (Batch)
    for i in range(gt.shape[0]):
        
        _mask_2d = gt[i] # _mask_2d 形状为 (H, W)
        
        # 3. 遍历所有类别（通常 _mask_2d.max() 只是 1）
        for j in range(1, _mask_2d.max() + 1):
            
            _gt_2d = (_mask_2d == j).astype(np.uint8).copy()
            
            # 4. 在 2D 数组上安全地使用 2D disk(2)
            _gt_dil_2d = dilation(_gt_2d, disk(2))
            
            # 5. 计算 2D 边界坐标 (布尔值数组)
            _bnd_2d_coords = (_gt_dil_2d - _gt_2d == 1)
            
            # 6. 使用 2D 坐标索引来更新 2D 的 bnd[i]
            bnd[i][_bnd_2d_coords] = 1
            
    return bnd # 返回 (B, H, W)

def poly_lr(optimizer, init_lr, curr_epoch, max_epoch, power=0.9):
    lr = init_lr * (1 - float(curr_epoch) / max_epoch) ** power
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def structure_loss(pred, mask):
    # pred (logits) 可能是低分辨率, e.g., (B, 1, 24, 32)
    # mask (label) 是高分辨率, e.g., (B, H, W)
    
    if len(mask.shape) == 3:
        mask = mask.unsqueeze(1) # mask -> (B, 1, H, W)
    
    WIOU = IOULoss(smooth=1)
    WCE = WCELoss()
    
    # --- (关键修复: 保留上采样) ---
    # 在计算损失前, 检查 pred 和 mask 的形状是否一致
    # 如果不一致, 将 pred 上采样到 mask 的大小
    # if pred.shape[2:] != mask.shape[2:]:
    #     pred = F.interpolate(pred, size=mask.shape[2:], mode='bilinear', align_corners=False)
    # --- 修复结束 ---
    
    iou_loss = WIOU(pred, mask)
    ce_loss = WCE(pred, mask)
    return (iou_loss + ce_loss)