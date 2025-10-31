from skimage.morphology import dilation, disk
from MedISeg.unet2d.NetworkTrainer.utils.losses_imbalance import IOULoss,WCELoss
from MedISeg.unet2d.NetworkTrainer.utils.util import *
import torch
import torch.nn.functional as F
import numpy as np


# def get_gt_bnd(gt):
#     # get ground truth boundary using dilation
#     gt = (gt > 0).astype(np.uint8).copy()
#     bnd = np.zeros_like(gt).astype(np.uint8)
#     for i in range(gt.shape[0]):
#         _mask = gt[i]
#         for j in range(1, _mask.max()+1):
#             # print("maskShape:", _mask.shape)
#             # print("maskSize:", _mask.size)
#             _gt = (_mask == j).astype(np.uint8).copy()
#             _gt_dil = dilation(_gt, disk(2))
#             bnd[i][_gt_dil - _gt == 1] = 1
#     return bnd
def get_gt_bnd(gt):
    """
    gt: 输入的批次, 形状为 (B, H, W, C), 例如 (32, 256, 256, 3)
    """
    # 将 gt 转换为二值（0或1）
    # gt 形状仍为 (B, H, W, C)
    gt = (gt > 0).astype(np.uint8).copy()
    
    # bnd 形状也为 (B, H, W, C)
    bnd = np.zeros_like(gt).astype(np.uint8)
    
    # 1. 遍历批次 (Batch)
    for i in range(gt.shape[0]):
        
        # _mask_3c 形状为 (H, W, C), 例如 (256, 256, 3)
        _mask_3c = gt[i]
        
        # 2. 假设3个通道相同, 只取第0个通道进行2D处理
        # _mask_2d 形状为 (H, W), 例如 (256, 256)
        _mask_2d = _mask_3c[:, :, 0]
        
        # 3. 遍历所有类别（通常 _mask_2d.max() 只是 1）
        for j in range(1, _mask_2d.max() + 1):
            
            # _gt_2d 形状为 (H, W)
            _gt_2d = (_mask_2d == j).astype(np.uint8).copy()
            
            # 4. 在 2D 数组上安全地使用 2D disk(2)
            # _gt_dil_2d 形状为 (H, W)
            _gt_dil_2d = dilation(_gt_2d, disk(2))
            
            # 5. 计算 2D 边界坐标 (布尔值数组)
            # _bnd_2d_coords 形状为 (H, W)
            _bnd_2d_coords = (_gt_dil_2d - _gt_2d == 1)
            
            # 6. 使用 2D 坐标索引来更新 3D 的 bnd[i]
            # Numpy 会自动将 (H, W) 的布尔索引应用到 (H, W, C) 数组上
            # 将所有通道上符合边界条件的位置都设为 1
            bnd[i][_bnd_2d_coords] = 1
            
    return bnd

def poly_lr(optimizer, init_lr, curr_epoch, max_epoch, power=0.9):
    lr = init_lr * (1 - float(curr_epoch) / max_epoch) ** power
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def structure_loss(pred,mask,weit=None):
    if len(mask.shape) == 3:
        mask = mask.unsqueeze(1)
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask.float(), kernel_size=31, stride=1, padding=15) - mask)
    WIOU = IOULoss(smooth=1)
    WCE = WCELoss()
    iou_loss = WIOU(pred,mask,weit)
    ce_loss = WCE(pred,mask,weit)
    return (iou_loss+ce_loss)