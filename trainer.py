import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm
import numpy as np
import logging
import imageio
import pandas as pd

# For mixed precision training
from torch.cuda.amp import GradScaler, autocast

# Custom modules (make sure you have the correct import paths)
from MedISeg.unet2d.NetworkTrainer.utils.losses_imbalance import DiceLoss
from MedISeg.unet2d.NetworkTrainer.network_trainer import NetworkTrainer
from MedISeg.unet2d.NetworkTrainer.utils.util import AverageMeter
from util import * # Custom utility functions you may have, like TTA, etc.

# Network model imports
from network.enCTO import CTO_stitchvit_with_swin
#from network.enCTO import CTO_stitchvit
from network.enCTO import CTO_stitchvit_with_swin_and_panet  # Import models 

# For metric computation (e.g., compute metrics during validation)
from MedISeg.unet2d.NetworkTrainer.utils.accuracy import compute_metrics


class netTrainer(NetworkTrainer):
    def __init__(self, opt):
        super().__init__(opt)
    
    def set_network(self):
        if "stitch" in self.opt.model['name']:
            if "panet" in self.opt.model['name']:  # 判断是否使用带PANet的模型
                self.net = CTO_stitchvit_with_swin_and_panet(self.opt.train['num_class'])
            else:
                self.net = CTO_stitchvit_with_swin(self.opt.train['num_class'])
                #self.net = CTO_stitchvit(self.opt.train['num_class'])
        elif "vanilla" in self.opt.model['name']:
            self.net = CTO(self.opt.train['num_class'])
        else:
            raise TypeError("Model Type Error.")
        
        self.net = torch.nn.DataParallel(self.net, device_ids=self.opt.train['gpus'])
        self.net = self.net.to(self.device)
    
    def train(self, scaler, dice_loss):
        self.net.train()
        losses = AverageMeter()
        for i_batch, sampled_batch in enumerate(self.train_loader):
            self.optimizer.zero_grad()
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            
            # --- 修复 1: 在归一化之前，用 [0, 255] 的标签计算 edges ---
            edges = torch.from_numpy(get_gt_bnd(label_batch.numpy())).cuda()
            
            # --- 修复 2: 移动到 GPU ---
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            # --- 修复 3 (关键): 归一化标签值 [0, 255] -> [0, 1] ---
            # 这将修复 2 通道输出时的 "index out of bounds" 崩溃
            label_batch[label_batch != 0] = 1
            label_batch = label_batch.long() # 确保为 long 类型以用于索引

            # --- 修复 4 (关键): 正确计算 weit_gray ---
            # 检查 volume_batch 是 [N, H, W, C] 还是 [N, C, H, W]
            if volume_batch.dim() == 4 and volume_batch.shape[3] == 3: # 格式: [N, H, W, C]
                # 1. 转换为 [N, C, H, W]
                temp_weit = volume_batch.permute(0, 3, 1, 2) # -> [4, 3, 256, 256]
                # 2. 取平均值
                weit_gray = torch.mean(temp_weit, dim=1, keepdim=True) # -> [4, 1, 256, 256]
            elif volume_batch.dim() == 4 and volume_batch.shape[1] == 3: # 格式: [N, C, H, W]
                # 1. 直接取平均值
                weit_gray = torch.mean(volume_batch, dim=1, keepdim=True) # -> [4, 1, 256, 256]
            else: # 假设已经是 1 通道
                weit_gray = volume_batch
            # --- 修复 4 结束 ---

            # 现在 label_batch 是 [0, 1]
            # 现在 weit_gray 是 [4, 1, 256, 256]
            # 可以安全地调用所有损失函数
            
            with autocast():
                if "panet" in self.opt.model['name']:
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out, panet_out = self.net(volume_batch)
                    
                    loss_swin = structure_loss(swin_out, label_batch, weit=weit_gray)
                    loss_panet = structure_loss(panet_out, label_batch, weit=weit_gray)
                    loss = structure_loss(lateral_map_3, label_batch, weit=weit_gray) + \
                           structure_loss(lateral_map_2, label_batch, weit=weit_gray) + \
                           structure_loss(lateral_map_1, label_batch, weit=weit_gray) + \
                           3 * dice_loss(edge_map, edges) + loss_swin + loss_panet
                else:
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out = self.net(volume_batch)
                    print("hhhhh")
                    print(lateral_map_3.shape)
                    print(lateral_map_2.shape)
                    print(lateral_map_1.shape)
                    print(edge_map.shape)
                    print(swin_out.shape)
                    print(f"--- DEBUG: label_batch unique values: {torch.unique(label_batch)}")
                    print(f"--- DEBUG: label_batch dtype: {label_batch.dtype}")
                    loss_swin = structure_loss(swin_out, label_batch, weit=weit_gray)
                    loss = structure_loss(lateral_map_3, label_batch, weit=weit_gray) + \
                           structure_loss(lateral_map_2, label_batch, weit=weit_gray) + \
                           structure_loss(lateral_map_1, label_batch, weit=weit_gray) + \
                           3 * dice_loss(edge_map, edges) + loss_swin

            scaler.scale(loss).backward()
            scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_value_(self.net.parameters(), self.opt.train['clip'])
            scaler.step(self.optimizer)
            scaler.update()
            
            losses.update(loss.item(), volume_batch.size(0))
        return losses.avg

    def val(self, dice_loss):
        self.net.eval()
        val_losses = AverageMeter()
        with torch.no_grad():
            for i_batch, sampled_batch in enumerate(self.val_loader):
                volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
                volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

                # --- 修复 1 (关键): 归一化标签值 [0, 255] -> [0, 1] ---
                label_batch[label_batch != 0] = 1
                label_batch = label_batch.long() 
                # --- 修复 1 结束 ---

                # --- 修复 2 (关键): 正确计算 weit_gray ---
                if volume_batch.dim() == 4 and volume_batch.shape[3] == 3: # 格式: [N, H, W, C]
                    temp_weit = volume_batch.permute(0, 3, 1, 2)
                    weit_gray = torch.mean(temp_weit, dim=1, keepdim=True)
                elif volume_batch.dim() == 4 and volume_batch.shape[1] == 3: # 格式: [N, C, H, W]
                    weit_gray = torch.mean(volume_batch, dim=1, keepdim=True)
                else: # 假设已经是 1 通道
                    weit_gray = volume_batch
                # --- 修复 2 结束 ---

                if "panet" in self.opt.model['name']:
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out, panet_out = self.net(volume_batch)
                    
                    val_loss_swin = structure_loss(swin_out, label_batch, weit=weit_gray)
                    val_loss_panet = structure_loss(panet_out, label_batch, weit=weit_gray)
                    val_loss = dice_loss(lateral_map_1, label_batch) + val_loss_swin + val_loss_panet
                else:
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out = self.net(volume_batch)
                    
                    val_loss_swin = structure_loss(swin_out, label_batch, weit=weit_gray)
                    val_loss = dice_loss(lateral_map_1, label_batch) + val_loss_swin

                val_losses.update(val_loss.item(), volume_batch.size(0))
        return val_losses.avg

    def run(self):
        num_epoch = self.opt.train['train_epochs']
        scaler = GradScaler()
        dice_loss = DiceLoss()
        self.logger.info("=> Initial learning rate: {:g}".format(self.opt.train['lr']))
        self.logger.info("=> Batch size: {:d}".format(self.opt.train['batch_size']))
        self.logger.info("=> Number of training iterations: {:d} * {:d}".format(num_epoch, int(len(self.train_loader))))
        self.logger.info("=> Training epochs: {:d}".format(self.opt.train['train_epochs']))

        dataprocess = tqdm(range(self.opt.train['start_epoch'], num_epoch))
        best_val_loss = 100.0    
        print('=> start training!')
        
        # 训练和验证的主循环
        for epoch in dataprocess:
            poly_lr(self.optimizer, self.opt.train['lr'], epoch, num_epoch)
            
            state = {'epoch': epoch + 1, 'state_dict': self.net.state_dict(), 'optimizer': self.optimizer.state_dict()}
            
            # 训练
            train_loss = self.train(scaler, dice_loss)
            # 验证
            val_loss = self.val(dice_loss)
            self.logger_results.info('{:d}\t{:.4f}\t{:.4f}'.format(epoch + 1, train_loss, val_loss))

            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_bestcheckpoint(state, self.opt.train['save_dir'])
                print(f'save best checkpoint at epoch {epoch}')
            
            # 中期保存
            if (epoch > self.opt.train['train_epochs'] / 2.) and (epoch % self.opt.train['checkpoint_freq'] == 0):
                save_checkpoint(state, epoch, self.opt.train['save_dir'], True)

    logging.info("training finished")