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
# --- (重要) 确保你在这里导入了 structure_loss 和 poly_lr ---
from util import * # 假设 structure_loss 和 poly_lr 在 util.py 中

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
            
            # --- (已修改) ---
            # 1. 从 batch 中获取所有预处理好的数据
            volume_batch = sampled_batch['image']
            label_batch = sampled_batch['label']
            edges_batch = sampled_batch['edges'] # <-- (新) 直接获取
            
            # 2. (关键) 一次性将所有数据移到 GPU
            #    (推荐: 在 DataLoader 中设置 pin_memory=True)
            volume_batch = volume_batch.cuda(non_blocking=True)
            label_batch = label_batch.cuda(non_blocking=True)
            edges_batch = edges_batch.cuda(non_blocking=True)
            
            # --- (已移除) ---
            # (移除了所有旧的CPU处理代码)
            # 移除: label_batch.dim() 检查
            # 移除: get_gt_bnd(...)
            # 移除: label_batch[label_batch != 0] = 1
            # 移除: label_batch.float()
            # -------------------------------

            with autocast():
                if "panet" in self.opt.model['name']:
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out, panet_out = self.net(volume_batch)
                    
                    loss_swin = structure_loss(swin_out, label_batch)
                    loss_panet = structure_loss(panet_out, label_batch)
                    loss = structure_loss(lateral_map_3, label_batch) + \
                           structure_loss(lateral_map_2, label_batch) + \
                           structure_loss(lateral_map_1, label_batch) + \
                           3 * dice_loss(edge_map, edges_batch) + loss_swin + loss_panet 
                else:
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out = self.net(volume_batch)
                    
                    loss_swin = structure_loss(swin_out, label_batch)
                    loss = structure_loss(lateral_map_3, label_batch) + \
                           structure_loss(lateral_map_2, label_batch) + \
                           structure_loss(lateral_map_1, label_batch) + \
                           3 * dice_loss(edge_map, edges_batch) + loss_swin # <-- (已修改) 使用 edges_batch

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
                
                # --- (已修改) ---
                # 1. 获取预处理好的数据
                # (注意: 你的val_loss没有用'edges', 所以我们只取 'image' 和 'label')
                volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
                
                # 2. 移动到 GPU
                volume_batch = volume_batch.cuda(non_blocking=True)
                label_batch = label_batch.cuda(non_blocking=True)

                # --- (已移除) ---
                # (移除了所有旧的CPU处理代码)
                # -------------------------------

                if "panet" in self.opt.model['name']:
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out, panet_out = self.net(volume_batch)
                    
                    val_loss_swin = structure_loss(swin_out, label_batch)
                    val_loss_panet = structure_loss(panet_out, label_batch)
                    val_loss = dice_loss(lateral_map_1, label_batch) + val_loss_swin + val_loss_panet
                else:
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out = self.net(volume_batch)
                    
                    val_loss_swin = structure_loss(swin_out, label_batch)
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