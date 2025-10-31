import os
import imageio
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from MedISeg.unet2d.NetworkTrainer.network_inference import NetworkInference
from MedISeg.unet2d.NetworkTrainer.utils.accuracy import compute_metrics
from MedISeg.unet2d.NetworkTrainer.utils.post_process import *
from util import *
from network.enCTO import CTO_stitchvit_with_swin
from network.enCTO import CTO_stitchvit_with_swin_and_panet

class NetworkInference(NetworkInference):
    def __init__(self, opt):
        super().__init__(opt)
    
    def set_network(self):
        if "stitch" in self.opt.model['name']:
            if "panet" in self.opt.model['name']:  # 判断是否使用带PANet的模型
                self.net = CTO_stitchvit_with_swin_and_panet(self.opt.train['num_class'])
            else:
                self.net = CTO_stitchvit_with_swin(self.opt.train['num_class'])
        elif "vanilla" in self.opt.model['name']:
            self.net = CTO(self.opt.train['num_class'])
        else:
            raise TypeError("Model Type Error.")
        
        self.net = torch.nn.DataParallel(self.net, device_ids=self.opt.train['gpus'])
        self.net = self.net.cuda()

        # ----- load trained model ----- #
        print(f"=> loading trained model in {self.opt.test['model_path']}")
        checkpoint = torch.load(self.opt.test['model_path'])
        state_dict = self.net.state_dict()
        pretrained_dict = {k: v for k, v in checkpoint['state_dict'].items() if k in state_dict}
        state_dict.update(pretrained_dict)
        self.net.load_state_dict(state_dict)

        print("=> loaded model at epoch {}".format(checkpoint['epoch']))
        self.net = self.net.module
        self.net.eval()
    
    def run(self):
        metric_names = ['p_recall', 'p_precision', 'p_F1', 'miou']
        all_result = AverageMeterArray(len(metric_names))
        for i, data in enumerate(tqdm(self.test_loader)):
            input, gt, name = data['image'].cuda(), data['label'], data['name']
            tta = TTA_2d(flip=self.opt.test['flip'], rotate=self.opt.test['rotate'])
            input_list = tta.img_list(input)
            y_list = []
            
            # 推理阶段
            for x in input_list:
                x = torch.from_numpy(x.copy()).cuda()               
                if "panet" in self.opt.model['name']:
                    # 如果使用CTO_stitchvit_with_swin_and_panet，获取六个返回值
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out, panet_out = self.net(x)
                    y = panet_out  # 假设我们使用 `panet_out` 作为最终输出
                else:
                    # 如果使用CTO_stitchvit_with_swin，获取五个返回值
                    lateral_map_3, lateral_map_2, lateral_map_1, edge_map, swin_out = self.net(x)
                    y = lateral_map_1  # 假设我们使用 `lateral_map_1` 作为最终输出
                    
                y = torch.nn.Softmax(dim=1)(y)[:, 1]  # 获取预测的类别概率
                y = y.cpu().detach().numpy()
                y_list.append(y)

            y_list = tta.img_list_inverse(y_list)  # 反向变换
            output = np.mean(y_list, axis=0)  # 计算均值作为最终预测结果
            pred = (output > 0.5).astype(np.uint8)  # 使用阈值0.5进行二值化处理

            for j in range(pred.shape[0]):
                pred[j] = self.post_process(pred[j])  # 后处理
                metrics = compute_metrics(pred[j], gt[j], metric_names)
                
                if metrics[metric_names[0]] == -1:
                    continue
                
                all_result.update([metrics[metric_name] for metric_name in metric_names])
                
                # 保存结果
                if self.opt.test['save_flag']:
                    imageio.imwrite(os.path.join(self.opt.test['save_dir'], 'img', f'{name[j]}_pred.png'), (pred[j] * 255).astype(np.uint8))
                    imageio.imwrite(os.path.join(self.opt.test['save_dir'], 'img', f'{name[j]}_gt.png'), (gt[j].numpy() * 255).astype(np.uint8))
                    
                    # 保存输入图像
                    img_save = input[j].cpu().numpy().transpose(1, 2, 0)
                    img_save = img_save * (0.229, 0.224, 0.225) + (0.485, 0.456, 0.406)
                    img_save = (img_save * 255).astype(np.uint8)
                    imageio.imwrite(os.path.join(self.opt.test['save_dir'], 'img', f'{name[j]}_img.png'), img_save)

        for i in range(len(metric_names)):
            print(f"{metric_names[i]}: {all_result.avg[i]:.4f}", end='\t')

        result_avg = [[all_result.avg[i]*100 for i in range(len(metric_names))]]
        result_avg = pd.DataFrame(result_avg, columns=metric_names)
        result_avg.to_csv(os.path.join(self.opt.test['save_dir'], 'test_results.csv'), index=False)
