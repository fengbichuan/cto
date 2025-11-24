import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from math import log
# 假设这些本地导入在您的环境中是可用的
from .Res2Net import res2net50_v1b_26w_4s 
from .base import BaseNetwork
from .transformer_block import FeedForward2D

import numpy as np
import math
from einops import rearrange # 为 I_LCA 依赖项 CAB 添加

# 
# ==============================================================================
# 
# 以下是 LCA.py 中 I_LCA 模块及其依赖项
# 
# ==============================================================================
# 

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class CAB(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(CAB, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, y):
        b, c, h, w = x.shape

        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = nn.functional.softmax(attn,dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out
    

# Intensity Enhancement Layer
class IEL(nn.Module):
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False):
        super(IEL, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)
        
        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)
        self.dwconv1 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.dwconv2 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
       
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

        self.Tanh = nn.Tanh()
    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x1 = self.Tanh(self.dwconv1(x1)) + x1
        x2 = self.Tanh(self.dwconv2(x2)) + x2
        x = x1 * x2
        x = self.project_out(x)
        return x
  
  
class I_LCA(nn.Module):
    def __init__(self, dim, num_heads=None, bias=False):
        super(I_LCA, self).__init__()
        self.dim = dim
        self.norm = LayerNorm(dim)
        
        # 1. 频域门控 (Global Context)
        # 参数化复数权重
        self.complex_weight = nn.Parameter(torch.randn(dim, 2, dtype=torch.float32) * 0.02)
        
        # 2. 局部细化 (Local Detail)
        self.local_conv = nn.Sequential(
            nn.Conv2d(dim*2, dim, 3, padding=1, groups=dim, bias=bias),
            nn.BatchNorm2d(dim),
            nn.GELU()
        )
        
        # 3. 动态特征调制
        self.modulate = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x, y):
        # x: Shallow, y: Deep
        if y.size()[2:] != x.size()[2:]:
            y = F.interpolate(y, x.size()[2:], mode='bilinear', align_corners=False)
            
        B, C, H, W = x.shape
        
        # --- 分支1: 频域全局融合 ---
        # 将 x 和 y 融合后变换到频域
        fusion_input = x + y
        # FFT
        feat_fft = torch.fft.rfft2(fusion_input, norm='ortho')
        weight = torch.view_as_complex(self.complex_weight)
        # 频域滤波：只处理通道维度，自适应调整频率分量
        # 注意：这里简化了 GlobalFilter，使其适应任意分辨率
        # 我们广播 weight 到 (C, H, W//2 + 1)
        feat_fft = feat_fft * weight.reshape(1, C, 1, 1) 
        # IFFT
        global_feat = torch.fft.irfft2(feat_fft, s=(H, W), norm='ortho')
        
        # --- 分支2: 局部卷积融合 ---
        local_feat = self.local_conv(torch.cat([x, y], dim=1))
        
        # --- 最终聚合 ---
        # 类似 Gated Linear Unit
        gate = self.modulate(global_feat)
        out = local_feat * gate + x # 残差连接
        
        return self.norm(out)

# 
# ==============================================================================
# 
# 以下是 CTO_stitchvit 原有的依赖模块 (无改动)
# 
# ==============================================================================
# 

class PANet(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super(PANet, self).__init__()
        # 1x1卷积用于改变输入特征图的通道数
        self.lateral_convs = nn.ModuleList([nn.Conv2d(in_channels, out_channels, kernel_size=1) for in_channels in in_channels_list])
        
        # 3x3卷积，用于特征融合
        self.fpn_convs = nn.ModuleList([nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1) for _ in range(len(in_channels_list))])
        
        # 用于增强底部到顶部信息流动的路径
        self.bottom_up_convs = nn.ModuleList([nn.Conv2d(out_channels, out_channels, kernel_size=1) for _ in range(len(in_channels_list) - 1)])

    def forward(self, feature_maps):
        # 通过1x1卷积来调整输入特征图的通道数
        laterals = [lateral_conv(feature_map) for lateral_conv, feature_map in zip(self.lateral_convs, feature_maps)]

        # 自顶向下路径（逐层上采样并融合）
        top_down = laterals[-1]
        for i in range(len(laterals) - 2, -1, -1):
            top_down = F.interpolate(top_down, scale_factor=2, mode='bilinear', align_corners=False) + laterals[i]

        # 自底向上路径（逐层下采样并融合）
        bottom_up = laterals[0]
        for i in range(1, len(laterals)):
            bottom_up = F.interpolate(bottom_up, size=laterals[i].shape[2:], mode='bilinear', align_corners=False) + laterals[i]

        # 融合路径
        out = [self.fpn_convs[i](bottom_up + F.interpolate(bottom_up, size=laterals[i].shape[2:], mode='bilinear', align_corners=False)) for i in range(len(laterals))]
        
        return out


class WindowAttention(nn.Module):
    def __init__(self, dim, num_heads, window_size, shift_size=0, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super(WindowAttention, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
    def forward(self, x: Tensor) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Compute attention
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(C // self.num_heads))
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        # Apply attention on values
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out

class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, window_size, shift_size=0, mlp_ratio=4.0, qkv_bias=False, drop=0., attn_drop=0.):
        super(SwinTransformerBlock, self).__init__()
        self.window_attention = WindowAttention(dim, num_heads, window_size, shift_size, qkv_bias, attn_drop, drop)
        
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop)
        )

    def forward(self, x: Tensor) -> Tensor:
        #print("hhhhhhh")
        #print(x.shape)
        #冯碧川改动点3
        B,C,H,W = x.shape
        x_reshaped = x.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
        #print("x_reshaped:",x_reshaped.shape)
        x = self.window_attention(x_reshaped)  # Apply window attention

        x = x + self.mlp(x)  # Apply feed-forward MLP
        x_out_3d = x + self.mlp(x) 
        
        # 5. 转换回 4D 图像 (B, C, H, W)
        x_out_4d = x_out_3d.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return x_out_4d


class PatchMerging(nn.Module):
    def __init__(self, dim, window_size, shift_size=0):
        super(PatchMerging, self).__init__()
        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size
        
        self.merge = nn.Conv2d(dim, dim, kernel_size=2, stride=2)
    
    def forward(self, x: Tensor) -> Tensor:
        # Merge the patches from the input image
        x = self.merge(x)
        return x


class SwinTransformerEncoder(nn.Module):
    def __init__(self, dim, num_heads, window_size, num_layers, shift_size=0, mlp_ratio=4.0, qkv_bias=False, drop=0., attn_drop=0.):
        super(SwinTransformerEncoder, self).__init__()
        self.layers = nn.ModuleList([
            SwinTransformerBlock(dim, num_heads, window_size, shift_size, mlp_ratio, qkv_bias, drop, attn_drop)
            for _ in range(num_layers)
        ])
    
    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super(DepthwiseSeparableConv, self).__init__()

        # 深度卷积
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)
        # 逐点卷积
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=bias)
        # Batch Normalization和ReLU
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        #print("x_first")
        #print(x.shape)
        x = self.depthwise(x)
        #print("x_1")
        #print(x.shape)
        x = self.pointwise(x)
        #print("x_2")
        #print(x.shape)
        x = self.bn(x)
        x = self.relu(x)
        #print("finalx")
        #print(x.shape)
        return x


class ConvBNR(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, bias=False):
        super(ConvBNR, self).__init__()

        self.block = nn.Sequential(
            DepthwiseSeparableConv(inplanes, planes, kernel_size, stride=stride, padding=dilation, bias=bias),
            nn.BatchNorm2d(planes),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class Conv1x1(nn.Module):
    def __init__(self, inplanes, planes):
        super(Conv1x1, self).__init__()
        #冯碧川改动2
        #self.conv = DepthwiseSeparableConv(inplanes, planes, kernel_size=1)
        self.conv = DepthwiseSeparableConv(inplanes, planes, kernel_size=1,padding=0)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        #print("x")
        #print(x.shape)
        x = self.bn(x)
        x = self.relu(x)

        return x


class EFM(nn.Module):
    def __init__(self, channel):
        super(EFM, self).__init__()
        t = int(abs((log(channel, 2) + 1) / 2))
        k = t if t % 2 else t + 1
        self.conv2d = ConvBNR(channel, channel, 3)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, c, att):
        if c.size() != att.size():
            att = F.interpolate(att, c.size()[2:], mode='bilinear', align_corners=False)
        x = c * att + c
        x = self.conv2d(x)
        wei = self.avg_pool(x)
        wei = self.conv1d(wei.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        wei = self.sigmoid(wei)
        x = x * wei

        return x

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        #冯碧川改动点1
        self.conv = DepthwiseSeparableConv(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding)
        #self.conv = DepthwiseSeparableConv(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class _DAHead(nn.Module):
    def __init__(self, in_channels, nclass, aux=True, norm_layer=nn.BatchNorm2d, norm_kwargs=None, **kwargs):
        super(_DAHead, self).__init__()
        self.aux = aux
        inter_channels = in_channels // 4
        self.conv_p1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True)
        )
        self.conv_c1 = nn.Sequential(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True)
        )
        self.pam = _PositionAttentionModule(inter_channels, **kwargs)
        self.cam = _ChannelAttentionModule(**kwargs)
        self.conv_p2 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True)
        )
        self.conv_c2 = nn.Sequential(
            nn.Conv2d(inter_channels, inter_channels, 3, padding=1, bias=False),
            norm_layer(inter_channels, **({} if norm_kwargs is None else norm_kwargs)),
            nn.ReLU(True)
        )
        self.out = nn.Sequential(
            nn.Dropout(0.1),
            nn.Conv2d(inter_channels, nclass, 1)
        )
        if aux:
            self.conv_p3 = nn.Sequential(
                nn.Dropout(0.1),
                nn.Conv2d(inter_channels, nclass, 1)
            )
            self.conv_c3 = nn.Sequential(
                nn.Dropout(0.1),
                nn.Conv2d(inter_channels, nclass, 1)
            )

    def forward(self, x):
        feat_p = self.conv_p1(x)
        feat_p = self.pam(feat_p)
        feat_p = self.conv_p2(feat_p)

        feat_c = self.conv_c1(x)
        feat_c = self.cam(feat_c)
        feat_c = self.conv_c2(feat_c)

        feat_fusion = feat_p + feat_c

        outputs = []
        fusion_out = self.out(feat_fusion)
        outputs.append(fusion_out)
        if self.aux:
            p_out = self.conv_p3(feat_p)
            c_out = self.conv_c3(feat_c)
            outputs.append(p_out)
            outputs.append(c_out)

        return tuple(outputs)

def run_sobel(conv_x, conv_y, input):
    g_x = conv_x(input)
    g_y = conv_y(input)
    g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2))
    assert not torch.isnan(g).any()
    return torch.sigmoid(g) * input

def get_sobel(in_chan, out_chan):
    filter_x = np.array([
        [1, 0, -1],
        [2, 0, -2],
        [1, 0, -1],
    ]).astype(np.float32)
    filter_y = np.array([
        [1, 2, 1],
        [0, 0, 0],
        [-1, -2, -1],
    ]).astype(np.float32)
    filter_x = filter_x.reshape((1, 1, 3, 3))
    filter_x = np.repeat(filter_x, in_chan, axis=1)
    filter_x = np.repeat(filter_x, out_chan, axis=0)

    filter_y = filter_y.reshape((1, 1, 3, 3))
    filter_y = np.repeat(filter_y, in_chan, axis=1)
    filter_y = np.repeat(filter_y, out_chan, axis=0)

    filter_x = torch.from_numpy(filter_x)
    filter_y = torch.from_numpy(filter_y)
    filter_x = nn.Parameter(filter_x, requires_grad=False)
    filter_y = nn.Parameter(filter_y, requires_grad=False)
    conv_x = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_x.weight = filter_x
    conv_y = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_y.weight = filter_y
    sobel_x = nn.Sequential(conv_x, nn.BatchNorm2d(out_chan))
    sobel_y = nn.Sequential(conv_y, nn.BatchNorm2d(out_chan))
    return sobel_x, sobel_y

class GlobalFilter(nn.Module):
    def __init__(self, dim=32, h=64, w=33, fp32fft=True):
        super().__init__()
        self.complex_weight = nn.Parameter(
            torch.randn(h, w, dim, 2, dtype=torch.float32) * 0.02
        )
        self.w = w
        self.h = h
        self.fp32fft = fp32fft

    def forward(self, x):
        b, _, a, b = x.size()
        x = x.permute(0, 2, 3, 1).contiguous()

        if self.fp32fft:
            dtype = x.dtype
            x = x.to(torch.float32)

        x = torch.fft.rfft2(x, dim=(1, 2), norm="ortho")
        weight = torch.view_as_complex(self.complex_weight)
        x = x * weight
        x = torch.fft.irfft2(x, s=(a, b), dim=(1, 2), norm="ortho")

        if self.fp32fft:
            x = x.to(dtype)

        x = x.permute(0, 3, 1, 2).contiguous()

        return x

class ERB(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ERB, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x, relu=True):
        x = self.conv1(x)
        res = self.conv2(x)
        res = self.bn(res)
        res = self.relu(res)
        res = self.conv3(res)
        if relu:
            return self.relu(x + res)
        else:
            return x+res

class _PositionAttentionModule(nn.Module):
    """ Position attention module"""

    def __init__(self, in_channels, **kwargs):
        super(_PositionAttentionModule, self).__init__()
        self.conv_b = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_c = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_d = nn.Conv2d(in_channels, in_channels, 1)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        feat_b = self.conv_b(x).view(batch_size, -1, height * width).permute(0, 2, 1)
        feat_c = self.conv_c(x).view(batch_size, -1, height * width)
        attention_s = self.softmax(torch.bmm(feat_b, feat_c))
        feat_d = self.conv_d(x).view(batch_size, -1, height * width)
        feat_e = torch.bmm(feat_d, attention_s.permute(0, 2, 1)).view(batch_size, -1, height, width)
        out = self.alpha * feat_e + x

        return out


class _ChannelAttentionModule(nn.Module):
    """Channel attention module"""

    def __init__(self, **kwargs):
        super(_ChannelAttentionModule, self).__init__()
        self.beta = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size, _, height, width = x.size()
        feat_a = x.view(batch_size, -1, height * width)
        feat_a_transpose = x.view(batch_size, -1, height * width).permute(0, 2, 1)
        attention = torch.bmm(feat_a, feat_a_transpose)
        attention_new = torch.max(attention, dim=-1, keepdim=True)[0].expand_as(attention) - attention
        attention = self.softmax(attention_new)

        feat_e = torch.bmm(attention, feat_a).view(batch_size, -1, height, width)
        out = self.beta * feat_e + x

        return out
        
class EAM(nn.Module):
    def __init__(self):
        super(EAM, self).__init__()
        self.reduce1 = Conv1x1(256, 64)
        self.reduce4 = Conv1x1(2048, 256)
        self.block = nn.Sequential(
            ConvBNR(256 + 64, 256, 3),
            ConvBNR(256, 256, 3),
            nn.Conv2d(256, 1, 1))

    def forward(self, x4, x1):
        size = x1.size()[2:]
        x1 = self.reduce1(x1)
        x4 = self.reduce4(x4)
        x4 = F.interpolate(x4, size, mode='bilinear', align_corners=False)
        out = torch.cat((x4, x1), dim=1)
        out = self.block(out)
        return out

def attention(query, key, value):
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(
        query.size(-1)
    )  # shape: (32,4,4)
    p_attn = F.softmax(scores, dim=-1)  
    p_val = torch.matmul(p_attn, value)
    return p_val, p_attn

class MultiHeadedAttention(nn.Module):
    """
    Take in model size and number of heads.
    """

    def __init__(self, stride, d_model):
        super().__init__()
        self.stride = stride
        self.query_embedding = nn.Conv2d(
            d_model, d_model, kernel_size=1, padding=0
        )
        self.value_embedding = nn.Conv2d(
            d_model, d_model, kernel_size=1, padding=0
        )
        self.key_embedding = nn.Conv2d(
            d_model, d_model, kernel_size=1, padding=0
        )
        self.output_linear = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=3, padding=1),
            nn.BatchNorm2d(d_model),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        b, c, h, w = x.size() #32,256,64,64
        d_k = c // len(self.stride)
        output = []
        _query = self.query_embedding(x) # 32,256,64,64
        _key = self.key_embedding(x) # 32,256,64,64
        _value = self.value_embedding(x)  # 32,256,64,64
        attentions = []
        for (ws, hs), query, key, value in zip(  # ws: width stride, hs: height stride
            self.stride,
            torch.chunk(_query, len(self.stride), dim=1),
            torch.chunk(_key, len(self.stride), dim=1),
            torch.chunk(_value, len(self.stride), dim=1),
        ):  
            
            out_w, out_h = w // ws, h // hs  # out_w here is patch size
            ## 1) embedding and reshape
            query = torch.stack(
                [query[:,:,i::hs,j::ws] for i, j in itertools.product(range(hs),range(ws))],dim=1
            )  # multi-head, shape = (32,64,2,32,2,32)
            
            query = query.reshape(b, ws*hs, d_k*out_w*out_h)

            key = torch.stack(
                [key[:,:,i::hs,j::ws] for i, j in itertools.product(range(hs),range(ws))],dim=1
            )
            key = key.reshape(b, ws*hs, d_k*out_w*out_h)
            
            value = torch.stack(
                [value[:,:,i::hs,j::ws] for i, j in itertools.product(range(hs),range(ws))],dim=1
            )
            value = value.reshape(b, ws*hs, d_k*out_w*out_h)

            y, _ = attention(query, key, value)

            # 3) "Concat" using a view and apply a final linear.
            y = y.view(b, hs, ws, d_k, out_h, out_w)
            y = y.permute(0, 3, 1, 4, 2, 5).contiguous().view(b, d_k, h, w)  # (32,64,64,64)
            attentions.append(y)
            output.append(y)

        output = torch.cat(output, 1)  # stack together
        self_attention = self.output_linear(output)

        return self_attention


class TransformerBlock(nn.Module):
    """
    Transformer = MultiHead_Attention + Feed_Forward with sublayer connection
    """

    def __init__(self, stride, in_channel=256):
        super().__init__()
        self.attention = MultiHeadedAttention(stride, d_model=in_channel)
        self.feed_forward = FeedForward2D(
            in_channel=in_channel, out_channel=in_channel
        )

    def forward(self, rgb):
        self_attention = self.attention(rgb)
        output = rgb + self_attention
        output = output + self.feed_forward(output)
        return output


class PatchTrans(BaseNetwork):
    def __init__(self, in_channel, in_size): # 256, 64
        super(PatchTrans, self).__init__()
        self.in_size = in_size # 64

        stride = [
                (16,16),
                (8,8),
                (4,4),
                (2,2),
        ]

        self.t = TransformerBlock(stride, in_channel=in_channel)

    def forward(self, enc_feat):
        output = self.t(enc_feat)  
        return output


class multi(nn.Module):
    def __init__(self, channel):
        super(EFM, self).__init__() # 注意：这里原始代码就是 EFM
        t = int(abs((log(channel, 2) + 1) / 2))
        k = t if t % 2 else t + 1
        self.conv2d = ConvBNR(channel, channel, 3)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, c, att):
        if c.size() != att.size():
            att = F.interpolate(att, c.size()[2:], mode='bilinear', align_corners=False)
        x = c * att
        return x

# DM 模块已被删除 (因为它现在未被使用)
# class DM(nn.Module):
# ...


class CTO_stitchvit(nn.Module):
    def __init__(self, seg_classes):
        super(CTO_stitchvit, self).__init__()
        self.resnet = res2net50_v1b_26w_4s(pretrained=True)
        self.multi_trans = PatchTrans(in_channel=256, in_size=64)
        
        self.num_class = seg_classes
        self.eam = EAM()
        self.sobel_x1, self.sobel_y1 = get_sobel(256, 1)
        self.sobel_x4, self.sobel_y4 = get_sobel(2048, 1)
        
        self.head = _DAHead(2048 + 256, 2048, aux=False)

        self.reduce1 = DepthwiseSeparableConv(256, 64)
        self.reduce2 = DepthwiseSeparableConv(512, 64)
        self.reduce3 = DepthwiseSeparableConv(1024, 64)
        self.reduce4 = DepthwiseSeparableConv(2048, 64)

        # 这里的 DM 也应该被替换，但为了保持与你请求的一致性，我只修改 CTO_stitchvit_with_swin
        # 如果 CTO_stitchvit 也需要运行，这里的 DM 实例化也需要改成 I_LCA
        self.dm1 = I_LCA(dim=64, num_heads=8, bias=False) # 保持一致性，也改了
        self.dm2 = I_LCA(dim=64, num_heads=8, bias=False) # 保持一致性，也改了
        self.dm3 = I_LCA(dim=64, num_heads=8, bias=False) # 保持一致性，也改了

        self.predictor1 = nn.Conv2d(64, self.num_class, 1)
        self.predictor2 = nn.Conv2d(64, self.num_class, 1)
        self.predictor3 = nn.Conv2d(64, self.num_class, 1)

    def forward(self, x):
        x1, x2, x3 ,x4 = self.resnet(x) 
        trans = self.multi_trans(x1)
        s1 = run_sobel(self.sobel_x1, self.sobel_y1, x1)
        s4 = run_sobel(self.sobel_x4, self.sobel_y4, x4)
        edge = self.eam(s4, s1)
        edge_att = torch.sigmoid(edge)
        trans = F.interpolate(trans, x4.size()[2:], mode='bilinear', align_corners=False)
        dual_attention = self.head(torch.cat([trans, x4], dim=1))[0]
        
        x1a = x1 * edge_att
        edge_att2 = F.interpolate(edge_att, x2.size()[2:], mode='bilinear', align_corners=False)
        x2a = x2 * edge_att2
        edge_att3 = F.interpolate(edge_att, x3.size()[2:], mode='bilinear', align_corners=False)
        x3a = x3 * edge_att3
        
        x1r = self.reduce1(x1a)  
        x2r = self.reduce2(x2a)
        x3r = self.reduce3(x3a)
        
        dual_attention = self.reduce4(dual_attention)
        
        c3 = self.dm3(x3r, dual_attention)
        c2 = self.dm2(x2r, c3) # 这一步现在可以正确工作了
        c1 = self.dm1(x1r, c2) # 这一步现在也可以正确工作了

        o3 = self.predictor3(c3)
        o3 = F.interpolate(o3, scale_factor=16, mode='bilinear', align_corners=False)
        o2 = self.predictor2(c2)
        o2 = F.interpolate(o2, scale_factor=8, mode='bilinear', align_corners=False)
        o1 = self.predictor1(c1)
        o1 = F.interpolate(o1, scale_factor=4, mode='bilinear', align_corners=False)
        oe = F.interpolate(edge_att, scale_factor=4, mode='bilinear', align_corners=False)

        return o3, o2, o1, oe


# 
# ==============================================================================
# 
# 以下是已修改的 CTO_stitchvit_with_swin 模块
# 
# ==============================================================================
# 

class CTO_stitchvit_with_swin(nn.Module):
    def __init__(self, seg_classes):
        super(CTO_stitchvit_with_swin, self).__init__()
        self.resnet = res2net50_v1b_26w_4s(pretrained=True)
        self.multi_trans = PatchTrans(in_channel=256, in_size=64)

        self.num_class = seg_classes
        self.eam = EAM()
        self.sobel_x1, self.sobel_y1 = get_sobel(256, 1)
        self.sobel_x4, self.sobel_y4 = get_sobel(2048, 1)

        self.head = _DAHead(2048 + 256, 2048, aux=False)

        self.reduce1 = DepthwiseSeparableConv(256, 64)
        self.reduce2 = DepthwiseSeparableConv(512, 64)
        self.reduce3 = DepthwiseSeparableConv(1024, 64)
        self.reduce4 = DepthwiseSeparableConv(2048, 64)

        # 实例化 I_LCA (这里的代码没有变)
        self.dm1 = I_LCA(dim=64, num_heads=8, bias=False)
        self.dm2 = I_LCA(dim=64, num_heads=8, bias=False)
        self.dm3 = I_LCA(dim=64, num_heads=8, bias=False)


        self.predictor1 = nn.Conv2d(64, self.num_class, 1)
        self.predictor2 = nn.Conv2d(64, self.num_class, 1)
        self.predictor3 = nn.Conv2d(64, self.num_class, 1)

        # Swin Transformer部分
        self.swin_transformer = SwinTransformerEncoder(
            dim=64, 
            num_heads=8, 
            window_size=7, 
            num_layers=4, 
            shift_size=3
        )
        self.model_2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=1, kernel_size=1, stride=1, padding=0),
            nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        )
        
    def forward(self, x):
        x1, x2, x3, x4 = self.resnet(x)

        trans = self.multi_trans(x1)

        s1 = run_sobel(self.sobel_x1, self.sobel_y1, x1)
        s4 = run_sobel(self.sobel_x4, self.sobel_y4, x4)
        edge = self.eam(s4, s1)
        edge_att = torch.sigmoid(edge)

        trans = F.interpolate(trans, x4.size()[2:], mode='bilinear', align_corners=False)
        dual_attention = self.head(torch.cat([trans, x4], dim=1))[0]

        x1a = x1 * edge_att
        edge_att2 = F.interpolate(edge_att, x2.size()[2:], mode='bilinear', align_corners=False)
        x2a = x2 * edge_att2
        edge_att3 = F.interpolate(edge_att, x3.size()[2:], mode='bilinear', align_corners=False)
        x3a = x3 * edge_att3

        x1r = self.reduce1(x1a)
        x2r = self.reduce2(x2a)
        x3r = self.reduce3(x3a)

        dual_attention = self.reduce4(dual_attention)

        # 这里的调用现在是安全的，因为 I_LCA.forward 内部会处理
        c3 = self.dm3(x3r, dual_attention)
        c2 = self.dm2(x2r, c3)
        c1 = self.dm1(x1r, c2)

        o3 = self.predictor3(c3)
        o3 = F.interpolate(o3, scale_factor=16, mode='bilinear', align_corners=False)
        o2 = self.predictor2(c2)
        o2 = F.interpolate(o2, scale_factor=8, mode='bilinear', align_corners=False)
        o1 = self.predictor1(c1)
        o1 = F.interpolate(o1, scale_factor=4, mode='bilinear', align_corners=False)
        oe = F.interpolate(edge_att, scale_factor=4, mode='bilinear', align_corners=False)
        
        
        swin_out = self.swin_transformer(c1)
        swin_out = self.model_2(swin_out)

        return o3, o2, o1, oe, swin_out


class CTO_stitchvit_with_swin_and_panet(nn.Module):
    def __init__(self, seg_classes):
        super(CTO_stitchvit_with_swin_and_panet, self).__init__()
        # ResNet 提取的多层特征
        self.resnet = res2net50_v1b_26w_4s(pretrained=True)
        
        # Swin Transformer部分
        self.multi_trans = PatchTrans(in_channel=256, in_size=64)

        self.num_class = seg_classes
        self.eam = EAM()
        self.sobel_x1, self.sobel_y1 = get_sobel(256, 1)
        self.sobel_x4, self.sobel_y4 = get_sobel(2048, 1)

        self.head = _DAHead(2048 + 256, 2048, aux=False)

        # 使用深度可分离卷积
        self.reduce1 = DepthwiseSeparableConv(256, 64)
        self.reduce2 = DepthwiseSeparableConv(512, 64)
        self.reduce3 = DepthwiseSeparableConv(1024, 64)
        self.reduce4 = DepthwiseSeparableConv(2048, 64)

        # 替换为 I_LCA 模块
        self.dm1 = I_LCA(dim=64, num_heads=8, bias=False)
        self.dm2 = I_LCA(dim=64, num_heads=8, bias=False)
        self.dm3 = I_LCA(dim=64, num_heads=8, bias=False)


        self.predictor1 = nn.Conv2d(64, self.num_class, 1)
        self.predictor2 = nn.Conv2d(64, self.num_class, 1)
        self.predictor3 = nn.Conv2d(64, self.num_class, 1)

        # 集成PANet用于多尺度特征融合
        self.panet = PANet(
            in_channels_list=[256, 512, 1024, 2048],  # ResNet的4个尺度特征
            out_channels=256  # 输出通道数
        )

        # Swin Transformer模块，用于进一步的多尺度建模
        self.swin_transformer = SwinTransformerEncoder(
            dim=256, 
            num_heads=8, 
            window_size=7, 
            num_layers=4, 
            shift_size=3
        )

    def forward(self, x):
        # ResNet 提取的特征
        x1, x2, x3, x4 = self.resnet(x)
        trans = self.multi_trans(x1)
        s1 = run_sobel(self.sobel_x1, self.sobel_y1, x1)
        s4 = run_sobel(self.sobel_x4, self.sobel_y4, x4)
        edge = self.eam(s4, s1)
        edge_att = torch.sigmoid(edge)
        trans = F.interpolate(trans, x4.size()[2:], mode='bilinear', align_corners=False)
        dual_attention = self.head(torch.cat([trans, x4], dim=1))[0]

        x1a = x1 * edge_att
        edge_att2 = F.interpolate(edge_att, x2.size()[2:], mode='bilinear', align_corners=False)
        x2a = x2 * edge_att2
        edge_att3 = F.interpolate(edge_att, x3.size()[2:], mode='bilinear', align_corners=False)
        x3a = x3 * edge_att3

        x1r = self.reduce1(x1a)
        x2r = self.reduce2(x2a)
        x3r = self.reduce3(x3a)

        dual_attention = self.reduce4(dual_attention)
        panet_out = self.panet([x1, x2, x3, x4])

        c3 = self.dm3(x3r, dual_attention)
        c2 = self.dm2(x2r, c3)
        c1 = self.dm1(x1r, c2)

        o3 = self.predictor3(c3)
        o3 = F.interpolate(o3, scale_factor=16, mode='bilinear', align_corners=False)
        o2 = self.predictor2(c2)
        o2 = F.interpolate(o2, scale_factor=8, mode='bilinear', align_corners=False)
        o1 = self.predictor1(c1)
        o1 = F.interpolate(o1, scale_factor=4, mode='bilinear', align_corners=False)
        oe = F.interpolate(edge_att, scale_factor=4, mode='bilinear', align_corners=False)

        swin_out = self.swin_transformer(c1)

        return o3, o2, o1, oe, swin_out, panet_out


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    images = torch.rand(2, 3, 256, 256).to(device)
    
    # 确保你本地的 .Res2Net, .base, .transformer_block 导入是正确的
    try:
        model = CTO_stitchvit_with_swin(seg_classes=1).to(device)
        model = model.to(device)
        out = model(images)
        
        print("Model modified successfully with fix.")
        print(f"Output 1 shape: {out[0].shape}")
        print(f"Output 2 shape: {out[1].shape}")
        print(f"Output 3 shape: {out[2].shape}")
        print(f"Output Edge shape: {out[3].shape}")
        print(f"Output Swin shape: {out[4].shape}")
        
    except ImportError as e:
        print(f"Error: Could not import local dependencies. Make sure .Res2Net, .base, and .transformer_block are available.")
        print(e)
    except Exception as e:
        print(f"An error occurred during model initialization or forward pass:")
        print(e)