
"""
## Multi-Stage Progressive Image Restoration
## Syed Waqas Zamir, Aditya Arora, Salman Khan, Munawar Hayat, Fahad Shahbaz Khan, Ming-Hsuan Yang, and Ling Shao
## https://arxiv.org/abs/2102.02808
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pdb import set_trace as stx
import time
from dehazeformer_pool import *
import cv2
import numpy as np
from PIL import Image
from Seg.nets.unet import Unet as unet

##########################################################################
def conv(in_channels, out_channels, kernel_size, bias=False, stride = 1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size//2), bias=bias, stride = stride)


##########################################################################
## Channel Attention Layer
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16, bias=False):
        super(CALayer, self).__init__()
        # global average pooling: feature --> point
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # feature channel downscale and upscale --> channel weight
        self.conv_du = nn.Sequential(
                nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=bias),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=bias),
                nn.Sigmoid()
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y


##########################################################################
## Channel Attention Block (CAB)
class CAB(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, bias, act):
        super(CAB, self).__init__()
        modules_body = []
        modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))
        modules_body.append(act)
        modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))

        self.CA = CALayer(n_feat, reduction, bias=bias)
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res = self.CA(res)
        res += x
        return res

##########################################################################
## Supervised Attention Module
class SAM(nn.Module):
    def __init__(self, n_feat, kernel_size, bias):
        super(SAM, self).__init__()
        self.conv1 = conv(n_feat, n_feat, kernel_size, bias=bias)
        self.conv2 = conv(n_feat, 3, kernel_size, bias=bias)
        self.conv3 = conv(3, n_feat, kernel_size, bias=bias)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x, x_img):
        x1 = self.conv1(x)
        img = self.conv2(x) + x_img
        x2 = self.conv3(img)
        x2 = torch.sigmoid(x2)
        x1 = x1*x2
        x1 = x1+x
        return x1, img

##########################################################################
## U-Net

class Encoder(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, scale_unetfeats, csff,segmantic=False,window_size=8,
                 embed_dims=[64, 128, 256, 128, 64],
                 mlp_ratios=[2., 4., 4., 2., 2.],
                 depths=[10, 10, 10, 4, 4],
                 num_heads=[2, 4, 6, 1, 1],
                 attn_ratio=[1 / 4, 1 / 2, 3 / 4, 0, 0],
                 conv_type=['DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv'],
                 norm_layer=[RLN, RLN, RLN, RLN, RLN]):
        super(Encoder, self).__init__()
        self.segmantic = segmantic
        self.encoder_level1 = [CAB(n_feat,                     kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        self.encoder_level2 = [CAB(2*n_feat,     kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        self.encoder_level3 = [CAB(4*n_feat, kernel_size, reduction, bias=bias, act=act) for _ in range(2)]

        self.encoder_level1 = nn.Sequential(*self.encoder_level1)
        self.encoder_level2 = nn.Sequential(*self.encoder_level2)
        self.encoder_level3 = nn.Sequential(*self.encoder_level3)


        self.down12  = DownSample(n_feat, 2*n_feat)
        self.down23  = DownSample(2*n_feat,4*n_feat)

        # Cross Stage Feature Fusion (CSFF)
        if csff:
            #self.csff_enc1 = nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=bias)#测试第二种融合方式这个要保留
            # self.csff_enc2 = nn.Conv2d(2 * n_feat, 2 * n_feat, kernel_size=1, bias=bias)
            # self.csff_enc3 = nn.Conv2d(4 * n_feat, 4 * n_feat, kernel_size=1,
            #                            bias=bias)
            #
            # self.csff_dec1 = nn.Conv2d(n_feat, n_feat, kernel_size=1, bias=bias)
            # self.csff_dec2 = nn.Conv2d(2 * n_feat, 2 * n_feat, kernel_size=1, bias=bias)
            # self.csff_dec3 = nn.Conv2d(4 * n_feat, 4 * n_feat, kernel_size=1,
            #                            bias=bias)
            self.csff_enc1 = BasicLayer(network_depth=sum(depths), dim=embed_dims[0], depth=depths[0],
                                         num_heads=num_heads[0], mlp_ratio=mlp_ratios[0],
                                         norm_layer=norm_layer[0], window_size=window_size,
                                         attn_ratio=attn_ratio[0], attn_loc='last', conv_type=conv_type[0])

            self.csff_enc2 = BasicLayer(network_depth=sum(depths), dim=embed_dims[1], depth=depths[1],
                                         num_heads=num_heads[1], mlp_ratio=mlp_ratios[1],
                                         norm_layer=norm_layer[1], window_size=window_size,
                                         attn_ratio=attn_ratio[1], attn_loc='last', conv_type=conv_type[1])

            self.csff_enc3 = BasicLayer(network_depth=sum(depths), dim=embed_dims[2], depth=depths[2],
                                         num_heads=num_heads[2], mlp_ratio=mlp_ratios[2],
                                         norm_layer=norm_layer[2], window_size=window_size,
                                         attn_ratio=attn_ratio[2], attn_loc='last', conv_type=conv_type[2])

            self.csff_dec1 = BasicLayer(network_depth=sum(depths), dim=embed_dims[0], depth=depths[0],
                                         num_heads=num_heads[0], mlp_ratio=mlp_ratios[0],
                                         norm_layer=norm_layer[0], window_size=window_size,
                                         attn_ratio=attn_ratio[0], attn_loc='last', conv_type=conv_type[0])

            self.csff_dec2 = BasicLayer(network_depth=sum(depths), dim=embed_dims[1], depth=depths[1],
                                         num_heads=num_heads[1], mlp_ratio=mlp_ratios[1],
                                         norm_layer=norm_layer[1], window_size=window_size,
                                         attn_ratio=attn_ratio[1], attn_loc='last', conv_type=conv_type[1])

            self.csff_dec3 = BasicLayer(network_depth=sum(depths), dim=embed_dims[2], depth=depths[2],
                                         num_heads=num_heads[2], mlp_ratio=mlp_ratios[2],
                                         norm_layer=norm_layer[2], window_size=window_size,
                                         attn_ratio=attn_ratio[2], attn_loc='last', conv_type=conv_type[2])
    def forward(self, x, decoder_outs=None, encoder_outs=None):
        segmantic = self.segmantic
        enc1 = self.encoder_level1(x)  # 64x256x256
        if (decoder_outs is not None and segmantic == True):
            enc1 = enc1 + self.csff_enc1(decoder_outs[0]) + self.csff_dec1(encoder_outs[0])
            #enc1 = enc1 +decoder_outs[0] +encoder_outs[0]

            # print('Yes')
        x = self.down12(enc1)

        enc2 = self.encoder_level2(x)
        if (decoder_outs is not None and segmantic == True):
            enc2 = enc2 + self.csff_enc2(decoder_outs[1]) + self.csff_dec2(encoder_outs[1])
            #enc2 = enc2 + decoder_outs[1] +encoder_outs[1]

        x = self.down23(enc2)

        enc3 = self.encoder_level3(x)
        if (decoder_outs is not None and segmantic == True):
            enc3 = enc3 + self.csff_enc3(decoder_outs[2]) + self.csff_dec3(encoder_outs[2])
           # enc3 = enc3 + decoder_outs[2] + encoder_outs[2]
           
        return [enc1, enc2, enc3]

class Decoder(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, scale_unetfeats):
        super(Decoder, self).__init__()

        self.decoder_level1 = [CAB(n_feat,                     kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        self.decoder_level2 = [CAB(2*n_feat,     kernel_size, reduction, bias=bias, act=act) for _ in range(2)]
        self.decoder_level3 = [CAB(4*n_feat, kernel_size, reduction, bias=bias, act=act) for _ in range(2)]

        self.decoder_level1 = nn.Sequential(*self.decoder_level1)
        self.decoder_level2 = nn.Sequential(*self.decoder_level2)
        self.decoder_level3 = nn.Sequential(*self.decoder_level3)

        self.skip_attn1 = CAB(n_feat,                 kernel_size, reduction, bias=bias, act=act)
        self.skip_attn2 = CAB(2*n_feat, kernel_size, reduction, bias=bias, act=act)

        self.up21  = SkipUpSample(2*n_feat, n_feat)
        self.up32  = SkipUpSample(4*n_feat, 2*n_feat)

    def forward(self, outs):
        enc1, enc2, enc3 = outs
        dec3 = self.decoder_level3(enc3)

        x = self.up32(dec3, self.skip_attn2(enc2))
        dec2 = self.decoder_level2(x)

        x = self.up21(dec2, self.skip_attn1(enc1))
        dec1 = self.decoder_level1(x)

        return [dec1,dec2,dec3]
class Conv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, NL='relu', same_padding=False, bn=False):
        super(Conv2d, self).__init__()
        padding = int((kernel_size - 1) / 2) if same_padding else 0
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.1, affine=True) if bn else None
        if NL == 'relu':
            self.relu = nn.ReLU(inplace=True)
        elif NL == 'prelu':
            self.relu = nn.PReLU()
        elif NL == 'lrelu':
            self.relu = nn.LeakyReLU(0.2, True)
        else:
            self.relu = None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x
##########################################################################
##---------- Resizing Modules ----------    
class DownSample(nn.Module):
    def __init__(self, in_channels,s_factor):
        super(DownSample, self).__init__()
        self.down = nn.Sequential(nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=False),
                                  nn.Conv2d(in_channels, 2*in_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        x = self.down(x)
        return x

class UpSample(nn.Module):
    def __init__(self, in_channels,out_channels):
        super(UpSample, self).__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x):
        x = self.up(x)
        return x

class SkipUpSample(nn.Module):
    def __init__(self, in_channels,out_channels):
        super(SkipUpSample, self).__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False))

    def forward(self, x, y):
        x = self.up(x)
        x = x + y
        return x

##########################################################################
## Original Resolution Block (ORB)
class ORB(nn.Module):
    def __init__(self, n_feat, kernel_size, reduction, act, bias, num_cab):
        super(ORB, self).__init__()
        modules_body = []
        modules_body = [CAB(n_feat, kernel_size, reduction, bias=bias, act=act) for _ in range(num_cab)]
        modules_body.append(conv(n_feat, n_feat, kernel_size))
        self.body = nn.Sequential(*modules_body)

    def forward(self, x):
        res = self.body(x)
        res += x
        return res

##########################################################################
class ORSNet(nn.Module):
    def __init__(self, n_feat, scale_orsnetfeats, kernel_size, reduction, act, bias, scale_unetfeats, num_cab):
        super(ORSNet, self).__init__()

        self.orb1 = ORB(n_feat, kernel_size, reduction, act, bias, num_cab)
        self.orb2 = ORB(n_feat, kernel_size, reduction, act, bias, num_cab)
        self.orb3 = ORB(n_feat, kernel_size, reduction, act, bias, num_cab)

    def forward(self, x):
        x = self.orb1(x)#1xx128x128
        x = self.orb2(x)#1x56x128x128
        x = self.orb3(x)#1x56x128x128

        return x


##########################################################################
class MPRNet(nn.Module):
    def __init__(self, in_c=3, out_c=3, n_feat=64, scale_unetfeats=20, scale_orsnetfeats=16, num_cab=8, kernel_size=3, reduction=4, bias=False,window_size=8,
                 embed_dims=[64, 128, 256, 128, 64],
                 mlp_ratios=[2., 4., 4., 2., 2.],
                 depths=[10, 10, 10, 4, 4],
                 num_heads=[2, 4, 6, 1, 1],
                 attn_ratio=[1 / 4, 1 / 2, 3 / 4, 0, 0],
                 conv_type=['DWConv', 'DWConv', 'DWConv', 'DWConv', 'DWConv'],
                 norm_layer=[RLN, RLN, RLN, RLN, RLN] ):
        super(MPRNet, self).__init__()

        act=nn.PReLU()
        self.shallow_feat1 = nn.Sequential(conv(in_c, n_feat, kernel_size, bias=bias))
        self.shallow_feat2 = nn.Sequential(conv(in_c, n_feat, kernel_size, bias=bias))

        # Cross Stage Feature Fusion (CSFF)
        self.stage1_encoder = Encoder(n_feat, kernel_size, reduction, act, bias, scale_unetfeats, csff=True,segmantic=True)#segmantic为Ture时，使用语义信息
        self.stage1_decoder = Decoder(n_feat, kernel_size, reduction, act, bias, scale_unetfeats)


        self.stage3_orsnet = ORSNet(n_feat, scale_orsnetfeats, kernel_size, reduction, act, bias, scale_unetfeats, num_cab,)


        self.sam23 = SAM(n_feat, kernel_size=1, bias=bias)
        
        self.concat23  = conv(n_feat*2, n_feat, kernel_size, bias=bias)
        self.tail     = conv(n_feat, out_c, kernel_size, bias=bias)


        self.net = unet(num_classes=35, backbone="vgg")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.net.load_state_dict(torch.load("./Seg/model_data/ep096-loss0.218-val_loss0.190.pth", map_location=device))
    def forward(self, x3_img):
        # ---------------第一阶段，获取语义信息------------------------------------------------------
        seg_out= self.net(x3_img)
        # ---------------第二阶段，结合语义信息对降质信息进行处理----------------------------------------
        x2 = self.shallow_feat1(x3_img)
        feat2 = self.stage1_encoder(x2, seg_out[0], seg_out[1])
        res2 = self.stage1_decoder(feat2)
        #-----------------------------------------------
        x3_samfeats, stage2_img = self.sam23(res2[0], x3_img)
        #----------------第三阶段第一步，将来自第一阶段的特征信息与第二阶段提取的特征进行融合----------------------
        x3 = self.shallow_feat2(x3_img)
        x3_cat = self.concat23(torch.cat([x3, x3_samfeats], 1))
        # ---------------第三阶段第二步，将来自第一阶段的特征信息与第二阶段提取的特征进行融合-------------------------------
        x3_cat = self.stage3_orsnet(x3_cat)
        stage3_img = self.tail(x3_cat)
        return [stage3_img+x3_img, stage2_img]
    def freeze_backbone(self):
            for param in self.net.parameters():
                param.requires_grad = False
            print("冻结语义参数成功")