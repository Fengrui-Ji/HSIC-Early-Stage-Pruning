import torch.nn as nn
from collections import OrderedDict
import numpy as np

def conv_bn(inp, oup, stride):
    return nn.Sequential(OrderedDict([('conv', nn.Conv2d(inp, oup, 3, stride, 1, bias=False)), ('bn', nn.BatchNorm2d(oup)), ('relu', nn.ReLU6(inplace=True))]))

def conv_1x1_bn(inp, oup):
    return nn.Sequential(OrderedDict([('conv', nn.Conv2d(inp, oup, 1, 1, 0, bias=False)), ('bn', nn.BatchNorm2d(oup)), ('relu', nn.ReLU6(inplace=True))]))

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]
        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        if expand_ratio == 1:
            dw = nn.Sequential(OrderedDict([('conv', nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False)), ('bn', nn.BatchNorm2d(hidden_dim)), ('relu', nn.ReLU6(inplace=True))]))
            pw = nn.Sequential(OrderedDict([('conv', nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False)), ('bn', nn.BatchNorm2d(oup))]))
            self.conv = nn.Sequential(dw, pw)
        else:
            pw = nn.Sequential(OrderedDict([('conv', nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False)), ('bn', nn.BatchNorm2d(hidden_dim)), ('relu', nn.ReLU6(inplace=True))]))
            dw = nn.Sequential(OrderedDict([('conv', nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False)), ('bn', nn.BatchNorm2d(hidden_dim)), ('relu', nn.ReLU6(inplace=True))]))
            pwl = nn.Sequential(OrderedDict([('conv', nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False)), ('bn', nn.BatchNorm2d(oup))]))
            self.conv = nn.Sequential(pw, dw, pwl)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)

class MobileNetV2(nn.Module):
    def __init__(self, cfg=None, num_classes=1000, dropout=0.2):
        super().__init__()

        # cfg现在表示7个stage的实际输出通道，而不是17个hidden channel
        cfg_base = [16, 24, 32, 64, 96, 160, 320]
        if cfg is None:
            cfg = cfg_base.copy()
        assert len(cfg) == 7


        if num_classes < 1000:
        # CIFAR-100, input: 32x32
            inverted_residual_setting = [
                # t, n, stride
                (1, 1, 1),   # 16
                (6, 2, 1),   # 24  <-- CIFAR这里不下采样
                (6, 3, 2),   # 32
                (6, 4, 2),   # 64
                (6, 3, 1),   # 96
                (6, 3, 2),   # 160
                (6, 1, 1),   # 320
            ]
            stem_stride = 1
        else:
            # ImageNet，保持你原来的 MobileNetV2 不变
            inverted_residual_setting = [
                # t, n, stride
                (1, 1, 1),
                (6, 2, 2),
                (6, 3, 2),
                (6, 4, 2),
                (6, 3, 1),
                (6, 3, 2),
                (6, 1, 1),
            ]
            stem_stride = 2
        # t, n, stride
        # inverted_residual_setting = [(1,1,1), (6,2,2), (6,3,2), (6,4,2), (6,3,1), (6,3,2), (6,1,1)]

        self.cfg = [int(x) for x in cfg]
        self.cfgs_base = cfg_base
        self.last_channel = 1280
        self.num_classes = num_classes
        self.dropout = dropout

        

        if num_classes < 1000:
            stem_stride = 1
            self.dataset = 'CIFAR'
        else:
            stem_stride = 2
            self.dataset = 'ImageNet'

        input_channel = 32
        features = [conv_bn(3, input_channel, stem_stride)]

        for stage_idx, (t, n, s) in enumerate(inverted_residual_setting):
            output_channel = int(cfg[stage_idx])
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidual(input_channel, output_channel, stride, expand_ratio=t))
                input_channel = output_channel

        features.append(conv_1x1_bn(input_channel, self.last_channel))
        self.features = nn.Sequential(*features)
        self.classifier = nn.Linear(self.last_channel, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.mean(3).mean(2)
        x = self.classifier(x)
        return x

    def feature_extract(self, x):
        tensor = []
        count = 0
        for layer in self.features:
            x = layer(x)
            if isinstance(layer, InvertedResidual):
                count += 1
            if count in [1,3,6,10,13,16,17]:
                tensor.append(x)
        return tensor

    @property
    def config(self):
        return {'name': self.__class__.__name__, 'cfg': self.cfg, 'cfg_base': self.cfgs_base, 'dataset': 'ImageNet'}


def mobilenetv2(num_classes = 1000):
    return MobileNetV2(num_classes = num_classes)

def mobilenetv2_X(cfg , num_classes = 1000):
    return MobileNetV2(cfg = cfg, num_classes = num_classes)