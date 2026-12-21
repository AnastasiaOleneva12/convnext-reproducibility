"""CIFAR-style ResNet-18 with tunable width and optional stochastic depth.

Prepared alongside the Proposed Tiny scaling experiment. The base_width value
is selected by prepare_resnet.py to match trainable parameter counts within 5%.
"""
import torch
from torch import nn
from timm.models import register_model
from timm.layers import DropPath

BASE_WIDTH = 18  # Rewritten by prepare_resnet.py.
LAST_WIDTH = 150  # Final-stage width; tuned for tight parameter matching.


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, drop_path=0.0):
        super().__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = (nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if stride != 1 or in_channels != out_channels else nn.Identity())
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()

    def forward(self, x):
        identity = self.downsample(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(identity + self.drop_path(y))


class CIFARResNet18(nn.Module):
    def __init__(self, base_width=BASE_WIDTH, num_classes=100, drop_path_rate=0.0):
        super().__init__()
        channels = [base_width, base_width * 2, base_width * 4, LAST_WIDTH]
        # 3x3 stride-1 stem and no max-pooling to preserve CIFAR-100 resolution.
        self.conv1 = conv3x3(3, channels[0])
        self.bn1 = nn.BatchNorm2d(channels[0])
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()
        rates = torch.linspace(0, drop_path_rate, 8).tolist()
        stages = []
        prev = channels[0]
        for stage_index, out_channels in enumerate(channels):
            blocks = []
            for j in range(2):
                stride = 2 if stage_index > 0 and j == 0 else 1
                blocks.append(BasicBlock(prev, out_channels, stride=stride,
                                         drop_path=rates[2 * stage_index + j]))
                prev = out_channels
            stages.append(nn.Sequential(*blocks))
        self.layer1, self.layer2, self.layer3, self.layer4 = stages
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels[-1], num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(self.avgpool(x).flatten(1))


@register_model
def resnet18_matched(pretrained=False, **kwargs):
    if pretrained:
        raise ValueError('This experiment trains the ResNet baseline from scratch.')
    for key in ('pretrained_cfg', 'pretrained_cfg_overlay', 'cache_dir',
                'layer_scale_init_value', 'head_init_scale', 'stem_patch_size'):
        kwargs.pop(key, None)
    input_size = kwargs.pop('input_size', 32)
    if input_size != 32:
        raise ValueError('resnet18_matched expects CIFAR-100 input_size=32.')
    num_classes = kwargs.pop('num_classes', 100)
    drop_path_rate = kwargs.pop('drop_path_rate', 0.0)
    if kwargs:
        raise ValueError(f'Unexpected model parameters: {sorted(kwargs)}')
    return CIFARResNet18(base_width=BASE_WIDTH, num_classes=num_classes,
                         drop_path_rate=drop_path_rate)
