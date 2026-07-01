from typing import Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class SEBlock(nn.Module):
    """
    SE（Squeeze-and-Excitation）通道注意力模块。

    作用：
        根据全局上下文为每个通道生成权重，突出与异物缺陷相关的关键通道，
        抑制矿井背景、粉尘、弱光等干扰通道。
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(1, channels // reduction)

        self.avg_pool = nn.AdaptiveAvgPool2d(output_size=1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        # squeeze: [B, C, H, W] -> [B, C, 1, 1]
        channel_context = self.avg_pool(x)

        # excitation: [B, C, 1, 1] -> [B, C, 1, 1]
        channel_weight = self.fc(channel_context)

        # 按通道重新加权，输出形状仍为 [B, C, H, W]
        return x * channel_weight


class PromptFusionBlock(nn.Module):
    """
    提示融合模块（Prompt Fusion Block）。

    这里用 1x1 卷积 + BN + ReLU + SE 注意力模拟视觉提示对特征通道的融合和加权。
    1x1 卷积负责通道间信息混合，SE 负责根据图像内容动态调整通道权重。
    """

    def __init__(self, channels: int = 512, reduction: int = 16) -> None:
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(channels=channels, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入 x: [B, 512, H/32, W/32]，来自 ResNet18 backbone 的最后一层卷积特征。
        x = self.fusion(x)
        x = self.se(x)
        # 输出 features: [B, 512, H/32, W/32]，供分类头和 RobustDecouplingLoss 使用。
        return x


class PromptResNet18(nn.Module):
    """
    基于 torchvision.models.resnet18 的三分类网络。

    修改点：
        1. 保留 ResNet18 的卷积 Backbone，去掉原始 avgpool 和 fc 分类层；
        2. 在 backbone 后添加 Prompt Fusion Block；
        3. 分类 Head 输出 3 类 logits；
        4. forward 同时返回 logits 和倒数第二层特征图 features。
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = False,
        se_reduction: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        weights: Optional[ResNet18_Weights] = ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)

        # 保留 ResNet18 从 stem 到 layer4 的特征提取部分，去掉原始 avgpool 和 fc。
        self.backbone = nn.Sequential(
            resnet.conv1,   # [B, 3, H, W] -> [B, 64, H/2, W/2]
            resnet.bn1,
            resnet.relu,
            resnet.maxpool, # -> [B, 64, H/4, W/4]
            resnet.layer1,  # -> [B, 64, H/4, W/4]
            resnet.layer2,  # -> [B, 128, H/8, W/8]
            resnet.layer3,  # -> [B, 256, H/16, W/16]
            resnet.layer4,  # -> [B, 512, H/32, W/32]
        )

        self.prompt_fusion = PromptFusionBlock(channels=512, reduction=se_reduction)
        self.global_pool = nn.AdaptiveAvgPool2d(output_size=1)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: 输入图像 Tensor，形状 [B, 3, H, W]。

        Returns:
            logits: 分类输出，形状 [B, num_classes]。
            features: 提示融合后的倒数第二层特征图，形状 [B, 512, H/32, W/32]。
                      该 features 可直接传入 RobustDecouplingLoss。
        """
        # Backbone 特征提取：[B, 3, H, W] -> [B, 512, H/32, W/32]
        backbone_features = self.backbone(x)

        # 提示融合模块：[B, 512, H/32, W/32] -> [B, 512, H/32, W/32]
        features = self.prompt_fusion(backbone_features)

        # 全局平均池化：[B, 512, H/32, W/32] -> [B, 512, 1, 1]
        pooled = self.global_pool(features)

        # 展平特征：[B, 512, 1, 1] -> [B, 512]
        pooled = torch.flatten(pooled, start_dim=1)
        pooled = self.dropout(pooled)

        # 分类输出：[B, 512] -> [B, num_classes]
        logits = self.classifier(pooled)

        return logits, features


def build_prompt_resnet18(
    num_classes: int = 3,
    pretrained: bool = False,
    se_reduction: int = 16,
    dropout: float = 0.0,
) -> PromptResNet18:
    """构建改进版 ResNet18，便于训练脚本中直接调用。"""
    return PromptResNet18(
        num_classes=num_classes,
        pretrained=pretrained,
        se_reduction=se_reduction,
        dropout=dropout,
    )
