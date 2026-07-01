from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class RobustDecouplingLoss(nn.Module):
    """
    正交解耦损失（Orthogonal Decoupling Loss）。

    总损失：
        L_total = L_task + alpha * L_decouple

    其中：
        L_task 使用标准交叉熵损失；
        L_decouple 约束前景/缺陷区域特征与背景区域特征尽量正交，
        减少复杂矿井噪声下背景纹理与异物缺陷特征的混淆。

    注意：
        这里 forward(logits, features, targets) 没有传入显式分割 mask，
        因此使用特征响应强度自动估计空间位置：
            响应最高的 top-k 位置视为前景/缺陷候选区域；
            响应最低的 bottom-k 位置视为背景候选区域。
    """

    def __init__(
        self,
        alpha: float = 0.1,
        temperature: float = 0.2,
        foreground_ratio: float = 0.25,
        background_ratio: float = 0.25,
        ce_weight: Optional[torch.Tensor] = None,
        eps: float = 1e-6,
        return_dict: bool = False,
    ) -> None:
        """
        Args:
            alpha: 解耦损失权重，对应公式中的 alpha。
            temperature: InfoNCE 风格温度系数，越小越强调高相似度负样本。
            foreground_ratio: 每张特征图中选作前景候选的空间位置比例。
            background_ratio: 每张特征图中选作背景候选的空间位置比例。
            ce_weight: CrossEntropyLoss 的类别权重，类别不均衡时可传入。
            eps: 数值稳定项。
            return_dict: True 时返回 total/task/decouple 三个损失，便于日志记录。
        """
        super().__init__()
        if not 0.0 < foreground_ratio <= 1.0:
            raise ValueError("foreground_ratio 必须在 (0, 1] 范围内")
        if not 0.0 < background_ratio <= 1.0:
            raise ValueError("background_ratio 必须在 (0, 1] 范围内")
        if temperature <= 0.0:
            raise ValueError("temperature 必须大于 0")

        self.alpha = alpha
        self.temperature = temperature
        self.foreground_ratio = foreground_ratio
        self.background_ratio = background_ratio
        self.eps = eps
        self.return_dict = return_dict
        self.task_loss = nn.CrossEntropyLoss(weight=ce_weight)

    def _select_foreground_background(
        self,
        features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        根据空间响应强度选择前景和背景 token。

        Args:
            features: CNN/ViT neck 输出的特征图，形状为 [B, C, H, W]。

        Returns:
            foreground_tokens: 前景候选特征，形状为 [B, Kf, C]。
            background_tokens: 背景候选特征，形状为 [B, Kb, C]。
        """
        if features.ndim != 4:
            raise ValueError(f"features 应为 [B, C, H, W]，当前形状为 {tuple(features.shape)}")

        batch_size, channels, height, width = features.shape
        num_tokens = height * width
        k_foreground = max(1, int(num_tokens * self.foreground_ratio))
        k_background = max(1, int(num_tokens * self.background_ratio))

        # [B, C, H, W] -> [B, C, H*W]
        # 将二维空间位置展平成 token 序列，每个 token 对应一个空间位置。
        flat_features = features.flatten(start_dim=2)

        # [B, C, H*W] -> [B, H*W, C]
        # 后续 gather 需要在 token 维度上选择 top-k/bottom-k 位置。
        tokens = flat_features.transpose(1, 2).contiguous()

        # [B, C, H, W] -> [B, C, 1, 1] -> [B, C]
        # 全局平均池化得到每张图的全局语义向量。
        global_feature = F.adaptive_avg_pool2d(features, output_size=1).flatten(start_dim=1)

        # 使用 L2 归一化后的 token 与全局特征计算余弦响应。
        # norm_tokens: [B, H*W, C]
        # norm_global: [B, C, 1]
        # response: [B, H*W]，数值越大表示该空间位置越接近全局判别语义。
        norm_tokens = F.normalize(tokens, p=2, dim=-1, eps=self.eps)
        norm_global = F.normalize(global_feature, p=2, dim=1, eps=self.eps).unsqueeze(-1)
        response = torch.bmm(norm_tokens, norm_global).squeeze(-1)

        # 前景：响应最高的 Kf 个空间位置；背景：响应最低的 Kb 个空间位置。
        foreground_indices = torch.topk(response, k=k_foreground, dim=1, largest=True).indices
        background_indices = torch.topk(response, k=k_background, dim=1, largest=False).indices

        # gather_index: [B, K, C]，沿 token 维度从 [B, H*W, C] 中取出对应位置。
        foreground_index = foreground_indices.unsqueeze(-1).expand(-1, -1, channels)
        background_index = background_indices.unsqueeze(-1).expand(-1, -1, channels)
        foreground_tokens = torch.gather(tokens, dim=1, index=foreground_index)
        background_tokens = torch.gather(tokens, dim=1, index=background_index)

        return foreground_tokens, background_tokens

    def _decoupling_loss(self, features: torch.Tensor) -> torch.Tensor:
        """
        计算前景 token 与背景 token 的正交解耦惩罚项。

        InfoNCE 风格解释：
            对每个前景 token，将同一图像内所有背景 token 视为需要远离的负样本；
            使用 softplus(cosine / temperature) 对高余弦相似度进行更强惩罚。

        优化效果：
            当 cosine similarity 接近 0 时，惩罚较小；
            当 cosine similarity 为正且较大时，惩罚明显增大；
            继续优化时会推动前景/背景特征趋向正交或负相关。
        """
        foreground_tokens, background_tokens = self._select_foreground_background(features)

        # foreground_tokens: [B, Kf, C] -> L2 归一化后仍为 [B, Kf, C]
        # background_tokens: [B, Kb, C] -> L2 归一化后仍为 [B, Kb, C]
        foreground_tokens = F.normalize(foreground_tokens, p=2, dim=-1, eps=self.eps)
        background_tokens = F.normalize(background_tokens, p=2, dim=-1, eps=self.eps)

        # [B, Kf, C] x [B, C, Kb] -> [B, Kf, Kb]
        # 每个元素都是一个前景位置与一个背景位置之间的余弦相似度。
        cosine_matrix = torch.bmm(foreground_tokens, background_tokens.transpose(1, 2))

        # 只惩罚“相似度偏正”的前景-背景配对。
        # softplus 是 log(1 + exp(x))，形式接近对比学习中的 log-sum-exp 惩罚；
        # temperature 控制对高相似度负样本的敏感程度。
        decouple_loss = F.softplus(cosine_matrix / self.temperature).mean()
        return decouple_loss

    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        targets: torch.Tensor,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            features: 模型中间层特征图，形状 [B, C, H, W]。
            logits: 分类头输出，形状 [B, num_classes]。
            targets: 类别标签，形状 [B]，取值如 Normal=0, Gangue=1, Anchor=2。

        Returns:
            默认返回标量 total_loss；
            return_dict=True 时返回包含 total_loss/task_loss/decouple_loss 的字典。
        """
        # L_task: 标准分类交叉熵。
        task_loss = self.task_loss(logits, targets)

        # L_decouple: 前景/缺陷 token 与背景 token 的正交解耦惩罚。
        decouple_loss = self._decoupling_loss(features)

        # L_total = L_task + alpha * L_decouple
        total_loss = task_loss + self.alpha * decouple_loss

        if self.return_dict:
            return {
                "total_loss": total_loss,
                "task_loss": task_loss,
                "decouple_loss": decouple_loss,
            }
        return total_loss
