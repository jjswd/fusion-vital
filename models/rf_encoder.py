import torch
import torch.nn as nn
from config import cfg
from .base_model import ConvBlock

class RFEncoder(nn.Module):
    """RF编码器：2D卷积处理STFT时频图"""
    def __init__(self, in_channels, conv_channels):
        super().__init__()
        self.in_channels = in_channels  # 2*N_rx（幅度+相位）
        self.conv_channels = conv_channels

        # 2D卷积序列（与RGB外观分支结构一致，保证特征维度匹配）
        self.rf_branch = ConvBlock(self.in_channels, self.conv_channels)

    def forward(self, rf_stft):
        """
        Args:
            rf_stft: (B, 2*N_rx, T, F) RF时频图
        Returns:
            rf_feat: (B, C2, T, F/4) 编码后的RF特征
        """
        # 前向传播：(B, 2*N_rx, T, F) → (B, C2, T/4, F/4)
        rf_feat = self.rf_branch(rf_stft)

        # 调整维度：(B, C2, T/4, F/4) → (B, C2, T/4, F/4)（保持时间维度在前）
        return rf_feat