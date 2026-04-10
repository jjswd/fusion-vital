import torch
import torch.nn as nn
from config import cfg
from models.base_model import ConvBlock, TSM, SoftAttention

class RGBEncoder(nn.Module):
    """RGB编码器：外观分支 + 运动分支 + 软注意力桥接"""
    def __init__(self, in_channels, conv_channels):
        super().__init__()
        self.in_channels = in_channels
        self.conv_channels = conv_channels
        self.tsm_segment_size = cfg.tsm_segment_size

        # 1. 外观分支（2D卷积：处理单帧外观图像）
        self.appearance_branch = nn.Sequential(
            ConvBlock(self.in_channels, self.conv_channels),
            # nn.MaxPool2d(2, 2),  # (H/2, W/2)
            # ConvBlock(self.conv_channels[0], self.conv_channels),
            # nn.MaxPool2d(2, 2),  # (H/4, W/4)
            # ConvBlock(self.conv_channels[1], self.conv_channels)
        )

        # 2. 运动分支（2D卷积 + TSM：处理时间差序列）
        self.motion_branch = nn.Sequential(
            # 第一层：(B, 3, T, H, W) → (B, C0, T, H/2, W/2)
            TSM(self.tsm_segment_size),
            ConvBlock(self.in_channels, self.conv_channels),
            # nn.MaxPool2d()
            # nn.MaxPool3d((1, 2, 2), (1, 2, 2)),  # 只对空间维度池化
            #
            # 第二层：→ (B, C1, T, H/4, W/4)
            # ConvBlock(self.conv_channels[0], self.conv_channels),
            # TSM(self.conv_channels[1], self.tsm_segment_size),
            # # nn.MaxPool3d((1, 2, 2), (1, 2, 2)),
            #
            # # 第三层：→ (B, C2, T, H/4, W/4)
            # ConvBlock(self.conv_channels[1], self.conv_channels[2]),
            # TSM(self.conv_channels[2], self.tsm_segment_size)
        )

        # 3. 软注意力桥接（外观引导运动特征）
        self.attention = SoftAttention(self.conv_channels)

    def forward(self, rgb_appearance, time_diff_rgb):
        """
        Args:
            rgb_appearance: (B, 3, H, W) 外观图像
            time_diff_rgb: (B, 3, T, H, W) 时间差序列
        Returns:
            rgb_feat: (B, C2, T, H/4, W/4) 融合后的RGB特征
        """
        B, C, T, H, W = time_diff_rgb.shape

        # 外观分支前向：(B, 3, 1, H, W) → (B, C2, 1, H/4, W/4)
        appearance_feat = self.appearance_branch(rgb_appearance)  # (B, C2, H/4, W/4)
        # appearance_feat = appearance_feat.unsqueeze(2)  # 恢复时间维度（1帧）

        # 运动分支前向：(B, 3, T, H, W) → (B, C2, T, H/4, W/4)
        motion_feat = self.motion_branch(time_diff_rgb)

        # 软注意力加权
        attended_feat = self.attention(motion_feat, appearance_feat)

        # # 外观特征与运动特征融合（元素相加）
        # rgb_feat = attended_feat + appearance_feat.repeat(1, 1, T, 1, 1)

        return attended_feat, appearance_feat # 经历一次块操作的运动特征和外观特征


if __name__ == "__main__":
    x1 = torch.randn(2, 3, 10, 36, 36)
    x2 = torch.randn(2, 3, 36, 36)
    rgb_encoder = RGBEncoder(9)
    motion, appearance = rgb_encoder(x2, x1)
    print(f'输出形状：外观 {appearance.shape}, 运动 {motion.shape}')

