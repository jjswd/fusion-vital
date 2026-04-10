import torch
import torch.nn as nn



from config import cfg

class ConvBlock(nn.Module):
    """卷积块：Conv2d + BatchNorm + ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            # nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        if x.ndim > 4:
            B, C, T, H, W = x.shape
            x = x.permute(0, 2, 1, 3, 4).reshape(-1, C, H, W)
            x = self.block(x)
            return x.reshape(B, T, -1, H, W).permute(0, 2, 1, 3, 4)
        return self.block(x)



class TSM(nn.Module):
    """时间移位模块（TSM）：避免3D卷积，减少计算量（论文RGB运动分支用）"""
    def __init__(self, segment_size=3):
        super().__init__()
        # self.channels = channels
        self.segment_size = segment_size  # 通道分割数（论文为3）
        # self.chunk_size = channels // segment_size

    def forward(self, x):
        """
        Args:
            x: (B, C, T, H, W) 输入特征（C=通道，T=时间步）
        Returns:
            out: (B, C, T, H, W) 移位后特征
        """
        B, C, T, H, W = x.shape

        chunk_size = C // self.segment_size

        # 通道分割为3部分
        chunk1 = x[:, :chunk_size, :, :, :]  # (B, C/3, T, H, W)
        chunk2 = x[:, chunk_size:2*chunk_size, :, :, :]
        chunk3 = x[:, 2*chunk_size:, :, :, :]

        # 时间移位：chunk1左移1帧，chunk2右移1帧，chunk3不变
        chunk1_shifted = torch.roll(chunk1, shifts=-1, dims=2)  # 左移（T维度）
        chunk2_shifted = torch.roll(chunk2, shifts=1, dims=2)   # 右移
        chunk3_shifted = chunk3

        # 填充边界（移位后丢失的帧用0填充）
        chunk1_shifted[..., -1, :, :] = 0  # 左移后最后一帧补0
        chunk2_shifted[..., 0, :, :] = 0   # 右移后第一帧补0

        # 拼接通道
        out = torch.cat([chunk1_shifted, chunk2_shifted, chunk3_shifted], dim=1)
        return out

class SoftAttention(nn.Module):
    """软注意力模块（论文RGB编码器的外观-运动桥接）"""
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.sigmoid = nn.Sigmoid()

    def forward(self, motion_feat, appearance_feat):
        """
        Args:
            motion_feat: (B, C, T, H, W) 运动特征
            appearance_feat: (B, C, 1, H, W) 外观特征
        Returns:
            attended_feat: (B, C, T, H, W) 注意力加权后的运动特征
        """
        B, C, T, H, W = motion_feat.shape

        # 外观特征生成注意力掩码（B, C, 1, H, W）→ (B, C, T, H, W)
        mask = self.sigmoid(self.conv(appearance_feat))
        mask = H * W * mask / (mask.norm(1) * 2)
        mask = mask.unsqueeze(2).repeat(1, 1, T, 1, 1)  # 时间维度复制

        # 注意力加权
        attended_feat = motion_feat * mask
        return attended_feat

if __name__ == "__main__":
    tsm = TSM()
    x = torch.randn(2, 9, 10, 36, 36)  # [B, C, T, H, W]
    out = tsm(x)
    print(f"输入形状: {x.shape} -> 输出形状: {out.shape}")