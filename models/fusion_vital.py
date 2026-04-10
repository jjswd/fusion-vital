import torch
import torch.nn as nn


from config import cfg
from models.rgb_encoder import RGBEncoder
from models.rf_encoder import RFEncoder
from models.fusion_transformer import FusionTransformer

class FusionVital(nn.Module):
    """Fusion-Vital整体模型"""
    def __init__(self):
        super().__init__()
        self.num_blocks = cfg.num_blocks
        self.conv_channels = cfg.conv_channels
        rgb_encoders = []
        rf_encoders = []
        for i in range(self.num_blocks):
            if i == 0:
                rgb_encoders.append(RGBEncoder(cfg.rgb_channels, (i + 1) * self.conv_channels))
                rf_encoders.append(RFEncoder(cfg.rf_channels, (i + 1) * self.conv_channels))
            else:
                rgb_encoders.append(RGBEncoder(i * self.conv_channels, (i + 1) * self.conv_channels))
                rf_encoders.append(RFEncoder(i * self.conv_channels, (i + 1) * self.conv_channels))
        self.rgb_encoder = nn.ModuleList(rgb_encoders)
        self.rf_encoder = nn.ModuleList(rf_encoders)
        self.fusion_transformer = nn.ModuleList([
            FusionTransformer((i + 1) * self.conv_channels, tuple(x // (i + 1) for x in cfg.rgb_input_size),
                              (cfg.stft_n_fft // 2 + 1) // (i + 1)) for i in range(self.num_blocks)
        ])
        # 输出层：将融合特征映射为生理信号（呼吸率+BVP）
        self.output_head = nn.Sequential(
            # nn.AdaptiveAvgPool3d((1, 1, 1)),  # (B, C2, 1, 1, 1)
            # nn.Flatten(),  # (B, C2)
            nn.Linear(self.conv_channels * self.num_blocks, 64),
            nn.ReLU(),
            nn.Linear(64, 2)  # 输出：呼吸率、BVP
        )

    def forward(self, rgb_appearance, time_diff_rgb, rf_stft):
        """
        Args:
            rgb_appearance: (B, 3, H, W) 外观图像
            time_diff_rgb: (B, 3, T, H, W) 时间差序列
            rf_stft: (B, 2*N_rx, T, F) RF时频图
        Returns:
            pred: (B, 2) 预测的呼吸率和BVP
        """
        # 1. 编码RGB和RF特征
        i = 1
        for rgb_encoder, rf_encoder, fusion_transformer in zip(self.rgb_encoder, self.rf_encoder, self.fusion_transformer):
            rgb_motion, rgb_appearance = rgb_encoder(rgb_appearance, time_diff_rgb)  # (B, C2, T, H, W)
            rf_feat = rf_encoder(rf_stft)                          # (B, C2, T, F)

            # 2. 跨注意力融合
            fused_rgb_feat, fused_rf_feat = fusion_transformer(rgb_motion, rf_feat)     # (B, C2, T, H, W)

            # 池化
            if i < self.num_blocks:
                rgb_appearance = nn.functional.max_pool2d(rgb_appearance, 2, 2)
                time_diff_rgb = nn.functional.max_pool3d(fused_rgb_feat, (3, 2, 2), (1, 2, 2), (1, 0, 0))
                rf_stft = nn.functional.max_pool2d(fused_rf_feat, (3, 2), (1, 2), (1, 0))
            elif i == self.num_blocks:
                rgb_out = nn.functional.adaptive_avg_pool3d(fused_rgb_feat, (1, 1, 1)).flatten(start_dim=1)
                rf_out = nn.functional.adaptive_avg_pool2d(fused_rf_feat, (1, 1)).flatten(start_dim=1)
            i += 1

        fusion_feat = rgb_out + rf_out
        
        return self.output_head(fusion_feat)

if __name__ == "__main__":
    rgb_app = torch.randn(2, 3, 36, 36)
    time_diff = torch.randn(2, 3, 10, 36, 36)
    rf = torch.randn(2, cfg.rf_channels, 10, cfg.stft_n_fft)
    fusion_vital = FusionVital()
    output = fusion_vital(rgb_app, time_diff, rf)
    print(output)