import torch
import torch.nn as nn
import torch.nn.functional as F
from config import cfg

class CrossAttention(nn.Module):
    """跨注意力模块：RGB和RF特征的双向注意力"""
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads


        assert self.head_dim * num_heads == d_model

        # 投影矩阵（Q, K, V）
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        # 输出投影
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def split_heads(self, x):
        """分割多头注意力：(B, T, d_model) → (B*num_heads, T, head_dim)"""
        B, T, d = x.shape
        return x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).reshape(B*self.num_heads, T, self.head_dim)

    def forward(self, feat1, feat2):
        """
        Args:
            feat1: (B, T, d_model) 模态1特征（如RGB）
            feat2: (B, T, d_model) 模态2特征（如RF）
        Returns:
            fused_feat1: (B, T, d_model) 模态1融合后特征
            fused_feat2: (B, T, d_model) 模态2融合后特征
        """
        B, T, _ = feat1.shape

        # 生成Q, K, V
        q1 = self.w_q(feat1)  # (B, T, d_model)
        k2 = self.w_k(feat2)  # (B, T, d_model)
        v2 = self.w_v(feat2)  # (B, T, d_model)

        # q2 = self.w_q(feat2)
        # k1 = self.w_k(feat1)
        # v1 = self.w_v(feat1)

        # 分割多头
        q1 = self.split_heads(q1)  # (B*h, T, d_h)
        k2 = self.split_heads(k2)
        v2 = self.split_heads(v2)

        # q2 = self.split_heads(q2)
        # k1 = self.split_heads(k1)
        # v1 = self.split_heads(v1)

        # 注意力分数：(B*h, T, T)
        attn1 = torch.matmul(q1, k2.transpose(1, 2)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        attn1 = F.softmax(attn1, dim=-1)
        attn1 = self.dropout(attn1)

        # attn2 = torch.matmul(q2, k1.transpose(1, 2)) / torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        # attn2 = F.softmax(attn2, dim=-1)
        # attn2 = self.dropout(attn2)

        # 加权求和：(B*h, T, d_h)
        out1 = torch.matmul(attn1, v2)
        # out2 = torch.matmul(attn2, v1)

        # 拼接多头：(B, T, d_model)
        out1 = out1.reshape(B, self.num_heads, T, self.head_dim).transpose(1, 2).reshape(B, T, self.d_model)
        # out2 = out2.reshape(B, self.num_heads, T, self.head_dim).transpose(1, 2).reshape(B, T, self.d_model)

        # 输出投影 + 残差连接
        fused_feat1 = self.w_o(out1) + feat1
        # fused_feat2 = self.w_o(out2) + feat2

        return fused_feat1

class BiCrossAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.cross_attn_rgb_to_rf = CrossAttention(d_model, num_heads)
        self.cross_attn_rf_to_rgb = CrossAttention(d_model, num_heads)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, rgb, rf):
        x1, x2 = self.cross_attn_rgb_to_rf(rgb, rf), self.cross_attn_rf_to_rgb(rf, rgb)

        return self.norm1(rgb + self.dropout(x1)), self.norm2(rf + self.dropout(x2))

class PositionWiseFFN(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.d_model = d_model

        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 4),
            nn.ReLU(),
            nn.Linear(self.d_model * 4, self.d_model),
            nn.Dropout(cfg.dropout)
        )

        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(self.ffn(x) + x)

class FusionTransformer(nn.Module):
    """融合Transformer：将RGB和RF特征对齐并融合"""
    def __init__(self, conv_channels, rgb_input_size, stft_n_fft):
        super().__init__()
        self.d_model = cfg.d_model
        self.num_heads = cfg.num_heads
        self.num_layers = cfg.num_fusion_layers
        # self.conv_channels = cfg.conv_channels[-1]
        self.conv_channels = conv_channels

        # RGB特征投影（3D→2D）：(B, C2, T, H, W) → (B, T, d_model)
        self.rgb_proj = nn.Linear(self.conv_channels * rgb_input_size[0] * rgb_input_size[1], self.d_model)

        # RF特征投影（2D→2D）：(B, C2, T, F) → (B, T, d_model)
        self.rf_proj = nn.Linear(self.conv_channels * stft_n_fft, self.d_model)

        # 跨注意力层
        self.cross_attn_layers = nn.ModuleList([
            BiCrossAttention(self.d_model, self.num_heads) for _ in range(self.num_layers)
        ])

        # 前馈网络
        self.ffn1 = nn.ModuleList([
                    PositionWiseFFN(self.d_model) for _ in range(self.num_layers)
                ])
        self.ffn2 = nn.ModuleList([
            PositionWiseFFN(self.d_model) for _ in range(self.num_layers)
        ])

        # 归一化
        self.norm1 = nn.LayerNorm(self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)

        # 随机丢弃
        self.dropout = nn.Dropout(cfg.dropout)

        # 可学习的时间位置编码
        self.pos_embedding_rgb = nn.Parameter(torch.randn(1, cfg.window_size,
                                                      self.d_model))
        self.pos_embedding_rf = nn.Parameter(torch.randn(1, cfg.window_size,
                                                      self.d_model))

    def forward(self, rgb_feat, rf_feat):
        """
        Args:
            rgb_feat: (B, C2, T, H, W) RGB编码特征
            rf_feat: (B, C2, T, F) RF编码特征
        Returns:
            fused_feat: (B, C2, T, H, W) 融合后特征（与RGB特征维度一致）
        """
        B, C2, T, H, W = rgb_feat.shape
        _, _, _, F = rf_feat.shape

        # 1. 特征展平：空间/频率维度展平为token
        # RGB: (B, C2, T, H, W) → (B, T, C2*H*W)
        rgb_flat = rgb_feat.permute(0, 2, 1, 3, 4).reshape(B, T, C2*H*W)

        # RF: (B, C2, T, F) → (B, T, C2*F)
        rf_flat = rf_feat.permute(0, 2, 1, 3).reshape(B, T, C2*F)
        print(rf_flat.shape[-1], self.rf_proj.weight.shape)
        # 2. 投影到统一维度d_model
        assert rgb_flat.shape[-1] == self.rgb_proj.weight.shape[-1]
        assert rf_flat.shape[-1] == self.rf_proj.weight.shape[-1]
        rgb_proj = self.rgb_proj(rgb_flat)  # (B, T, d_model)
        rf_proj = self.rf_proj(rf_flat)    # (B, T, d_model)

        # 归一化和加入时间位置编码
        print(rgb_proj.shape, self.pos_embedding_rgb.shape)
        x1, x2 = self.norm1(rgb_proj) + self.pos_embedding_rgb, self.norm2(rf_proj) + self.pos_embedding_rf

        # 3. 多层跨注意力融合
        for attn_layer, f1, f2 in zip(self.cross_attn_layers, self.ffn1, self.ffn2):
            # 跨注意力
            x1, x2 = attn_layer(x1, x2)

            # 前馈网络
            x1, x2 = f1(x1), f2(x2)

        # 4. 融合特征投影回原RGB维度
        # (B, T, d_model) → (B, T, C2*H*W) → (B, C2, T, H, W)
        # fused_flat = self.rgb_proj.weight.T @ x1.transpose(1, 2)  # (d_model, B*T) → (C2*H*W, B*T)
        # fused_flat = fused_flat.transpose(1, 2).reshape(B, T, C2, H, W).permute(0, 2, 1, 3, 4)
        fused_flat_rgb = x1 @ self.rgb_proj.weight   # (d_model, B*T) → (C2*H*W, B*T)
        fused_flat_rgb = fused_flat_rgb.reshape(B, T, C2, H, W).permute(0, 2, 1, 3, 4)
        fused_flat_rf = x2 @ self.rf_proj.weight
        fused_flat_rf = fused_flat_rf.reshape(B, T, C2, F).permute(0, 2, 1, 3)

        # 5. 残差连接
        fused_feat_rgb = fused_flat_rgb + rgb_feat
        fused_flat_rf = fused_flat_rf + rf_feat

        return fused_feat_rgb, fused_flat_rf

if __name__ == "__main__":
    fusion_transformer = FusionTransformer(3, cfg.rgb_input_size, 10)
    rgb = torch.randn(2, 3, 10, 36, 36)
    rf = torch.randn(2, 3, 10, 10)
    output = fusion_transformer(rgb, rf)
    print(output[0].shape)
    print(output[1].shape)
