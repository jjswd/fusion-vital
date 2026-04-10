import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from config import cfg
from utils import compute_time_diff_rgb, compute_stft

class FusionVitalDataset(Dataset):
    """Fusion-Vital数据集类（支持模拟数据/真实数据）"""
    def __init__(self, data_dir, is_train=True):
        self.data_dir = data_dir
        self.is_train = is_train
        self.sample_list = self._get_sample_list()

    def _get_sample_list(self):
        """获取样本列表（真实数据需修改为读取文件路径）"""
        # 模拟数据：生成100个样本（小白可直接运行，真实数据需替换此处）
        sample_list = []
        for i in range(100):
            sample_list.append({
                "rgb_path": f"sample_{i}_rgb.npy",  # 模拟路径
                "rf_path": f"sample_{i}_rf.npy",    # 模拟路径
                "label_path": f"sample_{i}_label.npy"  # 呼吸/BVP标签
            })
        return sample_list

    def _load_simulated_data(self):
        """生成模拟数据（小白测试用）"""
        # 模拟RGB序列：(3, T_rgb, H, W)，T_rgb=30（1秒@30fps）
        T_rgb = cfg.window_size
        H, W = cfg.rgb_input_size
        rgb_clip = torch.randn(3, T_rgb + 1, H, W) / 255.0  # 归一化到[0,1]附近

        # 模拟RF信号：(1, T_rf)，T_rf=1000（1秒@1000fps）
        T_rf = int(T_rgb * cfg.rf_fps / cfg.rgb_fps)
        rf_signal_real = torch.randn(1, T_rf)
        rf_signal_imag = torch.randn(1, T_rf)
        rf_signal = torch.complex(rf_signal_real, rf_signal_imag)

        # 模拟标签：呼吸率（10-20 BPM）、BVP（60-100 BPM）
        respiration = torch.tensor(np.random.uniform(10, 20))
        bvp = torch.tensor(np.random.uniform(60, 100))
        label = torch.stack([respiration, bvp])

        return rgb_clip, rf_signal, label

    def __getitem__(self, idx):
        """读取单个样本并预处理"""
        # 模拟数据（真实数据需替换为：读取RGB视频帧、RF原始信号、真实标签）
        rgb_clip, rf_signal, label = self._load_simulated_data()

        # 1. RGB预处理：生成时间差序列
        time_diff_rgb = compute_time_diff_rgb(rgb_clip.unsqueeze(0)).squeeze(0)  # (3, T_rgb-1, H, W)
        rgb_appearance = rgb_clip.mean(dim=1)  # 外观图像（时间平均）：(3, H, W)

        # 2. RF预处理：下采样到RGB时间维度 + STFT
        # rf_downsampled = downsample_rf_to_rgb(rf_signal.unsqueeze(0)).squeeze(0)  # (1, T_rgb)
        # rf_stft = compute_stft(rf_downsampled.unsqueeze(0)).squeeze(0)  # (2*N_rx, T, F)
        rf_stft = compute_stft(rf_signal.unsqueeze(0)).squeeze(0)  # (2*N_rx, T, F)
        # 对齐时间维度（RF-STFT的T需与RGB时间差的T一致）
        rf_stft = torch.nn.functional.adaptive_avg_pool2d(rf_stft, (time_diff_rgb.shape[1], rf_stft.shape[2]))

        return {
            "rgb_appearance": rgb_appearance.float(),  # (3, 1, H, W)
            "time_diff_rgb": time_diff_rgb.float(),    # (3, T-1, H, W)
            "rf_stft": rf_stft.float(),                # (2*N_rx, T-1, F)
            "label": label.float()                     # (2,) 呼吸率、BVP
        }

    def __len__(self):
        return len(self.sample_list)

def get_data_loaders():
    """获取训练/验证数据加载器"""
    train_dataset = FusionVitalDataset(cfg.train_data_dir, is_train=True)
    val_dataset = FusionVitalDataset(cfg.val_data_dir, is_train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True if cfg.device.type == "cuda" else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if cfg.device.type == "cuda" else False
    )

    return train_loader, val_loader