import torch
import torch.nn.functional as F
import numpy as np
from scipy.stats import pearsonr
import os
from config import cfg

def setup_device():
    """自动选择GPU/CPU设备"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"使用GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("GPU不可用，使用CPU")
    return device

def compute_stft(rf_signal):
    """
    RF信号的STFT处理（论文核心预处理）
    Args:
        rf_signal: (B, 1, T_rf) 输入RF信号（B=批次，T_rf=RF时间步）
    Returns:
        stft_feature: (B, 2*N_rx, T, F) 时频特征（幅度+相位，T=时间步，F=频率点）
    """
    # STFT参数（论文设定）
    fs = cfg.rf_fps  # 采样率1000Hz
    window_ms = cfg.stft_window_ms
    hop_ms = cfg.stft_hop_ms
    n_fft = cfg.stft_n_fft

    window_length = int(fs * window_ms / 1000)
    hop_length = int(fs * hop_ms / 1000)

    # Hann窗口
    window = torch.hann_window(window_length, device=rf_signal.device)[(300-n_fft) // 2:(300-n_fft) // 2 + 256]
    # STFT计算（返回：B, 1, F, T, 2（实部+虚部））
    # 对每个接收通道做STFT
    magnitude_specs = []
    phase_specs = []
    for i in range(rf_signal.shape[1]):
        stft_magnitude = torch.stft(
            rf_signal[:, i, :].abs(),  # (B, T_rf)
            n_fft=n_fft,
            window=window,
            hop_length=hop_length,
            # win_length=window_length,
            win_length=256,
            return_complex=False,
            center=True,
            pad_mode="reflect"
        )  # (B, F, T, 2)

        stft_phase = torch.stft(
            rf_signal[:, i, :].angle(),  # (B, T_rf)
            n_fft=n_fft,
            window=window,
            hop_length=hop_length,
            # win_length=window_length,
            win_length=256,
            return_complex=False,
            center=True,
            pad_mode="reflect"
        )
        magnitude_specs.append(stft_magnitude) # B, F, T, 2
        phase_specs.append(stft_phase)

    stft_complex = torch.stack(magnitude_specs +  phase_specs, dim=1) # B, C, F, T, 2
    # 转置为 (B, C, T, F, 2)
    stft_complex = stft_complex.permute(0, 1, 3, 2, 4)

    # 计算幅度和相位的对数
    magnitude = torch.sqrt(stft_complex[..., 0]**2 + stft_complex[..., 1]**2)
    # phase = torch.atan2(stft_complex[..., 1], stft_complex[..., 0])
    log_magnitude = 20 * torch.log(magnitude.clamp(min=1e-8)) # 保持数值稳定 (B, C, T, F)
    # log_phase = torch.log1p(torch.abs(phase))  # 相位取绝对值后log

    # # 拼接幅度和相位（B, T, F, 2）→ (B, 2, T, F)
    # stft_feature = torch.stack([log_magnitude, log_phase], dim=1)
    #
    # # 扩展到多接收器（如果N_rx>1）
    # if cfg.num_rf_receivers > 1:
    #     stft_feature = stft_feature.repeat(1, cfg.num_rf_receivers, 1, 1)

    return log_magnitude

def compute_time_diff_rgb(rgb_clip):
    """
    RGB时间差计算（论文公式：M(t) = (C(t+1)-C(t))/(C(t+1)+C(t))）
    Args:
        rgb_clip: (B, 3, T, H, W) RGB序列（T=时间步）
    Returns:
        time_diff_rgb: (B, 3, T-1, H, W) 时间差序列
    """
    # 相邻帧相减和相加
    rgb_next = rgb_clip[..., 1:, :, :]  # (B, 3, T-1, H, W)
    rgb_prev = rgb_clip[..., :-1, :, :]  # (B, 3, T-1, H, W)
    time_diff = (rgb_next - rgb_prev) / (rgb_next + rgb_prev + 1e-8)  # 加1e-8避免除0
    return time_diff

# def downsample_rf_to_rgb(rf_signal):
#     """将RF信号（1000fps）下采样到RGB帧率（30fps）"""
#     B, C, T_rf = rf_signal.shape
#     T_rgb = int(T_rf * cfg.rgb_fps / cfg.rf_fps)
#     # 使用平均池化下采样
#     downsampled_real = F.adaptive_avg_pool1d(rf_signal.real, T_rgb)
#     downsampled_imag = F.adaptive_avg_pool1d(rf_signal.imag, T_rgb)
#     downsampled = torch.complex(downsampled_real, downsampled_imag)
#     return downsampled

def compute_metrics(pred, target):
    """计算论文指标：MAE、RMSE、Pearson相关系数"""
    pred = pred.detach().cpu().numpy().flatten()
    target = target.detach().cpu().numpy().flatten()

    # 去除NaN值
    mask = ~(np.isnan(pred) | np.isnan(target))
    pred = pred[mask]
    target = target[mask]

    mae = np.mean(np.abs(pred - target))
    rmse = np.sqrt(np.mean((pred - target)**2))
    pearson_r, _ = pearsonr(pred, target)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "PearsonR": pearson_r
    }

def save_checkpoint(model, optimizer, epoch, metrics, path):
    """保存模型权重"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics
    }, path)
    print(f"模型保存到: {path}")

def load_checkpoint(model, optimizer, path):
    """加载模型权重"""
    checkpoint = torch.load(path, map_location=cfg.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    metrics = checkpoint["metrics"]
    print(f"加载模型 epoch {epoch}，验证指标: {metrics}")
    return model, optimizer, epoch, metrics