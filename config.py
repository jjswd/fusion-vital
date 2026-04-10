import torch

class Config:
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = True  # 混合精度训练（加速GPU训练）

    # 数据配置
    rgb_fps = 30  # RGB视频帧率（论文设定）
    rf_fps = 1000  # RF传感器帧率（论文设定）
    rgb_input_size = (36, 36)  # RGB输入尺寸（论文36x36）
    window_size = 10  # 时间窗口长度（论文10帧）
    # 论文中a Hann window 300 ms long, hop size of 60 ms, and 256-point FFT. 没太理解他的意思，
    # 300ms对应rf信号300帧，但却只使用256个数据进行fft，不合理啊
    stft_window_ms = 300  # RF-STFT窗口长度（论文300ms）
    # stft_window_ms = 30  # RF-STFT窗口长度（论文300ms）
    stft_hop_ms = 60  # RF-STFT步长（论文60ms）
    # stft_hop_ms = 6  # RF-STFT步长（论文60ms）
    stft_n_fft = 256  # FFT点数（论文256）
    # stft_n_fft = 300

    # 模型配置
    num_rf_receivers = 1  # RF接收器数量（根据硬件调整）
    rgb_channels = 3  # RGB图像通道数
    rf_channels = 2 * num_rf_receivers  # RF输入通道（幅度+相位）
    conv_channels = 64  # 卷积层通道数
    tsm_segment_size = 3  # TSM模块通道分割数（论文为3）
    d_model = 256  # 融合Transformer隐藏层维度
    num_heads = 8  # 多头注意力头数
    num_fusion_layers = 2  # 融合层数量
    num_blocks = 2 # 块数
    dropout = 0.1

    # 训练配置
    batch_size = 64  # 批次大小（论文设定）
    lr = 1e-4  # 学习率（论文设定）
    epochs = 50  # 训练轮数
    weight_decay = 1e-5  # 权重衰减（防止过拟合）
    loss_fn = torch.nn.L1Loss()  # 损失函数（论文用L1）

    # 路径配置
    train_data_dir = "./dataset/train"
    val_data_dir = "./dataset/val"
    checkpoint_dir = "./weights"
    log_dir = "./logs"

# 实例化配置对象（全局使用）
cfg = Config()

