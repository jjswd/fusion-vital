import torch
from tqdm import tqdm
import os
from config import cfg
from data_loader import get_data_loaders
from models.fusion_vital import FusionVital
from utils import setup_device, compute_metrics, load_checkpoint

def test(model, loader, device):
    """测试模型"""
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing"):
            # 数据移到设备
            rgb_appearance = batch["rgb_appearance"].to(device)
            time_diff_rgb = batch["time_diff_rgb"].to(device)
            rf_stft = batch["rf_stft"].to(device)
            targets = batch["label"].to(device)

            # 前向传播
            preds = model(rgb_appearance, time_diff_rgb, rf_stft)

            # 保存预测结果和标签
            all_preds.append(preds)
            all_targets.append(targets)

    # 计算测试指标
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = compute_metrics(all_preds, all_targets)

    return metrics

def main():
    # 1. 初始化设备
    device = setup_device()

    # 2. 加载数据（使用验证集作为测试集，可修改为测试集）
    _, test_loader = get_data_loaders()

    # 3. 初始化模型
    model = FusionVital().to(device)

    # 4. 加载最佳模型权重
    checkpoint_path = os.path.join(cfg.checkpoint_dir, "best_model_epoch.pth")  # 替换为实际最佳模型路径
    if not os.path.exists(checkpoint_path):
        print(f"模型文件不存在: {checkpoint_path}")
        return
    model, _, _, _ = load_checkpoint(model, None, checkpoint_path)

    # 5. 测试
    test_metrics = test(model, test_loader, device)
    print("\n测试指标：")
    print(f"MAE: {test_metrics['MAE']:.4f}")
    print(f"RMSE: {test_metrics['RMSE']:.4f}")
    print(f"PearsonR: {test_metrics['PearsonR']:.4f}")

if __name__ == "__main__":
    main()