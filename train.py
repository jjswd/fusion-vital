import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
from config import cfg
from data_loader import get_data_loaders
from models.fusion_vital import FusionVital
from utils import setup_device, compute_metrics, save_checkpoint

def train_one_epoch(model, loader, optimizer, loss_fn, device, scaler):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for batch in tqdm(loader, desc="Training"):
        # 数据移到设备
        rgb_appearance = batch["rgb_appearance"].to(device)
        time_diff_rgb = batch["time_diff_rgb"].to(device)
        rf_stft = batch["rf_stft"].to(device)
        targets = batch["label"].to(device)

        # 混合精度训练
        with torch.cuda.amp.autocast(enabled=cfg.use_amp):
            # 前向传播
            preds = model(rgb_appearance, time_diff_rgb, rf_stft)
            loss = loss_fn(preds, targets)

        # 反向传播
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # 累计损失和预测结果
        total_loss += loss.item() * rgb_appearance.shape[0]
        all_preds.append(preds)
        all_targets.append(targets)

    # 计算epoch指标
    avg_loss = total_loss / len(loader.dataset)
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = compute_metrics(all_preds, all_targets)

    return avg_loss, metrics

def validate(model, loader, loss_fn, device):
    """验证一个epoch"""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation"):
            # 数据移到设备
            rgb_appearance = batch["rgb_appearance"].to(device)
            time_diff_rgb = batch["time_diff_rgb"].to(device)
            rf_stft = batch["rf_stft"].to(device)
            targets = batch["label"].to(device)

            # 前向传播
            preds = model(rgb_appearance, time_diff_rgb, rf_stft)
            loss = loss_fn(preds, targets)

            # 累计损失和预测结果
            total_loss += loss.item() * rgb_appearance.shape[0]
            all_preds.append(preds)
            all_targets.append(targets)

    # 计算epoch指标
    avg_loss = total_loss / len(loader.dataset)
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    metrics = compute_metrics(all_preds, all_targets)

    return avg_loss, metrics

def main():
    # 1. 初始化设备
    device = setup_device()

    # 2. 加载数据
    train_loader, val_loader = get_data_loaders()

    # 3. 初始化模型
    model = FusionVital().to(device)
    print(f"模型参数总数: {sum(p.numel() for p in model.parameters()):,}")

    # 4. 优化器和损失函数
    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )
    loss_fn = cfg.loss_fn.to(device)

    # 5. 混合精度训练缩放器
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)

    # 6. 训练循环
    best_val_mae = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        print(f"\nEpoch {epoch}/{cfg.epochs}")

        # 训练
        train_loss, train_metrics = train_one_epoch(model, train_loader, optimizer, loss_fn, device, scaler)
        print(f"Train Loss: {train_loss:.4f} | Train MAE: {train_metrics['MAE']:.4f} | Train PearsonR: {train_metrics['PearsonR']:.4f}")

        # 验证
        val_loss, val_metrics = validate(model, val_loader, loss_fn, device)
        print(f"Val Loss: {val_loss:.4f} | Val MAE: {val_metrics['MAE']:.4f} | Val PearsonR: {val_metrics['PearsonR']:.4f}")

        # 保存最佳模型（基于验证MAE）
        if val_metrics["MAE"] < best_val_mae:
            best_val_mae = val_metrics["MAE"]
            checkpoint_path = os.path.join(cfg.checkpoint_dir, f"best_model_epoch{epoch}.pth")
            save_checkpoint(model, optimizer, epoch, val_metrics, checkpoint_path)

    print(f"\n训练完成！最佳验证MAE: {best_val_mae:.4f}")

if __name__ == "__main__":
    main()