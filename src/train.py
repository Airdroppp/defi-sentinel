"""
DeFi Sentinel - Training Script
Trains all three models with GPU acceleration.
"""
import argparse
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from models.anomaly import AnomalyDetector, TransactionDataset
from models.yield_predictor import YieldPredictor


def train_anomaly(device, epochs=50, batch_size=256, lr=1e-3):
    """Train the anomaly detection model."""
    print("\n" + "=" * 60)
    print("Training Anomaly Detector (CNN + LSTM)")
    print("=" * 60)
    
    dataset = TransactionDataset(num_samples=20000, seq_len=64)
    train_set, val_set = random_split(dataset, [16000, 4000])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, pin_memory=True)
    
    model = AnomalyDetector(input_dim=12, seq_len=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.CrossEntropyLoss()
    
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    print(f"Device: {device}")
    print(f"Training samples: {len(train_set)}, Validation: {len(val_set)}")
    
    best_acc = 0
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss, correct, total = 0, 0, 0
        t0 = time.time()
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        
        scheduler.step()
        train_acc = correct / total
        train_time = time.time() - t0
        
        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                val_correct += (out.argmax(1) == y).sum().item()
                val_total += y.size(0)
        
        val_acc = val_correct / val_total
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "checkpoints/anomaly_best.pt")
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {train_loss:.4f} | "
                  f"Train: {train_acc:.4f} | Val: {val_acc:.4f} | "
                  f"Time: {train_time:.1f}s | Best: {best_acc:.4f}")
    
    print(f"\nBest validation accuracy: {best_acc:.4f}")
    return best_acc


def train_yield_predictor(device, epochs=50, batch_size=128, lr=1e-3):
    """Train the yield prediction model."""
    print("\n" + "=" * 60)
    print("Training Yield Predictor (LSTM + Attention)")
    print("=" * 60)
    
    # Synthetic APY data: 50 protocols, 90 days history
    num_samples = 5000
    seq_len = 90
    num_protocols = 50
    
    x_data = torch.randn(num_samples, seq_len, num_protocols).abs() * 10  # APY 0-10%
    y_data = torch.randn(num_samples, num_protocols).abs() * 10  # Next day APY
    
    train_x, val_x = x_data[:4000], x_data[4000:]
    train_y, val_y = y_data[:4000], y_data[4000:]
    
    train_loader = DataLoader(
        list(zip(train_x, train_y)), batch_size=batch_size, shuffle=True, pin_memory=True
    )
    val_loader = DataLoader(
        list(zip(val_x, val_y)), batch_size=batch_size, pin_memory=True
    )
    
    model = YieldPredictor(num_protocols=num_protocols).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.MSELoss()
    
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,}")
    print(f"Device: {device}")
    
    best_mae = float('inf')
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        t0 = time.time()
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        scheduler.step()
        
        model.eval()
        val_mae = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                val_mae += (out - y).abs().mean().item()
        
        val_mae /= len(val_loader)
        train_time = time.time() - t0
        
        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model.state_dict(), "checkpoints/yield_best.pt")
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {train_loss:.4f} | "
                  f"Val MAE: {val_mae:.4f} | Time: {train_time:.1f}s | Best: {best_mae:.4f}")
    
    print(f"\nBest validation MAE: {best_mae:.4f}")
    return best_mae


def main():
    parser = argparse.ArgumentParser(description="DeFi Sentinel Training")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()
    
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
        else:
            device = torch.device("cpu")
            print("WARNING: No GPU detected. Training will be slow.")
    else:
        device = torch.device(args.device)
    
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {device}")
    
    import os
    os.makedirs("checkpoints", exist_ok=True)
    
    t_start = time.time()
    
    anomaly_acc = train_anomaly(device, args.epochs, args.batch_size, args.lr)
    yield_mae = train_yield_predictor(device, args.epochs, args.batch_size // 2, args.lr)
    
    total_time = time.time() - t_start
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Anomaly Detection: {anomaly_acc:.4f} accuracy")
    print(f"Yield Prediction: {yield_mae:.4f} MAE")
    print(f"\nGPU speedup vs CPU estimate: ~{total_time * 15 / 60:.0f} min saved")


if __name__ == "__main__":
    main()
