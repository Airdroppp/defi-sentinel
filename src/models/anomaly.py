"""
DeFi Sentinel - Anomaly Detection Model (CNN + LSTM)
Detects suspicious on-chain transaction patterns.
"""
import torch
import torch.nn as nn


class AnomalyDetector(nn.Module):
    """
    CNN + LSTM hybrid for transaction sequence anomaly detection.
    
    Input: (batch, seq_len, features) where features = [amount, gas, timing, 
           contract_calls, token_transfers, address_entropy, ...]
    Output: (batch, 2) — probability of [normal, suspicious]
    """
    
    def __init__(self, input_dim=12, seq_len=64, cnn_channels=64, lstm_hidden=128, num_classes=2):
        super().__init__()
        
        # CNN branch — local pattern extraction
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels),
            nn.ReLU(),
            nn.Conv1d(cnn_channels, cnn_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_channels // 2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(seq_len),
        )
        
        # LSTM branch — temporal dependencies
        self.lstm = nn.LSTM(
            input_dim + cnn_channels // 2,
            lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True,
        )
        
        # Attention pooling
        self.attention = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )
    
    def forward(self, x):
        # x: (batch, seq_len, features)
        batch_size, seq_len, _ = x.shape
        
        # CNN: (batch, features, seq_len) -> (batch, channels, seq_len)
        cnn_in = x.permute(0, 2, 1)
        cnn_out = self.cnn(cnn_in).permute(0, 2, 1)  # -> (batch, seq_len, channels)
        
        # Concatenate CNN features with original input
        combined = torch.cat([x, cnn_out], dim=-1)
        
        # LSTM: (batch, seq_len, hidden*2)
        lstm_out, _ = self.lstm(combined)
        
        # Attention pooling
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = (lstm_out * attn_weights).sum(dim=1)
        
        return self.classifier(context)


class TransactionDataset(torch.utils.data.Dataset):
    """Synthetic transaction data for demo. Replace with real on-chain data."""
    
    def __init__(self, num_samples=10000, seq_len=64, input_dim=12):
        self.data = torch.randn(num_samples, seq_len, input_dim)
        self.labels = torch.randint(0, 2, (num_samples,))
        
        # Inject anomaly patterns for suspicious samples
        anomaly_mask = self.labels == 1
        self.data[anomaly_mask, -5:, :3] *= 5.0  # Spike in amount/gas/timing
        self.data[anomaly_mask, -10:-5, 3:6] *= 3.0  # Burst contract calls
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]
