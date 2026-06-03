"""
DeFi Sentinel - Yield Prediction Model (LSTM + Attention)
Predicts APY trends across DeFi protocols.
"""
import torch
import torch.nn as nn


class YieldPredictor(nn.Module):
    """
    LSTM + Attention for multi-protocol APY prediction.
    
    Input: (batch, seq_len, num_protocols) — historical APY values
    Output: (batch, num_protocols) — predicted next-day APY
    """
    
    def __init__(self, num_protocols=50, seq_len=90, lstm_hidden=128):
        super().__init__()
        
        # Protocol embedding
        self.protocol_embed = nn.Linear(num_protocols, 64)
        
        # Temporal encoder
        self.lstm = nn.LSTM(
            64, lstm_hidden, num_layers=2,
            batch_first=True, dropout=0.2
        )
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            lstm_hidden, num_heads=4, batch_first=True
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(lstm_hidden, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_protocols),
        )
    
    def forward(self, x):
        # x: (batch, seq_len, num_protocols)
        embedded = self.protocol_embed(x)
        lstm_out, _ = self.lstm(embedded)
        
        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Use last timestep
        return self.decoder(attn_out[:, -1, :])
