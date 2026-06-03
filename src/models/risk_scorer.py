"""
DeFi Sentinel - Risk Scorer (Graph Neural Network)
Analyzes smart contract interaction graphs for risk assessment.
"""
import torch
import torch.nn as nn


class RiskGNN(nn.Module):
    """
    Simple GNN for protocol risk scoring.
    Uses message-passing on contract interaction graphs.
    
    Input: node features (contracts), edge_index (interactions)
    Output: (batch, 1) — risk score 0-100
    """
    
    def __init__(self, in_features=16, hidden=64, num_layers=3):
        super().__init__()
        
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(in_features, hidden))
        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hidden, hidden))
        
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden) for _ in range(num_layers)
        ])
        
        self.readout = nn.Sequential(
            nn.Linear(hidden, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),  # Output 0-1, multiply by 100 for score
        )
    
    def forward(self, x, edge_index, batch=None):
        """
        x: (num_nodes, in_features)
        edge_index: (2, num_edges)
        batch: (num_nodes,) — batch assignment
        """
        # Simple message passing (no torch_geometric dependency for demo)
        for i, (layer, bn) in enumerate(zip(self.layers, self.batch_norms)):
            # Aggregate neighbor features
            src, dst = edge_index
            agg = torch.zeros_like(x)
            agg.index_add_(0, dst, x[src])
            deg = torch.zeros(x.size(0), device=x.device)
            deg.index_add_(0, dst, torch.ones(src.size(0), device=x.device))
            deg = deg.clamp(min=1).unsqueeze(-1)
            agg = agg / deg
            
            # Combine self + neighbors
            x = layer(x + agg)
            x = bn(x)
            x = torch.relu(x)
        
        # Global mean pooling
        if batch is not None:
            from torch_scatter import scatter_mean
            x = scatter_mean(x, batch, dim=0)
        else:
            x = x.mean(dim=0, keepdim=True)
        
        return self.readout(x) * 100  # Scale to 0-100
