import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPRouter(nn.Module):
    def __init__(self, in_features: int = 12, hidden_dim: int = 64, num_ports: int = 8):
        """
        Lightweight Multi-Layer Perceptron (MLP) Student Router.
        
        Args:
            in_features: Number of combined features (source + destination nodes).
                         Default: 12 (6 features for source, 6 for destination).
            hidden_dim: Size of hidden dimensions.
            num_ports: Number of routing ports (classes).
        """
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, num_ports)
        self.dropout = nn.Dropout(p=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_features] concatenation of source and destination raw features.
            
        Returns:
            logits: [B, num_ports] probabilities over target ports.
        """
        out = F.relu(self.fc1(x))
        out = self.dropout(out)
        out = F.relu(self.fc2(out))
        logits = self.fc3(out)
        return logits
