import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPRouter(nn.Module):
    def __init__(self, in_features: int = 33, hidden_dim: int = 64, num_ports: int = 9):
        """
        Lightweight Multi-Layer Perceptron (MLP) Student Router for Intelligent Packets (IPA).
        
        Args:
            in_features: Number of per-hop features:
                         [8 interface states || 1 ingress || 6 curr || 6 dst || 3 rel_vec || 1 rel_dist || 8 port cosines || 8 distance progress || 1 rel plane] = 42.
            hidden_dim: Size of primary hidden dimension (128).
            num_ports: Number of routing ports (classes 0..7) + 1 DROP class (class 8). Default: 9.
        """
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, num_ports)
        self.dropout = nn.Dropout(p=0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_features] per-hop IPA feature tensor.
            
        Returns:
            logits: [B, num_ports] unnormalized log probabilities over target ports + DROP.
        """
        out = F.relu(self.fc1(x))
        out = self.dropout(out)
        out = F.relu(self.fc2(out))
        logits = self.fc3(out)
        return logits
