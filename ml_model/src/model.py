import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATv2Conv

class GCNRouter(nn.Module):
    def __init__(self, in_features: int = 33, hidden_dim: int = 128, num_ports: int = 9):
        """
        GCN Router for Satellite Constellations.
        
        Args:
            in_features: Number of features per satellite node.
            hidden_dim: Hidden dimension size for GCN embeddings.
            num_ports: Number of outgoing ports per satellite + 1 for DROP action (default: 9).
        """
        super().__init__()
        # Graph Convolutional Layers capture spatial topology
        self.conv1 = GCNConv(in_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
        # Policy Head: maps [current_node_embed || dest_node_embed] -> ISL Port Index or DROP (shows probability for each port)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, num_ports)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [N, in_features] Matrix of satellite state features.
            edge_index: [2, E] Edge list from simulator adjacency matrix.
            src_idx: [B] Batch tensor of source node indices.
            dst_idx: [B] Batch tensor of destination node indices.
            
        Returns:
            logits: [B, num_ports] Unnormalized probabilities for each outgoing ISL port.
        """
        # Compute topology-aware node embeddings across the constellation
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))  # [N, hidden_dim]

        # Extract embeddings for specific (source, destination) pairs
        h_src = h[src_idx]  # [B, hidden_dim]
        h_dst = h[dst_idx]  # [B, hidden_dim]

        # Concatenate state representations
        pair_representation = torch.cat([h_src, h_dst], dim=-1)  # [B, hidden_dim * 2]

        # Classify optimal outgoing ISL port
        logits = self.classifier(pair_representation)
        return logits

class ResGATRouter(nn.Module):
    def __init__(self, in_features: int = 6, hidden_dim: int = 256, heads: int = 4, num_layers: int = 4, num_ports: int = 9):
        """
        Deep Residual GATv2 Router Teacher Model for Satellite Constellations.
        Uses 4-head GATv2 multi-head attention and 4-layer residual skip connections for high-accuracy detour routing around dynamic link failures.
        """
        super().__init__()
        self.in_proj = nn.Linear(in_features, hidden_dim)
        
        self.convs = nn.ModuleList([
            GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, concat=True)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, num_ports)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.in_proj(x))
        for conv, norm in zip(self.convs, self.norms):
            h_next = F.relu(conv(h, edge_index))
            h = norm(h + h_next)  # Residual skip connection + LayerNorm

        h_src = h[src_idx]
        h_dst = h[dst_idx]
        pair_rep = torch.cat([h_src, h_dst], dim=-1)
        return self.classifier(pair_rep)
