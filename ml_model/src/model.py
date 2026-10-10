import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATv2Conv

class GCNRouter(nn.Module):
    def __init__(self, in_features: int = 6, hidden_dim: int = 256, num_layers: int = 6, num_ports: int = 8):
        """
        Deep Residual GCN Router for Satellite Constellations with Edge Distance Weighting.
        """
        super().__init__()
        self.in_proj = nn.Linear(in_features, hidden_dim)
        self.convs = nn.ModuleList([
            GCNConv(hidden_dim, hidden_dim)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 5, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, num_ports)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        # Compute normalized 3D edge distances for GCN edge weighting
        src_pos = x[edge_index[0], :3]
        dst_pos = x[edge_index[1], :3]
        edge_dist = torch.norm(dst_pos - src_pos, dim=-1)
        edge_weight = 1.0 / (edge_dist + 1e-5)

        h = F.relu(self.in_proj(x))
        for conv, norm in zip(self.convs, self.norms):
            h_next = F.relu(conv(h, edge_index, edge_weight=edge_weight))
            h = norm(h + h_next)

        h_src = h[src_idx]
        h_dst = h[dst_idx]

        rel_pos = x[dst_idx, :3] - x[src_idx, :3]
        rel_dist = torch.norm(rel_pos, dim=-1, keepdim=True)
        rel_plane = torch.abs(x[dst_idx, 4:5] - x[src_idx, 4:5])

        pair_rep = torch.cat([h_src, h_dst, rel_pos, rel_dist, rel_plane], dim=-1)
        return self.classifier(pair_rep)

class ResGATRouter(nn.Module):
    def __init__(self, in_features: int = 6, hidden_dim: int = 256, heads: int = 4, num_layers: int = 6, num_ports: int = 8):
        """
        Deep Edge-Aware Residual GATv2 Router Teacher Model for Satellite Constellations.
        Uses 4-head GATv2 multi-head attention with edge distance features and 6-layer residual skip connections.
        """
        super().__init__()
        self.in_proj = nn.Linear(in_features, hidden_dim)
        
        self.convs = nn.ModuleList([
            GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, concat=True, edge_dim=1)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 5, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, num_ports)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        # Compute normalized 3D edge distance features [E, 1]
        src_pos = x[edge_index[0], :3]
        dst_pos = x[edge_index[1], :3]
        edge_attr = torch.norm(dst_pos - src_pos, dim=-1, keepdim=True)

        h = F.relu(self.in_proj(x))
        for conv, norm in zip(self.convs, self.norms):
            h_next = F.relu(conv(h, edge_index, edge_attr=edge_attr))
            h = norm(h + h_next)  # Residual skip + LayerNorm

        h_src = h[src_idx]
        h_dst = h[dst_idx]

        # Enriched geometric deltas for policy head
        rel_pos = x[dst_idx, :3] - x[src_idx, :3]
        rel_dist = torch.norm(rel_pos, dim=-1, keepdim=True)
        rel_plane = torch.abs(x[dst_idx, 4:5] - x[src_idx, 4:5])

        pair_rep = torch.cat([h_src, h_dst, rel_pos, rel_dist, rel_plane], dim=-1)
        return self.classifier(pair_rep)
