import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCNRouter(nn.Module):
    def __init__(self, in_features: int = 6, hidden_dim: int = 64, num_ports: int = 4):
        """
        GCN Router for Satellite Constellations.
        
        Args:
            in_features: Number of features per satellite node (e.g., 3D pos, velocity, plane ID).
            hidden_dim: Hidden dimension size for GCN embeddings.
            num_ports: Number of outgoing ports per satellite (default: 4 -> +Intra, -Intra, +Inter, -Inter).
        """
        super().__init__()
        # Graph Convolutional Layers capture spatial topology
        self.conv1 = GCNConv(in_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        
        # Policy Head: maps [current_node_embed || dest_node_embed] -> ISL Port Index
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
        # Step 1: Compute topology-aware node embeddings across the constellation
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))  # [N, hidden_dim]

        # Step 2: Extract embeddings for specific (source, destination) pairs
        h_src = h[src_idx]  # [B, hidden_dim]
        h_dst = h[dst_idx]  # [B, hidden_dim]

        # Step 3: Concatenate state representations
        pair_representation = torch.cat([h_src, h_dst], dim=-1)  # [B, hidden_dim * 2]

        # Step 4: Classify optimal outgoing ISL port
        logits = self.classifier(pair_representation)
        return logits
