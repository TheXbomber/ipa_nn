import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATv2Conv

class GCNRouter(nn.Module):
    def __init__(self, in_features: int = 6, hidden_dim: int = 256, num_layers: int = 6, num_ports: int = 8, hop_features: int = 0):
        """
        Deep Residual GCN Router for Satellite Constellations with Edge Distance Weighting.
        
        Args:
            in_features: size of the raw feature vector associated with each node (default: 6 for [x, y, z, is_sat, plane_idx, sat_idx]).
            hidden_dim: size of primary satellite state (default: 256).
            num_layers: number of GCN layers and hops to look ahead (default: 6).
            num_ports: number of output ports (default: 8).
            hop_features: number of per-hop IPA features concatenated to the pair
                representation before the classifier (default: 0, legacy pair-only
                classifier). Set to 42 to let the teacher see interface states,
                ingress and port geometry.
        """
        super().__init__()
        self.hop_features = hop_features
        self.in_proj = nn.Linear(in_features, hidden_dim)           # Layer 1 - Stage 1 (maps the 6 raw features to a hidden dimension of 256)
        self.convs = nn.ModuleList([                                # Stage 2 (each satellite inspects neighbor nodes up to 6 hops away)
            GCNConv(hidden_dim, hidden_dim)                         # Layers 2 to 7
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)     # Normalizes the features after each GCN layer
        ])
        self.hop_norm = nn.LayerNorm(hop_features) if hop_features > 0 else None
        self.classifier = nn.Sequential(                            # Stage 3 (produces forwarding table entries)
            nn.Linear(hidden_dim * 2 + 5 + hop_features, hidden_dim),  # Layer 8
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, num_ports)                        # Layer 9
        )

        # Stage 1: Node Projection (1 Linear Layer)
        #   [N, 6]  ──►  Linear(6 → 256)  ──►  [N, 256]
        #                       │
        # Stage 2: Graph Backbone (num_layers = 6 GCN Layers)
        #   [N, 256] ──► [GCNConv(256→256) + Residual + LayerNorm] x 6 ──► [N, 256]
        #                       │
        # Stage 3: Decision Classifier (2 Linear Layers)
        #   Pair Rep: [h_src (256) || h_dst (256) || rel_features (5) || hop_features] = 517 + hop_features dims
        #   517+hop  ──►  Linear(→ 256) + ReLU + Dropout  ──►  Linear(256 → 8)  ──►  8 Port Logits

    def compute_backbone(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Computes and caches GCN node representations for the static graph."""
        src_pos = x[edge_index[0], :3]
        dst_pos = x[edge_index[1], :3]
        edge_dist = torch.norm(dst_pos - src_pos, dim=-1)
        edge_weight = 1.0 / (edge_dist + 1e-5)

        h = F.relu(self.in_proj(x))
        for conv, norm in zip(self.convs, self.norms):
            h_next = F.relu(conv(h, edge_index, edge_weight=edge_weight))
            h = norm(h + h_next)
        return h

    def forward_from_embeddings(self, h: torch.Tensor, x: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor, hop_x: torch.Tensor = None) -> torch.Tensor:
        """Fast classifier evaluation using precomputed node embeddings h."""
        h_src = h[src_idx]
        h_dst = h[dst_idx]

        rel_pos = x[dst_idx, :3] - x[src_idx, :3]
        rel_dist = torch.norm(rel_pos, dim=-1, keepdim=True)
        rel_plane = torch.abs(x[dst_idx, 4:5] - x[src_idx, 4:5])

        pair_rep = torch.cat([h_src, h_dst, rel_pos, rel_dist, rel_plane], dim=-1)
        if self.hop_features > 0:
            if hop_x is None:
                raise ValueError("This teacher was trained with per-hop features; pass hop_x.")
            pair_rep = torch.cat([pair_rep, self.hop_norm(hop_x[:, :self.hop_features])], dim=-1)
        return self.classifier(pair_rep)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor, hop_x: torch.Tensor = None) -> torch.Tensor:
        h = self.compute_backbone(x, edge_index)
        return self.forward_from_embeddings(h, x, src_idx, dst_idx, hop_x=hop_x)

class ResGATRouter(nn.Module):
    def __init__(self, in_features: int = 6, hidden_dim: int = 256, heads: int = 4, num_layers: int = 6, num_ports: int = 8, hop_features: int = 0):
        """
        Deep Edge-Aware Residual GATv2 Router Teacher Model for Satellite Constellations.
        Uses 4-head GATv2 multi-head attention with edge distance features and 6-layer residual skip connections.

        hop_features: per-hop IPA features concatenated to the pair representation
            before the classifier (0 keeps the legacy pair-only classifier).
        """
        super().__init__()
        self.hop_features = hop_features
        self.in_proj = nn.Linear(in_features, hidden_dim)
        
        self.convs = nn.ModuleList([
            GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, concat=True, edge_dim=1)
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        self.hop_norm = nn.LayerNorm(hop_features) if hop_features > 0 else None
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 5 + hop_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, num_ports)
        )

    def compute_backbone(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Computes and caches GATv2 node representations for the static graph."""
        src_pos = x[edge_index[0], :3]
        dst_pos = x[edge_index[1], :3]
        edge_attr = torch.norm(dst_pos - src_pos, dim=-1, keepdim=True)

        h = F.relu(self.in_proj(x))
        for conv, norm in zip(self.convs, self.norms):
            h_next = F.relu(conv(h, edge_index, edge_attr=edge_attr))
            h = norm(h + h_next)
        return h

    def forward_from_embeddings(self, h: torch.Tensor, x: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor, hop_x: torch.Tensor = None) -> torch.Tensor:
        """Fast classifier evaluation using precomputed node embeddings h."""
        h_src = h[src_idx]
        h_dst = h[dst_idx]

        rel_pos = x[dst_idx, :3] - x[src_idx, :3]
        rel_dist = torch.norm(rel_pos, dim=-1, keepdim=True)
        rel_plane = torch.abs(x[dst_idx, 4:5] - x[src_idx, 4:5])

        pair_rep = torch.cat([h_src, h_dst, rel_pos, rel_dist, rel_plane], dim=-1)
        if self.hop_features > 0:
            if hop_x is None:
                raise ValueError("This teacher was trained with per-hop features; pass hop_x.")
            pair_rep = torch.cat([pair_rep, self.hop_norm(hop_x[:, :self.hop_features])], dim=-1)
        return self.classifier(pair_rep)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor, hop_x: torch.Tensor = None) -> torch.Tensor:
        h = self.compute_backbone(x, edge_index)
        return self.forward_from_embeddings(h, x, src_idx, dst_idx, hop_x=hop_x)
