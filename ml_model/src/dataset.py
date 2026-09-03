import json
import torch
from torch.utils.data import Dataset
import os
import glob
import networkx as nx
from torch_geometric.data import Data

def convert_simulator_data_to_pyg(snap_dict: dict, routing_dict: dict, max_degree: int = 8, norm_radius: float = 7e6) -> Data:
    """
    Converts topology and routing JSON snapshot records into a PyTorch Geometric Data object
    compliant with the IPA per-hop feature formulation (Polverini et al. Sec III & IV-A).
    """
    nodes_dict = snap_dict["nodes"]
    edges_list = snap_dict["edges"]
    local_records = routing_dict.get("local_hop_records", [])

    # 1. Map string node IDs ("sat_0_0", "gs_1") to integer indices 0..N-1
    node_id_to_idx = {node_id: i for i, node_id in enumerate(nodes_dict.keys())}

    # 2. Construct Normalized Node Feature Matrix X [N, 6]
    node_features_map = {}
    features = []
    for node_id, attrs in nodes_dict.items():
        pos = [p / norm_radius for p in attrs["pos"]]  # Normalized XYZ
        is_sat = 1.0 if attrs["type"] == "satellite" else 0.0
        plane = float(attrs["plane"]) if attrs.get("plane") is not None else -1.0
        sat_idx = float(attrs["sat_idx"]) if attrs.get("sat_idx") is not None else -1.0
        feat_vector = pos + [is_sat, plane, sat_idx]
        node_features_map[node_id] = feat_vector
        features.append(feat_vector)
        
    x = torch.tensor(features, dtype=torch.float32)

    # 3. Construct edge_index COO tensor & NetworkX graph (excluding failed links)
    failed_edges_set = set(frozenset(e) for e in snap_dict.get("failed_edges", []))
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(node_id_to_idx.values())
    coo_src, coo_dst = [], []

    for edge in edges_list:
        u = node_id_to_idx[edge["source"]]
        v = node_id_to_idx[edge["target"]]
        edge_pair = frozenset({edge["source"], edge["target"]})
        nx_graph.add_edge(u, v)
        
        # Only add functional links to GCN topology edge_index
        if not edge.get("failed", False) and edge_pair not in failed_edges_set:
            coo_src.extend([u, v])
            coo_dst.extend([v, u])

    edge_index = torch.tensor([coo_src, coo_dst], dtype=torch.long)

    # 4. Process Hop-by-Hop LOCAL Rerouting Records for ML Training
    src_nodes, dst_nodes, target_ports = [], [], []
    student_features_list = []

    if local_records:
        for rec in local_records:
            curr_id = rec["curr_node"]
            dst_id = rec["dst_node"]
            if curr_id not in node_id_to_idx or dst_id not in node_id_to_idx:
                continue

            s_idx = node_id_to_idx[curr_id]
            d_idx = node_id_to_idx[dst_id]

            # Extract interface states up to max_degree
            if_states = rec["interface_states"][:max_degree]
            if len(if_states) < max_degree:
                if_states = if_states + [0] * (max_degree - len(if_states))

            ingress_port_norm = float(rec["ingress_port"] + 1) / float(max_degree + 1)
            norm_ttl = float(rec["ttl_remaining"]) / float(rec.get("max_ttl", 30))

            curr_feat = node_features_map[curr_id]
            dst_feat = node_features_map[dst_id]

            # Combined per-hop Student input vector: 8 (interfaces) + 1 (ingress) + 1 (ttl) + 6 (curr) + 6 (dst) = 22
            student_vec = if_states + [ingress_port_norm, norm_ttl] + curr_feat + dst_feat
            student_features_list.append(student_vec)

            src_nodes.append(s_idx)
            dst_nodes.append(d_idx)
            target_ports.append(min(rec["next_port"], max_degree))  # Class max_degree = DROP
    else:
        # Fallback to nominal next_hop_tables if local_hop_records not present
        next_hop_tables = routing_dict.get("next_hop_tables", {})
        for src_id, table in next_hop_tables.items():
            if src_id not in node_id_to_idx:
                continue
            s_idx = node_id_to_idx[src_id]
            neighbors = sorted(list(nx_graph.neighbors(s_idx)))
            nbr_map = {nbr: p for p, nbr in enumerate(neighbors)}

            for dst_id, nxt_id in table.items():
                if dst_id not in node_id_to_idx or nxt_id not in node_id_to_idx:
                    continue
                d_idx = node_id_to_idx[dst_id]
                nxt_idx = node_id_to_idx[nxt_id]

                if nxt_idx in nbr_map:
                    if_states = [1] * min(len(neighbors), max_degree) + [0] * max(0, max_degree - len(neighbors))
                    student_vec = if_states + [0.0, 1.0] + node_features_map[src_id] + node_features_map[dst_id]
                    student_features_list.append(student_vec)
                    src_nodes.append(s_idx)
                    dst_nodes.append(d_idx)
                    target_ports.append(nbr_map[nxt_idx])

    if not student_features_list:
        student_features_tensor = torch.zeros((0, 22), dtype=torch.float32)
        src_nodes_tensor = torch.zeros((0,), dtype=torch.long)
        dst_nodes_tensor = torch.zeros((0,), dtype=torch.long)
        target_ports_tensor = torch.zeros((0,), dtype=torch.long)
    else:
        student_features_tensor = torch.tensor(student_features_list, dtype=torch.float32)
        src_nodes_tensor = torch.tensor(src_nodes, dtype=torch.long)
        dst_nodes_tensor = torch.tensor(dst_nodes, dtype=torch.long)
        target_ports_tensor = torch.tensor(target_ports, dtype=torch.long)

    return Data(
        x=x,
        edge_index=edge_index,
        src_idx=src_nodes_tensor,
        dst_idx=dst_nodes_tensor,
        student_x=student_features_tensor,
        y=target_ports_tensor,
        timestep=snap_dict.get("timestep", 0.0),
        node_ids=list(node_id_to_idx.keys())
    )

class SatelliteDataset(Dataset):
    def __init__(self, topo_path_or_dir: str, routing_path: str = None):
        self.pyg_snapshots = []
        
        if routing_path is not None:
            self._load_file_pair(topo_path_or_dir, routing_path)
        else:
            if os.path.isdir(topo_path_or_dir):
                topo_patterns = [
                    os.path.join(topo_path_or_dir, "*topology*.jsonl"),
                    os.path.join(topo_path_or_dir, "topology_*.jsonl")
                ]
                topo_files = []
                for pattern in topo_patterns:
                    topo_files.extend(glob.glob(pattern))
                topo_files = sorted(list(set(topo_files)))
                
                if not topo_files:
                    print(f"Warning: No topology files found in directory '{topo_path_or_dir}'")
                
                for t_file in topo_files:
                    dir_name = os.path.dirname(t_file)
                    base_name = os.path.basename(t_file)
                    
                    r_base_name = base_name.replace("topology", "routing")
                    r_file = os.path.join(dir_name, r_base_name)
                    
                    if os.path.exists(r_file):
                        print(f"Loading paired dataset: {base_name} & {r_base_name}")
                        self._load_file_pair(t_file, r_file)
                    else:
                        print(f"Warning: Paired routing file '{r_file}' not found for '{t_file}'")
            elif os.path.exists(topo_path_or_dir):
                raise ValueError("If topo_path_or_dir is a file path, routing_path must also be provided.")
            else:
                raise FileNotFoundError(f"Directory or file path '{topo_path_or_dir}' does not exist.")

    def _load_file_pair(self, topo_path: str, routing_path: str):
        with open(topo_path, "r") as f_top, open(routing_path, "r") as f_rout:
            for line_top, line_rout in zip(f_top, f_rout):
                if line_top.strip() and line_rout.strip():
                    snap_dict = json.loads(line_top.strip())
                    rout_dict = json.loads(line_rout.strip())
                    data = convert_simulator_data_to_pyg(snap_dict, rout_dict)
                    if data.y.size(0) > 0:
                        self.pyg_snapshots.append(data)

    def __len__(self):
        return len(self.pyg_snapshots)

    def __getitem__(self, idx):
        return self.pyg_snapshots[idx]

def collate_snapshots(batch):
    return batch[0]  # Pass snapshots individually due to per-timestep graph evaluations
