import json
import torch
from torch.utils.data import Dataset
import os
import glob
import networkx as nx
from torch_geometric.data import Data

def convert_simulator_data_to_pyg(snap_dict: dict, routing_dict: dict, norm_radius: float = 7e6) -> Data:
    """
    Converts topology and routing JSON snapshot records into a PyTorch Geometric Data object.
    
    Args:
        snap_dict: Record from topology_dataset.jsonl (nodes, edges, timestep)
        routing_dict: Record from routing_dataset.jsonl (next_hop_tables, gs_pair_paths)
        norm_radius: Normalization factor for XYZ satellite coordinates (~orbit radius in meters)
    """
    nodes_dict = snap_dict["nodes"]
    edges_list = snap_dict["edges"]
    next_hop_tables = routing_dict["next_hop_tables"]

    # 1. Map string node IDs ("sat_0_0", "New York") to integer indices 0..N-1
    node_id_to_idx = {node_id: i for i, node_id in enumerate(nodes_dict.keys())}

    # 2. Construct Normalized Node Feature Matrix X [N, 6]
    features = []
    for attrs in nodes_dict.values():
        pos = [p / norm_radius for p in attrs["pos"]]  # Normalized XYZ
        is_sat = 1.0 if attrs["type"] == "satellite" else 0.0
        plane = float(attrs["plane"]) if attrs["plane"] is not None else -1.0
        sat_idx = float(attrs["sat_idx"]) if attrs["sat_idx"] is not None else -1.0
        
        features.append(pos + [is_sat, plane, sat_idx])
        
    x = torch.tensor(features, dtype=torch.float32)

    # 3. Construct edge_index COO tensor & NetworkX graph for local port indexing
    nx_graph = nx.Graph()
    nx_graph.add_nodes_from(node_id_to_idx.values())  # Ensure isolated nodes are added to prevent NetworkXError
    coo_src, coo_dst = [], []

    for edge in edges_list:
        u = node_id_to_idx[edge["source"]]
        v = node_id_to_idx[edge["target"]]
        
        coo_src.extend([u, v])
        coo_dst.extend([v, u])
        nx_graph.add_edge(u, v)

    edge_index = torch.tensor([coo_src, coo_dst], dtype=torch.long)

    # 4. Map simulator next_hop_tables directly to port training targets (y)
    src_nodes, dst_nodes, target_ports = [], [], []

    for src_id, table in next_hop_tables.items():
        if src_id not in node_id_to_idx:
            continue
        s_idx = node_id_to_idx[src_id]

        # Sort neighbors to enforce deterministic port index ordering (0, 1, 2, 3...)
        neighbors = sorted(list(nx_graph.neighbors(s_idx)))
        neighbor_to_port = {nbr: port for port, nbr in enumerate(neighbors)}

        for dst_id, next_hop_id in table.items():
            if dst_id not in node_id_to_idx or next_hop_id not in node_id_to_idx:
                continue
            d_idx = node_id_to_idx[dst_id]
            next_hop_idx = node_id_to_idx[next_hop_id]

            # Convert neighboring satellite ID to outgoing port index
            if next_hop_idx in neighbor_to_port:
                src_nodes.append(s_idx)
                dst_nodes.append(d_idx)
                target_ports.append(neighbor_to_port[next_hop_idx])

    return Data(
        x=x,
        edge_index=edge_index,
        src_idx=torch.tensor(src_nodes, dtype=torch.long),
        dst_idx=torch.tensor(dst_nodes, dtype=torch.long),
        y=torch.tensor(target_ports, dtype=torch.long),
        timestep=snap_dict.get("timestep", 0.0)
    )

class SatelliteDataset(Dataset):
    def __init__(self, topo_path_or_dir: str, routing_path: str = None):
        self.pyg_snapshots = []
        
        # Scenario 1: Loaded with two explicit file paths (backwards compatibility)
        if routing_path is not None:
            self._load_file_pair(topo_path_or_dir, routing_path)
        # Scenario 2: Loaded with a single directory path to scan multiple runs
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
                    self.pyg_snapshots.append(data)

    def __len__(self):
        return len(self.pyg_snapshots)

    def __getitem__(self, idx):
        return self.pyg_snapshots[idx]

def collate_snapshots(batch):
    return batch[0]  # Pass snapshots individually due to per-timestep graph evaluations
