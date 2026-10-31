import json
import math
import torch
from torch.utils.data import Dataset
import os
import numpy as np
import glob
import networkx as nx
from torch_geometric.data import Data
from tqdm import tqdm

# Bump whenever the parsed feature/label layout changes so old disk caches
# (which store Data objects directly) are ignored and rebuilt.
CACHE_VERSION = 2

def get_canonical_neighbors(graph, node_idx, idx_to_node_id):
    """
    Returns neighbors in the canonical port order used by RoutingSolver:
    lexicographic by node ID. Failed links are intentionally kept in this
    list because their physical ports still exist and must stay index-aligned.
    """
    return sorted(graph.neighbors(node_idx), key=lambda nbr: idx_to_node_id[nbr])

def compute_port_directional_cosines(curr_pos: list, nbr_positions: list, dst_pos: list, max_degree: int = 8) -> list:
    """
    Computes unit vector dot products (directional cosines) between candidate neighbor ports and target direction.
    Returns a list of max_degree float values in [-1.0, 1.0]. Inactive/unused ports default to -1.0.
    """
    xc, yc, zc = curr_pos[0], curr_pos[1], curr_pos[2]
    xd, yd, zd = dst_pos[0], dst_pos[1], dst_pos[2]
    
    dx, dy, dz = xd - xc, yd - yc, zd - zc
    d_norm = (dx**2 + dy**2 + dz**2)**0.5 + 1e-6
    ux_d, uy_d, uz_d = dx / d_norm, dy / d_norm, dz / d_norm
    
    cosines = []
    for p in range(max_degree):
        if p < len(nbr_positions) and nbr_positions[p] is not None:
            xn, yn, zn = nbr_positions[p][0], nbr_positions[p][1], nbr_positions[p][2]
            vx, vy, vz = xn - xc, yn - yc, zn - zc
            v_norm = (vx**2 + vy**2 + vz**2)**0.5 + 1e-6
            cos_val = (vx * ux_d + vy * uy_d + vz * uz_d) / v_norm
            cosines.append(float(cos_val))
        else:
            cosines.append(-1.0)
            
    return cosines

def compute_port_distance_progress(curr_pos: list, nbr_positions: list, dst_pos: list, max_degree: int = 8) -> list:
    """
    Computes Euclidean distance reduction ratio per neighbor port toward target destination.
    Returns a list of max_degree float values. Inactive/unused ports default to 0.0.
    """
    xc, yc, zc = curr_pos[0], curr_pos[1], curr_pos[2]
    xd, yd, zd = dst_pos[0], dst_pos[1], dst_pos[2]
    d_curr = ((xd - xc)**2 + (yd - yc)**2 + (zd - zc)**2)**0.5 + 1e-6

    progress = []
    for p in range(max_degree):
        if p < len(nbr_positions) and nbr_positions[p] is not None:
            xn, yn, zn = nbr_positions[p][0], nbr_positions[p][1], nbr_positions[p][2]
            d_nbr = ((xd - xn)**2 + (yd - yn)**2 + (zd - zn)**2)**0.5
            p_val = (d_curr - d_nbr) / d_curr
            progress.append(float(p_val))
        else:
            progress.append(0.0)
    return progress

def compute_rel_plane_dist(curr_attrs: dict, dst_attrs: dict, max_plane: float) -> float:
    p_curr = curr_attrs.get("plane")
    p_dst = dst_attrs.get("plane")
    if p_curr is not None and p_dst is not None and max_plane > 0:
        return float(abs(float(p_dst) - float(p_curr)) / float(max_plane))
    return 0.0

def compute_spherical_deltas(curr_pos: list, dst_pos: list) -> list:
    xc, yc, zc = curr_pos[0], curr_pos[1], curr_pos[2]
    xd, yd, zd = dst_pos[0], dst_pos[1], dst_pos[2]
    rc = max(1e-6, (xc**2 + yc**2 + zc**2)**0.5)
    rd = max(1e-6, (xd**2 + yd**2 + zd**2)**0.5)
    
    lat_c = math.asin(max(-1.0, min(1.0, zc / rc)))
    lon_c = math.atan2(yc, xc)
    
    lat_d = math.asin(max(-1.0, min(1.0, zd / rd)))
    lon_d = math.atan2(yd, xd)
    
    d_lat = lat_d - lat_c
    d_lon = (lon_d - lon_c + math.pi) % (2 * math.pi) - math.pi
    
    return [d_lat / math.pi, d_lon / math.pi]

def convert_simulator_data_to_pyg(snap_dict: dict, routing_dict: dict, max_degree: int = 8, norm_radius: float = 7e6, normalize_scale: bool = False) -> Data:
    """
    Converts topology and routing JSON snapshot records into a PyTorch Geometric Data object
    compliant with the IPA per-hop feature formulation.
    """
    nodes_dict = snap_dict["nodes"]
    edges_list = snap_dict["edges"]
    local_records = routing_dict.get("local_hop_records", [])

    # Map string node IDs ("sat_0_0", "gs_1") to integer indices 0..N-1
    node_id_to_idx = {node_id: i for i, node_id in enumerate(nodes_dict.keys())}
    idx_to_node_id = {i: node_id for i, node_id in enumerate(nodes_dict.keys())}

    # Scale-invariant normalization parameters
    planes_list = [float(attrs["plane"]) for attrs in nodes_dict.values() if attrs.get("plane") is not None]
    sat_idxs_list = [float(attrs["sat_idx"]) for attrs in nodes_dict.values() if attrs.get("sat_idx") is not None]
    
    if normalize_scale:
        radii = [math.sqrt(attrs["pos"][0]**2 + attrs["pos"][1]**2 + attrs["pos"][2]**2) for attrs in nodes_dict.values() if "pos" in attrs]
        effective_radius = max(radii) if radii else norm_radius
        max_plane = max(24.0, max(planes_list)) if planes_list else 24.0
        max_sat_idx = max(40.0, max(sat_idxs_list)) if sat_idxs_list else 40.0
    else:
        effective_radius = norm_radius
        # Use the largest index as the divisor, but never divide by zero when
        # every node is in plane 0 / has sat_idx 0 (e.g. single-plane graphs).
        max_plane = max(planes_list) if planes_list else 1.0
        if max_plane <= 0.0:
            max_plane = 1.0
        max_sat_idx = max(sat_idxs_list) if sat_idxs_list else 1.0
        if max_sat_idx <= 0.0:
            max_sat_idx = 1.0

    # Construct Normalized Node Feature Matrix X [N, 6]
    node_features_map = {}
    features = []
    for node_id, attrs in nodes_dict.items():
        pos = [p / effective_radius for p in attrs["pos"]]  # Normalized XYZ (-1.0 to +1.0)
        is_sat = 1.0 if attrs["type"] == "satellite" else 0.0
        plane = (float(attrs["plane"]) / max_plane) if attrs.get("plane") is not None else -0.1
        sat_idx = (float(attrs["sat_idx"]) / max_sat_idx) if attrs.get("sat_idx") is not None else -0.1
        feat_vector = pos + [is_sat, plane, sat_idx]
        node_features_map[node_id] = feat_vector
        features.append(feat_vector)
        
    x = torch.tensor(features, dtype=torch.float32)

    # Build two graphs:
    #   - nx_full_graph: every physical port/link, including failed links. Used
    #     for port ordering, interface states, and target-port labels.
    #   - edge_index: active links only, used by the GNN message-passing backbone.
    failed_edges_set = set(frozenset(node_id_to_idx.get(n, n) for n in e) for e in snap_dict.get("failed_edges", []))
    nx_full_graph = nx.Graph()
    nx_full_graph.add_nodes_from(node_id_to_idx.values())
    coo_src, coo_dst = [], []

    for edge in edges_list:
        u = node_id_to_idx[edge["source"]]
        v = node_id_to_idx[edge["target"]]
        nx_full_graph.add_edge(u, v)
        if frozenset({u, v}) not in failed_edges_set:
            coo_src.extend([u, v])
            coo_dst.extend([v, u])

    edge_index = torch.tensor([coo_src, coo_dst], dtype=torch.long)

    # Process Hop-by-Hop LOCAL Rerouting Records for ML Training
    src_nodes, dst_nodes, target_ports = [], [], []
    student_features_list = []

    if local_records:
        for rec in local_records:
            if rec.get("action") == "DROP":
                continue

            curr_id = rec.get("curr_node", rec.get("current_node"))
            dst_id = rec.get("dst_node", rec.get("destination_node"))
            if curr_id not in node_id_to_idx or dst_id not in node_id_to_idx:
                continue

            s_idx = node_id_to_idx[curr_id]
            d_idx = node_id_to_idx[dst_id]

            # The solver records ports in lexicographic node-ID order. Rebuild
            # the port vector in that same canonical order so interface states,
            # ingress port, spatial features, and the target label stay aligned.
            raw_solver_nbrs = list(rec.get("neighbors", []))
            if not raw_solver_nbrs:
                raw_solver_nbrs = get_canonical_neighbors(nx_full_graph, s_idx, idx_to_node_id)
            # Interface states and raw port indices are recorded in the
            # solver's original order, so build the state map before sorting.
            if_states_by_node = dict(zip(raw_solver_nbrs, rec.get("interface_states", [])))
            solver_nbrs = sorted(raw_solver_nbrs, key=lambda nid: idx_to_node_id.get(nid, nid))
            canonical_nbrs = solver_nbrs[:max_degree]

            if_states = [int(if_states_by_node.get(nid, 0)) for nid in canonical_nbrs]
            if len(if_states) < max_degree:
                if_states = if_states + [0] * (max_degree - len(if_states))

            ingress_raw = int(rec.get("ingress_port", -1))
            ingress_node = raw_solver_nbrs[ingress_raw] if 0 <= ingress_raw < len(raw_solver_nbrs) else None
            ingress_port = canonical_nbrs.index(ingress_node) if ingress_node in canonical_nbrs else -1
            ingress_port_norm = float(ingress_port + 1) / float(max_degree + 1)

            # Resolve the target from the next-hop node rather than the raw port
            # index so the label survives the canonical reordering above.
            next_hop_node = rec.get("next_hop_node")
            raw_next_port = rec.get("next_port", max_degree)
            if next_hop_node is None and 0 <= raw_next_port < len(raw_solver_nbrs):
                next_hop_node = raw_solver_nbrs[raw_next_port]
            if next_hop_node not in canonical_nbrs:
                continue
            target_port = canonical_nbrs.index(next_hop_node)

            curr_feat = node_features_map[curr_id]
            dst_feat = node_features_map[dst_id]

            # Compute relative spatial displacement vector & distance
            rel_vec = [dst_feat[0] - curr_feat[0], dst_feat[1] - curr_feat[1], dst_feat[2] - curr_feat[2]]
            rel_dist = (rel_vec[0]**2 + rel_vec[1]**2 + rel_vec[2]**2) ** 0.5

            # Port geometry includes failed ports so indices match the canonical
            # interface vector and the evaluation-time port list.
            nbr_positions = [nodes_dict[nid]["pos"] for nid in canonical_nbrs]
            port_cosines = compute_port_directional_cosines(nodes_dict[curr_id]["pos"], nbr_positions, nodes_dict[dst_id]["pos"], max_degree=max_degree)
            port_progress = compute_port_distance_progress(nodes_dict[curr_id]["pos"], nbr_positions, nodes_dict[dst_id]["pos"], max_degree=max_degree)
            rel_plane = compute_rel_plane_dist(nodes_dict[curr_id], nodes_dict[dst_id], max_plane)

            # Combined per-hop Student input vector: 8 (interfaces) + 1 (ingress) + 6 (curr) + 6 (dst) + 3 (rel_vec) + 1 (rel_dist) + 8 (cosines) + 8 (progress) + 1 (rel_plane) = 42
            student_vec = if_states + [ingress_port_norm] + curr_feat + dst_feat + rel_vec + [rel_dist] + port_cosines + port_progress + [rel_plane]
            student_features_list.append(student_vec)

            src_nodes.append(s_idx)
            dst_nodes.append(d_idx)
            target_ports.append(target_port)
    else:
        # Fallback to nominal next_hop_tables if local_hop_records not present
        next_hop_tables = routing_dict.get("next_hop_tables", {})
        for src_id, table in next_hop_tables.items():
            if src_id not in node_id_to_idx:
                continue
            s_idx = node_id_to_idx[src_id]
            raw_nbrs = get_canonical_neighbors(nx_full_graph, s_idx, idx_to_node_id)
            nbrs_str_sorted = [idx_to_node_id[nbr] for nbr in raw_nbrs]
            nbr_map = {node_id_to_idx[nid]: p for p, nid in enumerate(nbrs_str_sorted[:max_degree])}

            if_states = [
                0 if frozenset({s_idx, nbr}) in failed_edges_set else 1
                for nbr in raw_nbrs[:max_degree]
            ]
            if len(if_states) < max_degree:
                if_states += [0] * (max_degree - len(if_states))
            nbr_positions = [nodes_dict[nid]["pos"] for nid in nbrs_str_sorted[:max_degree]]

            for dst_id, nxt_id in table.items():
                if dst_id not in node_id_to_idx or nxt_id not in node_id_to_idx:
                    continue
                d_idx = node_id_to_idx[dst_id]

                curr_feat = node_features_map[src_id]
                dst_feat = node_features_map[dst_id]

                rel_vec = [dst_feat[0] - curr_feat[0], dst_feat[1] - curr_feat[1], dst_feat[2] - curr_feat[2]]
                rel_dist = (rel_vec[0]**2 + rel_vec[1]**2 + rel_vec[2]**2) ** 0.5
                port_cosines = compute_port_directional_cosines(nodes_dict[src_id]["pos"], nbr_positions, nodes_dict[dst_id]["pos"], max_degree=max_degree)
                port_progress = compute_port_distance_progress(nodes_dict[src_id]["pos"], nbr_positions, nodes_dict[dst_id]["pos"], max_degree=max_degree)
                rel_plane = compute_rel_plane_dist(nodes_dict[src_id], nodes_dict[dst_id], max_plane)

                nxt_idx = node_id_to_idx.get(nxt_id)
                if nxt_idx is None or nxt_idx not in nbr_map:
                    continue

                student_vec = if_states + [0.0] + curr_feat + dst_feat + rel_vec + [rel_dist] + port_cosines + port_progress + [rel_plane]
                student_features_list.append(student_vec)
                src_nodes.append(s_idx)
                dst_nodes.append(d_idx)
                target_ports.append(nbr_map[nxt_idx])

    if not student_features_list:
        student_features_tensor = torch.zeros((0, 42), dtype=torch.float32)
        src_nodes_tensor = torch.zeros((0,), dtype=torch.long)
        dst_nodes_tensor = torch.zeros((0,), dtype=torch.long)
        target_ports_tensor = torch.zeros((0,), dtype=torch.long)
    else:
        student_features_tensor = torch.tensor(student_features_list, dtype=torch.float32)
        src_nodes_tensor = torch.tensor(src_nodes, dtype=torch.long)
        dst_nodes_tensor = torch.tensor(dst_nodes, dtype=torch.long)
        target_ports_tensor = torch.tensor(target_ports, dtype=torch.long)

    failed_edges_raw = snap_dict.get("failed_edges", [])
    failed_edges_indices = []
    for e in failed_edges_raw:
        if isinstance(e, (list, tuple, set, frozenset)) and len(e) == 2:
            u_raw, v_raw = list(e)
            u_idx = node_id_to_idx.get(u_raw, u_raw) if isinstance(u_raw, str) else u_raw
            v_idx = node_id_to_idx.get(v_raw, v_raw) if isinstance(v_raw, str) else v_raw
            failed_edges_indices.append([u_idx, v_idx])

    return Data(
        x=x,
        edge_index=edge_index,
        src_idx=src_nodes_tensor,
        dst_idx=dst_nodes_tensor,
        student_x=student_features_tensor,
        y=target_ports_tensor,
        timestep=snap_dict.get("timestep", 0.0),
        node_ids=list(node_id_to_idx.keys()),
        failed_edges=failed_edges_indices,
        effective_radius=float(effective_radius),
        max_plane=float(max_plane),
        max_sat_idx=float(max_sat_idx),
        normalize_scale=bool(normalize_scale)
    )

class SatelliteDataset(Dataset):
    def __init__(self, topo_path_or_dir, routing_path: str = None, verbose: bool = True, normalize_scale: bool = False, use_cache: bool = True):
        self.pyg_snapshots = []
        self.verbose = verbose
        self.normalize_scale = normalize_scale
        self.use_cache = use_cache
        
        entries = topo_path_or_dir if isinstance(topo_path_or_dir, (list, tuple)) else [topo_path_or_dir]
        for entry in entries:
            self._load_entry(entry, routing_path)

    def _load_entry(self, topo_path_or_dir: str, routing_path: str = None):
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
                
                if not topo_files and self.verbose:
                    print(f"Warning: No topology files found in directory '{topo_path_or_dir}'")
                
                valid_pairs = []
                for t_file in topo_files:
                    dir_name = os.path.dirname(t_file)
                    base_name = os.path.basename(t_file)
                    r_base_name = base_name.replace("topology", "routing")
                    r_file = os.path.join(dir_name, r_base_name)
                    if os.path.exists(r_file):
                        valid_pairs.append((t_file, r_file))
                    elif self.verbose:
                        print(f"Warning: Paired routing file '{r_file}' not found for '{t_file}'")

                # Check for existing binary PyG disk cache. The filename includes
                # CACHE_VERSION so caches produced by an older feature/label
                # layout are never silently reused.
                cache_name = f"pyg_cache_v{CACHE_VERSION}{'_norm' if self.normalize_scale else ''}.pt"
                cache_file = os.path.join(topo_path_or_dir, cache_name)
                
                if self.use_cache and os.path.exists(cache_file) and valid_pairs:
                    try:
                        latest_jsonl_time = max(max(os.path.getmtime(t), os.path.getmtime(r)) for t, r in valid_pairs)
                        if os.path.getmtime(cache_file) >= latest_jsonl_time:
                            cached = torch.load(cache_file, weights_only=False)
                            cached_data = []
                            if isinstance(cached, dict) and cached.get('version') == CACHE_VERSION:
                                cached_data = cached.get('snapshots', [])
                            if cached_data:
                                self.pyg_snapshots.extend(cached_data)
                                if self.verbose:
                                    print(f"Loaded {len(cached_data)} snapshot(s) from fast cache '{os.path.basename(cache_file)}' in '{os.path.basename(os.path.normpath(topo_path_or_dir))}'")
                                return
                    except Exception as e:
                        if self.verbose:
                            print(f"Notice: Cache invalid ({e}), reloading from JSONL...")

                start_idx = len(self.pyg_snapshots)
                pair_iter = tqdm(valid_pairs, desc=f"Loading {os.path.basename(os.path.normpath(topo_path_or_dir))}", unit="file") if (len(valid_pairs) > 1 and self.verbose) else valid_pairs
                for t_file, r_file in pair_iter:
                    self._load_file_pair(t_file, r_file)

                # Save parsed snapshots to binary cache for instant subsequent loads
                new_snaps = self.pyg_snapshots[start_idx:]
                if self.use_cache and new_snaps:
                    try:
                        torch.save({'version': CACHE_VERSION, 'snapshots': new_snaps}, cache_file)
                        if self.verbose:
                            print(f"Saved {len(new_snaps)} snapshot(s) to fast cache '{os.path.basename(cache_file)}'")
                    except Exception as e:
                        if self.verbose:
                            print(f"Notice: Could not write cache '{cache_file}': {e}")
            elif os.path.exists(topo_path_or_dir):
                dir_name = os.path.dirname(topo_path_or_dir)
                base_name = os.path.basename(topo_path_or_dir)
                if "routing" in base_name:
                    t_base_name = base_name.replace("routing", "topology")
                    t_file = os.path.join(dir_name, t_base_name)
                    r_file = topo_path_or_dir
                else:
                    t_file = topo_path_or_dir
                    r_base_name = base_name.replace("topology", "routing")
                    r_file = os.path.join(dir_name, r_base_name)

                if not os.path.exists(t_file):
                    raise FileNotFoundError(f"Paired topology file '{t_file}' not found for '{topo_path_or_dir}'")
                if not os.path.exists(r_file):
                    raise FileNotFoundError(f"Paired routing file '{r_file}' not found for '{topo_path_or_dir}'")

                self._load_file_pair(t_file, r_file)
            else:
                raise FileNotFoundError(f"Directory or file path '{topo_path_or_dir}' does not exist.")

    def _load_file_pair(self, topo_path: str, routing_path: str):
        with open(topo_path, "r") as f_top, open(routing_path, "r") as f_rout:
            lines_top = f_top.readlines()
            lines_rout = f_rout.readlines()
            total_lines = min(len(lines_top), len(lines_rout))
            
            iterator = zip(lines_top, lines_rout)
            if self.verbose:
                desc = f"Loading {os.path.basename(topo_path)}"
                iterator = tqdm(iterator, total=total_lines, desc=desc, unit="snap", leave=False)

            for line_top, line_rout in iterator:
                if line_top.strip() and line_rout.strip():
                    snap_dict = json.loads(line_top.strip())
                    rout_dict = json.loads(line_rout.strip())
                    data = convert_simulator_data_to_pyg(snap_dict, rout_dict, normalize_scale=self.normalize_scale)
                    if data.y.size(0) > 0:
                        self.pyg_snapshots.append(data)

    def __len__(self):
        return len(self.pyg_snapshots)

    def __getitem__(self, idx):
        return self.pyg_snapshots[idx]

def collate_snapshots(batch):
    return batch[0]  # Pass snapshots individually due to per-timestep graph evaluations
