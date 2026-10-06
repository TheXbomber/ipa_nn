import os
import sys
import math
import argparse
import time
import glob

def softmax_np(x):
    """Computes softmax over 1D numpy array handling -inf cleanly."""
    valid_mask = x > -1e8
    if not np.any(valid_mask):
        return np.zeros_like(x)
    shifted = x - np.max(x[valid_mask])
    exp_x = np.exp(shifted)
    exp_x[~valid_mask] = 0.0
    sum_exp = np.sum(exp_x)
    return exp_x / sum_exp if sum_exp > 0 else np.zeros_like(x)


class InteractiveRoutingSimulator:
    def __init__(self, dataset_dir, model_path=None, onnx_path=None, max_hops=100, max_degree=8, snap_idx=0, routing_mode="loose_pif", allow_gs_relays=True):
        self.dataset_dir = dataset_dir
        self.max_hops = max_hops
        self.max_degree = max_degree
        self.routing_mode = routing_mode
        self.allow_gs_relays = allow_gs_relays
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Resolve dataset path (single-file load mode for interactive simulator)
        is_dir_mode = os.path.isdir(dataset_dir)
        target_dataset_path = dataset_dir
        num_avail_files = 1

        if is_dir_mode:
            topo_patterns = [
                os.path.join(dataset_dir, "*topology*.jsonl"),
                os.path.join(dataset_dir, "topology_*.jsonl")
            ]
            topo_files = []
            for pattern in topo_patterns:
                topo_files.extend(glob.glob(pattern))
            topo_files = sorted(list(set(topo_files)))
            
            if topo_files:
                num_avail_files = len(topo_files)
                selected_idx = snap_idx if (isinstance(snap_idx, int) and 0 <= snap_idx < len(topo_files)) else 0
                target_dataset_path = topo_files[selected_idx]

        print(f"Loading dataset from {target_dataset_path}...")

        self.dataset = SatelliteDataset(target_dataset_path, verbose=True)
        if len(self.dataset) == 0:
            raise FileNotFoundError(f"No snapshot dataset files found in '{target_dataset_path}'. Generate dataset first.")

        if is_dir_mode and num_avail_files > 1:
            print(f"Fast-load: loaded '{os.path.basename(target_dataset_path)}' ({len(self.dataset)} snapshot(s) from {num_avail_files} available in '{dataset_dir}')")
        else:
            print(f"Loaded dataset file '{os.path.basename(target_dataset_path)}' ({len(self.dataset)} snapshot(s)).")
        self.dataset_name = os.path.basename(os.path.normpath(dataset_dir))
        self.model_name = os.path.basename(model_path) if model_path else (os.path.basename(onnx_path) if onnx_path else "Student MLP")

        # Load Model (PyTorch or ONNX)
        self.use_onnx = False
        self.pytorch_model = None
        self.onnx_session = None
        
        if onnx_path is None and model_path is None:
            raise ValueError("Must specify either --model-path (-m) or --onnx (-ox) for routing model inference.")

        if onnx_path is not None:
            if not os.path.exists(onnx_path):
                raise FileNotFoundError(f"Specified ONNX model file '{onnx_path}' not found.")
            if ORT_AVAILABLE:
                print(f"Initializing ONNX Runtime session for '{onnx_path}'...")
                self.onnx_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
                self.onnx_input_name = self.onnx_session.get_inputs()[0].name
                self.onnx_output_name = self.onnx_session.get_outputs()[0].name
                self.use_onnx = True
                print("ONNX Engine loaded successfully.")
            else:
                print("Warning: ONNX Runtime not installed. Falling back to PyTorch model.")

        self.is_gcn = False
        if not self.use_onnx:
            if model_path is None or not os.path.exists(model_path):
                raise FileNotFoundError(f"Model checkpoint '{model_path}' not found.")

            print(f"Loading PyTorch model from '{model_path}'...")
            state_dict = torch.load(model_path, map_location=self.device)
            self.is_gcn = ('conv1.lin.weight' in state_dict) or ('conv1.weight' in state_dict)
            if self.is_gcn:
                conv_weight = state_dict['conv1.lin.weight'] if 'conv1.lin.weight' in state_dict else state_dict['conv1.weight']
                in_features = conv_weight.shape[1]
                hidden_dim = conv_weight.shape[0]
                num_ports = state_dict['classifier.3.weight'].shape[0] if 'classifier.3.weight' in state_dict else 9
                print(f"Loaded PyTorch Teacher GCN Checkpoint (auto-detected in_features={in_features}, hidden_dim={hidden_dim}, num_ports={num_ports}).")
                self.pytorch_model = GCNRouter(in_features=in_features, hidden_dim=hidden_dim, num_ports=num_ports).to(self.device)
            else:
                hidden_dim = state_dict["fc1.weight"].shape[0] if "fc1.weight" in state_dict else 64
                in_features = state_dict["fc1.weight"].shape[1] if "fc1.weight" in state_dict else 33
                num_ports = state_dict["fc3.weight"].shape[0] if "fc3.weight" in state_dict else 9
                print(f"Loaded PyTorch Student MLP Checkpoint (auto-detected in_features={in_features}, hidden_dim={hidden_dim}, num_ports={num_ports}).")
                self.pytorch_model = MLPRouter(in_features=in_features, hidden_dim=hidden_dim, num_ports=num_ports).to(self.device)

            self.pytorch_model.load_state_dict(state_dict)
            self.pytorch_model.eval()

        # Stuff to initialize CUDA/PyTorch graph allocator context
        if self.use_onnx and self.onnx_session is not None:
            in_dim = self.onnx_session.get_inputs()[0].shape[1] if isinstance(self.onnx_session.get_inputs()[0].shape[1], int) else 33
            dummy_in = np.zeros((1, in_dim), dtype=np.float32)
            self.onnx_session.run([self.onnx_output_name], {self.onnx_input_name: dummy_in})
        elif self.pytorch_model is not None:
            if self.is_gcn:
                sample_snap = self.dataset[0]
                dummy_src = torch.tensor([0], device=self.device)
                dummy_dst = torch.tensor([1], device=self.device)
                with torch.no_grad():
                    _ = self.pytorch_model(sample_snap.x.to(self.device), sample_snap.edge_index.to(self.device), dummy_src, dummy_dst)[0].cpu().numpy()
            else:
                fc1_module = getattr(self.pytorch_model, 'fc1', None)
                in_feat = getattr(fc1_module, 'in_features', 33) if fc1_module is not None else 33
                dummy_in = torch.zeros((1, in_feat), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    _ = self.pytorch_model(dummy_in)[0].cpu().numpy()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

    def _build_match_action_table(self, full_graph, num_nodes, id_to_idx, idx_to_id, coords_m=None, snap_data=None):
        """Builds static Dijkstra Match-Action Routing Tables for all satellite nodes targeting Ground Station destinations."""
        g = nx.Graph()
        g.add_nodes_from(range(num_nodes))
        for u, v, d in full_graph.edges(data=True):
            g.add_edge(u, v, weight=d.get('weight', 1.0))
        # Subgraph excluding all Ground Stations (ISL mesh only)
        g_sat_only = full_graph.copy()
        gs_nodes = []
        for n in list(full_graph.nodes()):
            is_n_gs = (snap_data is not None and hasattr(snap_data, "x") and snap_data.x[n, 3].item() == 0.0) or (not idx_to_id[n].startswith("sat_")) or (full_graph.nodes[n].get('type') == 'ground_station')
            if is_n_gs:
                gs_nodes.append(n)
                if n in g_sat_only:
                    g_sat_only.remove_node(n)

        # Pre-sort neighbor lists for every node
        neighbors_map = {}
        for node in range(num_nodes):
            raw_nbrs = list(full_graph.neighbors(node))
            if node in gs_nodes:
                if coords_m is not None:
                    curr_pos = coords_m[node][:3]
                    def gs_dist(nbr_idx):
                        n_pos = coords_m[nbr_idx][:3]
                        return float(torch.norm(n_pos - curr_pos).item())
                    raw_nbrs.sort(key=gs_dist)
                else:
                    raw_nbrs.sort(key=lambda nbr: idx_to_id[nbr])
            else:
                raw_nbrs.sort(key=lambda nbr: idx_to_id[nbr])
            neighbors_map[node] = raw_nbrs

        # Compute all-pairs ISL shortest paths once on g_sat_only
        sat_paths = {}
        for sat_node in g_sat_only.nodes():
            try:
                sat_paths[sat_node] = nx.single_source_dijkstra(g_sat_only, sat_node, weight='weight')
            except Exception:
                pass

        table = {gs: {} for gs in gs_nodes}
        for gs_dst in gs_nodes:
            # Satellite neighbors overhead destination GS
            gs_dst_sat_nbrs = [(nbr, full_graph[gs_dst][nbr].get('weight', 1.0)) for nbr in full_graph.neighbors(gs_dst) if nbr in g_sat_only]
            if not gs_dst_sat_nbrs:
                continue

            # A. Populate Satellite Nodes
            for sat_src in g_sat_only.nodes():
                if sat_src not in sat_paths:
                    table[gs_dst][sat_src] = self.max_degree
                    continue
                
                # Direct link if sat_src is directly overhead destination GS
                if full_graph.has_edge(sat_src, gs_dst):
                    nbrs = neighbors_map[sat_src]
                    if gs_dst in nbrs[:self.max_degree]:
                        table[gs_dst][sat_src] = nbrs.index(gs_dst)
                        continue

                distances, paths = sat_paths[sat_src]
                best_d = float('inf')
                best_p = None
                for sat_nbr, w in gs_dst_sat_nbrs:
                    if sat_nbr in distances:
                        tot = distances[sat_nbr] + w
                        if tot < best_d:
                            best_d = tot
                            best_p = paths[sat_nbr]

                if best_p is not None and len(best_p) > 1:
                    next_sat = best_p[1]
                    nbrs = neighbors_map[sat_src]
                    if next_sat in nbrs[:self.max_degree]:
                        table[gs_dst][sat_src] = nbrs.index(next_sat)
                    else:
                        table[gs_dst][sat_src] = self.max_degree
                else:
                    table[gs_dst][sat_src] = self.max_degree

            # B. Populate Ingress Ground Stations (e.g. London -> Sydney)
            for gs_src in gs_nodes:
                if gs_src == gs_dst:
                    continue
                
                gs_src_nbrs = [(nbr, full_graph[gs_src][nbr].get('weight', 1.0)) for nbr in full_graph.neighbors(gs_src) if nbr in g_sat_only]
                best_d = float('inf')
                best_uplink_sat = None
                
                for u_sat, w_up in gs_src_nbrs:
                    if u_sat in sat_paths:
                        distances, _ = sat_paths[u_sat]
                        for d_sat, w_down in gs_dst_sat_nbrs:
                            if d_sat in distances:
                                tot = w_up + distances[d_sat] + w_down
                                if tot < best_d:
                                    best_d = tot
                                    best_uplink_sat = u_sat
                
                if best_uplink_sat is not None:
                    nbrs = neighbors_map[gs_src]
                    if best_uplink_sat in nbrs[:self.max_degree]:
                        table[gs_dst][gs_src] = nbrs.index(best_uplink_sat)
                    else:
                        table[gs_dst][gs_src] = self.max_degree

        return table

    def _print_routing_table(self, curr, num_nodes, match_action_table, idx_to_id, neighbors, if_states, dst_idx):
        """Prints formatted Match-Action routing table for the current satellite node."""
        curr_id = idx_to_id[curr]
        print("\n" + "=" * 85)
        print(f" MATCH-ACTION ROUTING TABLE FOR NODE: \033[1;36m{curr_id}\033[0m (idx: {curr})")
        print("=" * 85)
        print(f"{'Destination':<18} {'Type':<15} {'Egress Port':<13} {'Next Hop Node':<16} {'Link Status'}")
        print("-" * 85)

        entries = []
        for d in range(num_nodes):
            if d == curr:
                continue
            d_id = idx_to_id[d]
            is_gs = not d_id.startswith("sat_")
            is_active_target = (d == dst_idx)
            
            # Show only Ground Stations (and active target if non-GS)
            if not is_gs and not is_active_target:
                continue

            node_type = "GroundStation" if is_gs else "Satellite"
            
            t_port = match_action_table.get(d, {}).get(curr, self.max_degree)
            if t_port < len(neighbors):
                next_hop = idx_to_id[neighbors[t_port]]
                port_str = f"Port {t_port}"
                st_str = "\033[1;32mUP\033[0m" if (t_port < len(if_states) and if_states[t_port] == 1) else "\033[1;31mDOWN\033[0m"
            elif t_port == self.max_degree:
                next_hop = "EXPLICIT DROP"
                port_str = "Port 8 (Drop)"
                st_str = "N/A"
            else:
                next_hop = "NO ROUTE"
                port_str = "N/A"
                st_str = "N/A"

            entries.append((is_gs, is_active_target, d_id, d, node_type, port_str, next_hop, st_str))

        # Sort entries: Active Target first, then GroundStations
        entries.sort(key=lambda x: (not x[1], not x[0], x[2]))

        for is_gs, is_target, d_id, d_idx, n_type, port_str, next_hop, st_str in entries:
            target_flag = " \033[1;33m<-- ACTIVE TARGET\033[0m" if is_target else ""
            dest_formatted = f"\033[1;33m{d_id:<18}\033[0m" if is_target else f"{d_id:<18}"
            print(f"{dest_formatted} {n_type:<15} {port_str:<13} {next_hop:<16} {st_str}{target_flag}")
        
        print("-" * 85)
        print(f"Displaying {len(entries)} Ground Station destination entry/entries (out of {num_nodes-1} total network nodes).")
        print("=" * 85)
        input("\nPress Enter to return to simulator step-through...")

    def run_interactive_session(self, snap_idx=0, src=None, dst=None, auto_play=False, delay=0.5, export_html=None):
        """Runs the interactive hop-by-hop simulator loop for a selected route."""
        snap_data = self.dataset[snap_idx]
        num_nodes = snap_data.x.size(0)
        node_ids = getattr(snap_data, 'node_ids', [f"node_{i}" for i in range(num_nodes)])
        id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        idx_to_id = {i: nid for i, nid in enumerate(node_ids)}

        # Track Dynamic Failures
        failed_edges_snap = getattr(snap_data, 'failed_edges', [])
        failed_set = set(frozenset(e) for e in failed_edges_snap)

        # Build full topology graph (including failed links)
        full_topo_graph = nx.Graph()
        full_topo_graph.add_nodes_from(range(num_nodes))
        coords_m = snap_data.x[:, :3] * 7e6  # Denormalize XYZ coordinates to meters

        for u, v in snap_data.edge_index.t().tolist():
            pu, pv = coords_m[u], coords_m[v]
            dist_m = float(torch.norm(pu - pv).item())
            full_topo_graph.add_edge(u, v, weight=dist_m)

        for edge_pair in failed_set:
            u, v = list(edge_pair)
            if 0 <= u < num_nodes and 0 <= v < num_nodes:
                pu, pv = coords_m[u], coords_m[v]
                dist_m = float(torch.norm(pu - pv).item())
                full_topo_graph.add_edge(u, v, weight=dist_m)

        def get_active_graph():
            active_g = full_topo_graph.copy()
            for edge_pair in failed_set:
                u, v = list(edge_pair)
                if active_g.has_edge(u, v):
                    active_g.remove_edge(u, v)
            if not self.allow_gs_relays:
                for g_idx in gs_indices:
                    if g_idx != src_idx and g_idx != dst_idx:
                        if active_g.has_node(g_idx):
                            active_g.remove_node(g_idx)
            return active_g

        # Identify Ground Station Nodes (type == ground_station and is_sat == 0.0 or ID starts with 'gs_')
        gs_indices = [i for i, nid in enumerate(node_ids) if nid.startswith("gs_") or (hasattr(snap_data, "x") and snap_data.x[i, 3].item() == 0.0)]
        gs_connected = [g_idx for g_idx in gs_indices if len(list(full_topo_graph.neighbors(g_idx))) > 0]

        # Handle Source & Destination Selection (Prioritize Connected Ground Stations)
        if src is None:
            if gs_connected:
                src = gs_connected[0]
            elif gs_indices:
                src = gs_indices[0]
            else:
                src_list = getattr(snap_data, 'src_idx', torch.tensor([])).tolist()
                src = src_list[0] if len(src_list) > 0 else 0

        if dst is None:
            if len(gs_connected) > 1:
                dst = gs_connected[-1]
            elif len(gs_indices) > 1:
                dst = gs_indices[-1]
            else:
                dst_list = getattr(snap_data, 'dst_idx', torch.tensor([])).tolist()
                dst = dst_list[0] if len(dst_list) > 0 else num_nodes - 1

        src_idx = id_to_idx.get(src, src if isinstance(src, int) else 0)
        dst_idx = id_to_idx.get(dst, dst if isinstance(dst, int) else num_nodes - 1)

        match_action_table = self._build_match_action_table(full_topo_graph, num_nodes, id_to_idx, idx_to_id, coords_m=coords_m, snap_data=snap_data)
        sticky_model_active = False
        current_mode = self.routing_mode

        curr = src_idx
        visited = [curr]
        model_used_nodes = set()
        ingress_node = None
        ttl_remaining = self.max_hops
        hop_count = 0
        current_auto = auto_play
        total_inf_time_us = 0.0
        inf_hops_count = 0

        print("\n" + "="*75)
        print("          IPA INTERACTIVE HOP-BY-HOP ROUTING SIMULATOR")
        print("="*75)
        print(f"Snapshot Index: {snap_idx} | Total Satellites: {num_nodes} | Mode: {current_mode}")
        print(f"Source Node:      {idx_to_id[src_idx]} (idx: {src_idx})")
        print(f"Destination Node: {idx_to_id[dst_idx]} (idx: {dst_idx})")
        try:
            active_g = get_active_graph()
            opt_path = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
            opt_dist_km = sum(active_g[u][v]['weight'] for u, v in zip(opt_path[:-1], opt_path[1:])) / 1000.0
            opt_latency_ms = (opt_dist_km * 1000.0 / 299792458.0) * 1000.0
            print(f"Theoretical Optimal Path (Min Distance): {len(opt_path)-1} hops ({opt_dist_km:.1f} km, {opt_latency_ms:.2f} ms latency)")
            print(f"  Path: {' -> '.join([idx_to_id[n] for n in opt_path])}")
        except Exception:
            print("Theoretical Optimal Path: N/A (Graph Disconnected)")
        print("="*75 + "\n")

        while True:
            # Check Destination Arrival
            if curr == dst_idx:
                avg_inf_us = total_inf_time_us / max(1, inf_hops_count)
                avg_inf_ms = avg_inf_us / 1000.0
                
                sim_dist_m = sum(full_topo_graph[u][v]['weight'] for u, v in zip(visited[:-1], visited[1:])) if len(visited) > 1 else 0.0
                sim_dist_km = sim_dist_m / 1000.0
                sim_latency_ms = (sim_dist_m / 299792458.0) * 1000.0

                print("\n" + "*"*75)
                print(f"🎉 SUCCESS! Destination '{idx_to_id[dst_idx]}' reached in {hop_count} hops.")
                print(f"    Total Path Distance:  {sim_dist_km:.1f} km ({sim_latency_ms:.2f} ms propagation delay)")
                print(f"    Avg Inference Speed:  {avg_inf_us:.2f} μs per hop ({avg_inf_ms:.3f} ms)")
                try:
                    active_g = get_active_graph()
                    opt_p = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
                    opt_len = len(opt_p) - 1
                    opt_dist_m = sum(active_g[u][v]['weight'] for u, v in zip(opt_p[:-1], opt_p[1:]))
                    opt_dist_km = opt_dist_m / 1000.0
                    opt_latency_ms = (opt_dist_m / 299792458.0) * 1000.0
                    hop_stretch = float(hop_count) / float(opt_len) if opt_len > 0 else 1.0
                    dist_stretch = sim_dist_m / opt_dist_m if opt_dist_m > 0 else 1.0

                    print(f"    Optimal Shortest Path:{opt_len} hops ({opt_dist_km:.1f} km, {opt_latency_ms:.2f} ms)")
                    print(f"    Hop Count Stretch:    {hop_stretch:.3f}x ({hop_count}/{opt_len} hops)")
                    print(f"    Path Distance Stretch:{dist_stretch:.3f}x ({sim_dist_km:.1f} km / {opt_dist_km:.1f} km)")
                except Exception:
                    pass
                print("*"*75 + "\n")

                if export_html:
                    try:
                        active_g = get_active_graph()
                        opt_p = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
                    except Exception:
                        opt_p = []
                    export_route_html(snap_data, visited, opt_p, idx_to_id, export_html, model_name=self.model_name, dataset_name=self.dataset_name, snap_idx=snap_idx, failed_edges=failed_set, routing_mode=current_mode, model_used_nodes=model_used_nodes)
                break

            # Determine Neighbors from full topology
            raw_nbrs = list(full_topo_graph.neighbors(curr))
            is_curr_gs = idx_to_id[curr].startswith("gs_") or (hasattr(snap_data, "x") and snap_data.x[curr, 3].item() == 0.0)
            if is_curr_gs:
                curr_pos = coords_m[curr][:3]
                def gs_dist(nbr_idx):
                    n_pos = coords_m[nbr_idx][:3]
                    return float(torch.norm(n_pos - curr_pos).item())
                raw_nbrs.sort(key=gs_dist)
            else:
                raw_nbrs.sort(key=lambda nbr: idx_to_id[nbr])
            neighbors = raw_nbrs

            # Extract Interface States
            if_states = []
            for nbr in neighbors[:self.max_degree]:
                if frozenset({curr, nbr}) in failed_set:
                    if_states.append(0)  # Broken link
                else:
                    if_states.append(1)  # Active link
            if len(if_states) < self.max_degree:
                if_states += [0] * (self.max_degree - len(if_states))

            # Compute Ingress Port and Normalized Features
            ingress_port = neighbors.index(ingress_node) if (ingress_node is not None and ingress_node in neighbors) else -1
            ingress_norm = float(ingress_port + 1) / float(self.max_degree + 1)

            curr_feat = snap_data.x[curr].tolist()
            dst_feat = snap_data.x[dst_idx].tolist()

            # Compute relative spatial displacement vector, distance, & geodesic deltas
            rel_vec = [dst_feat[0] - curr_feat[0], dst_feat[1] - curr_feat[1], dst_feat[2] - curr_feat[2]]
            rel_dist = (rel_vec[0]**2 + rel_vec[1]**2 + rel_vec[2]**2) ** 0.5

            feat_vector_list = if_states + [ingress_norm] + curr_feat + dst_feat
            fc1_mod = getattr(self.pytorch_model, 'fc1', None)
            in_feat = getattr(fc1_mod, 'in_features', 33) if fc1_mod is not None else 33
            if in_feat >= 25:
                feat_vector_list += rel_vec + [rel_dist]
            if in_feat >= 33:
                curr_pos_m = [curr_feat[0] * 7e6, curr_feat[1] * 7e6, curr_feat[2] * 7e6]
                dst_pos_m = [dst_feat[0] * 7e6, dst_feat[1] * 7e6, dst_feat[2] * 7e6]
                nbr_positions_m = [[snap_data.x[nbr, 0].item() * 7e6, snap_data.x[nbr, 1].item() * 7e6, snap_data.x[nbr, 2].item() * 7e6] for nbr in neighbors[:self.max_degree]]
                
                dx, dy, dz = dst_pos_m[0] - curr_pos_m[0], dst_pos_m[1] - curr_pos_m[1], dst_pos_m[2] - curr_pos_m[2]
                d_norm = (dx**2 + dy**2 + dz**2)**0.5 + 1e-6
                ux_d, uy_d, uz_d = dx / d_norm, dy / d_norm, dz / d_norm
                
                cosines = []
                for p in range(self.max_degree):
                    if p < len(nbr_positions_m):
                        xn, yn, zn = nbr_positions_m[p][0], nbr_positions_m[p][1], nbr_positions_m[p][2]
                        vx, vy, vz = xn - curr_pos_m[0], yn - curr_pos_m[1], zn - curr_pos_m[2]
                        v_norm = (vx**2 + vy**2 + vz**2)**0.5 + 1e-6
                        cosines.append(float((vx * ux_d + vy * uy_d + vz * uz_d) / v_norm))
                    else:
                        cosines.append(-1.0)
                feat_vector_list += cosines
            if in_feat >= 42:
                d_curr = ((dst_pos_m[0] - curr_pos_m[0])**2 + (dst_pos_m[1] - curr_pos_m[1])**2 + (dst_pos_m[2] - curr_pos_m[2])**2)**0.5 + 1e-6
                progress = []
                for p in range(self.max_degree):
                    if p < len(nbr_positions_m):
                        xn, yn, zn = nbr_positions_m[p][0], nbr_positions_m[p][1], nbr_positions_m[p][2]
                        d_nbr = ((dst_pos_m[0] - xn)**2 + (dst_pos_m[1] - yn)**2 + (dst_pos_m[2] - zn)**2)**0.5
                        progress.append(float((d_curr - d_nbr) / d_curr))
                    else:
                        progress.append(0.0)
                feat_vector_list += progress

                p_curr = curr_feat[4] if len(curr_feat) > 4 else -0.1
                p_dst = dst_feat[4] if len(dst_feat) > 4 else -0.1
                rel_plane = abs(p_dst - p_curr) if (p_curr >= 0.0 and p_dst >= 0.0) else 0.0
                feat_vector_list.append(float(rel_plane))

            inp_tensor = torch.tensor(feat_vector_list, dtype=torch.float32).unsqueeze(0)

            # Model Inference & Latency Measurement
            if not self.use_onnx and self.device.type == 'cuda':
                torch.cuda.synchronize()
            t_inf_start = time.perf_counter()
            if self.use_onnx:
                inputs_np = inp_tensor.numpy().astype(np.float32)
                raw_logits = self.onnx_session.run([self.onnx_output_name], {self.onnx_input_name: inputs_np})[0][0]
            elif self.is_gcn:
                curr_t = torch.tensor([curr], dtype=torch.long, device=self.device)
                dst_t = torch.tensor([dst_idx], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    raw_logits = self.pytorch_model(snap_data.x.to(self.device), snap_data.edge_index.to(self.device), curr_t, dst_t)[0].cpu().numpy()
            else:
                with torch.no_grad():
                    raw_logits = self.pytorch_model(inp_tensor.to(self.device))[0].cpu().numpy()
            if not self.use_onnx and self.device.type == 'cuda':
                torch.cuda.synchronize()
            t_inf_end = time.perf_counter()

            # Apply Data Plane Masking
            masked_logits = raw_logits.copy()
            mask_reasons = [""] * 9

            # Mask Ingress Port (Split-Horizon)
            if ingress_port >= 0 and ingress_port < self.max_degree:
                masked_logits[ingress_port] = -float('inf')
                mask_reasons[ingress_port] = "[MASKED: INGRESS SPLIT-HORIZON]"

            # Apply Soft Logit Penalty for Visited Nodes (Full path visit-count decay)
            for idx_nbr, nbr in enumerate(neighbors[:self.max_degree]):
                if nbr in visited and idx_nbr != ingress_port:
                    v_count = visited.count(nbr)
                    masked_logits[idx_nbr] -= 10.0 * v_count
                    mask_reasons[idx_nbr] = f"[SOFT DECAY: VISITED ({v_count}x)]"

            # Mask Intermediate Ground Stations (if allow_gs_relays is False)
            if not self.allow_gs_relays:
                for idx_nbr, nbr in enumerate(neighbors[:self.max_degree]):
                    is_nbr_gs = (snap_data.x[nbr, 3].item() == 0.0) or idx_to_id[nbr].startswith("gs_")
                    if is_nbr_gs and nbr != dst_idx:
                        masked_logits[idx_nbr] = -float('inf')
                        mask_reasons[idx_nbr] = "[MASKED: INTERMEDIATE GROUND STATION]"

            # Mark Link Failures & Mask Logits for DOWN links
            for idx_nbr, st in enumerate(if_states[:self.max_degree]):
                if st == 0:
                    masked_logits[idx_nbr] = -float('inf')
                    mask_reasons[idx_nbr] = "[LINK DOWN]"

            # Compute Softmax Probabilities on Masked Logits
            probabilities = softmax_np(masked_logits) * 100.0

            # Rank Ports for Model Action Selection
            sorted_candidate_ports = np.argsort(-masked_logits)
            top1_raw = int(np.argmax(raw_logits))

            table_port = match_action_table.get(dst_idx, {}).get(curr, self.max_degree)

            is_table_port_disallowed = False
            if not self.allow_gs_relays and table_port < len(neighbors):
                tbl_nbr = neighbors[table_port]
                is_tbl_gs = (snap_data.x[tbl_nbr, 3].item() == 0.0) or idx_to_id[tbl_nbr].startswith("gs_")
                if is_tbl_gs and tbl_nbr != dst_idx:
                    is_table_port_disallowed = True

            # Mode-aware port selection logic
            use_model = False
            if current_mode in ["full_ipa", "always_model"]:
                use_model = True
            elif current_mode in ["strict_pif", "sticky_model"] and sticky_model_active:
                use_model = True
            else:
                if table_port >= self.max_degree or table_port >= len(if_states) or if_states[table_port] == 0 or table_port == ingress_port or is_table_port_disallowed:
                    use_model = True
                    if current_mode in ["strict_pif", "sticky_model"]:
                        sticky_model_active = True

            hop_inf_us = (t_inf_end - t_inf_start) * 1e6

            if use_model:
                if curr != dst_idx:
                    model_used_nodes.add(curr)
                port_selected = self.max_degree
                selection_type = "EXPLICIT DROP"
                for p in sorted_candidate_ports:
                    if p < len(neighbors) and p < len(if_states) and if_states[p] == 1 and masked_logits[p] > -1e8:
                        port_selected = p
                        if current_mode in ["strict_pif", "sticky_model"] and sticky_model_active:
                            selection_type = "STRICT PIF ROUTE"
                        elif current_mode not in ["full_ipa", "always_model"]:
                            selection_type = "TABLE LINK FAILURE -> FALLBACK TO MODEL"
                        else:
                            selection_type = "PRIMARY TOP-1 ROUTE" if p == top1_raw else "RANK-BASED ACTIVE FALLBACK"
                        break
                total_inf_time_us += hop_inf_us
                inf_hops_count += 1
            else:
                port_selected = table_port
                selection_type = "MATCH-ACTION TABLE ROUTE"
                hop_inf_us = 0.0

            # Print Hop Dashboard Panel
            self._render_dashboard(
                hop_count=hop_count,
                ttl_remaining=ttl_remaining,
                curr_node_id=idx_to_id[curr],
                curr_idx=curr,
                dst_node_id=idx_to_id[dst_idx],
                dst_idx=dst_idx,
                visited_history=[idx_to_id[n] for n in visited],
                neighbors=neighbors,
                idx_to_id=idx_to_id,
                if_states=if_states,
                raw_logits=raw_logits,
                masked_logits=masked_logits,
                probabilities=probabilities,
                mask_reasons=mask_reasons,
                port_selected=port_selected,
                selection_type=selection_type,
                max_degree=self.max_degree,
                hop_inf_us=hop_inf_us,
                routing_mode=current_mode,
                sticky_model_active=sticky_model_active,
                table_port=table_port
            )

            # Check Termination Conditions (Packet Drop, TTL Exceeded, or Loop Detected)
            if port_selected == self.max_degree or ttl_remaining <= 0 or (len(visited) > 1 and visited.count(neighbors[port_selected] if port_selected < len(neighbors) else -1) >= 2):
                if port_selected == self.max_degree:
                    print("\n" + "!"*75)
                    print(f"🛑 PACKET DROPPED at Hop {hop_count} on Node '{idx_to_id[curr]}'. No viable forwarding port available.")
                    print("!"*75 + "\n")
                elif ttl_remaining <= 0:
                    print("\n" + "!"*75)
                    print(f"⏱️ TTL EXCEEDED (Max Hops {self.max_hops} reached). Packet dropped.")
                    print("!"*75 + "\n")
                else:
                    print("\n" + "!"*75)
                    print(f"🔄 ROUTING LOOP DETECTED! Next node was visited multiple times.")
                    print("!"*75 + "\n")

                if export_html:
                    try:
                        active_g = get_active_graph()
                        opt_p = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
                    except Exception:
                        opt_p = []
                    export_route_html(snap_data, visited, opt_p, idx_to_id, export_html, model_name=self.model_name, dataset_name=self.dataset_name, snap_idx=snap_idx, failed_edges=failed_set, routing_mode=current_mode, model_used_nodes=model_used_nodes)
                break

            next_node = neighbors[port_selected]

            # Handle Controls / User Prompts
            if current_auto:
                time.sleep(delay)
                user_cmd = ""
            else:
                prompt_msg = "\n[Commands: Enter (step) | a (auto) | t (routing table) | f (fail port) | m (change mode) | v (input vector) | r (reset) | q (quit)] > "
                user_cmd = input(prompt_msg).strip().lower()

            if user_cmd == 'q' or user_cmd == 'quit':
                print("Exiting interactive simulator.")
                if export_html:
                    try:
                        active_g = get_active_graph()
                        opt_p = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
                    except Exception:
                        opt_p = []
                    export_route_html(snap_data, visited, opt_p, idx_to_id, export_html, model_name=self.model_name, dataset_name=self.dataset_name, snap_idx=snap_idx, failed_edges=failed_set, routing_mode=current_mode, model_used_nodes=model_used_nodes)
                break
            elif user_cmd == 'a' or user_cmd == 'auto':
                current_auto = True
            elif user_cmd == 't' or user_cmd == 'table':
                self._print_routing_table(curr, num_nodes, match_action_table, idx_to_id, neighbors, if_states, dst_idx)
                continue
            elif user_cmd == 'v' or user_cmd == 'vector':
                print("\nRaw 22-Element Input Feature Vector:")
                print(np.array(feat_vector_list).round(4))
                input("\nPress Enter to continue...")
                continue
            elif user_cmd == 'm' or user_cmd == 'mode':
                print(f"\nCurrent Routing Mode: {current_mode} (strict active: {sticky_model_active})")
                print("  1: loose_pif (Table-first forwarding; fallback to NN model on link failure, return to table when UP)")
                print("  2: strict_pif (Table-first forwarding; fallback to NN model on link failure and STAY on NN model)")
                print("  3: full_ipa (Always use NN model inference for all hops)")
                mode_choice = input("Select mode (1/2/3): ").strip()
                if mode_choice == '1':
                    current_mode = "loose_pif"
                    sticky_model_active = False
                    print("-> Switched to mode: loose_pif")
                elif mode_choice == '2':
                    current_mode = "strict_pif"
                    sticky_model_active = False
                    print("-> Switched to mode: strict_pif")
                elif mode_choice == '3':
                    current_mode = "full_ipa"
                    sticky_model_active = False
                    print("-> Switched to mode: full_ipa")
                continue
            elif user_cmd == 'r' or user_cmd == 'reset':
                curr = src_idx
                visited = [curr]
                ingress_node = None
                ttl_remaining = self.max_hops
                hop_count = 0
                current_auto = False
                sticky_model_active = False
                print(f"\nReset packet walk to source '{idx_to_id[src_idx]}'.")
                continue
            elif user_cmd == 'f' or user_cmd == 'fail':
                port_str = input(f"Enter interface port to toggle failure (0..{len(neighbors)-1}): ").strip()
                if port_str.isdigit():
                    p_idx = int(port_str)
                    if 0 <= p_idx < len(neighbors):
                        target_nbr = neighbors[p_idx]
                        edge_pair = frozenset({curr, target_nbr})
                        if edge_pair in failed_set:
                            failed_set.remove(edge_pair)
                            print(f"-> Repaired link between '{idx_to_id[curr]}' and '{idx_to_id[target_nbr]}'.")
                        else:
                            failed_set.add(edge_pair)
                            print(f"-> INJECTED LINK FAILURE between '{idx_to_id[curr]}' and '{idx_to_id[target_nbr]}'!")
                        continue

            # Advance to Next Hop
            ingress_node = curr
            curr = next_node
            visited.append(curr)
            ttl_remaining -= 1
            hop_count += 1

    def _render_dashboard(self, hop_count, ttl_remaining, curr_node_id, curr_idx, dst_node_id, dst_idx,
                          visited_history, neighbors, idx_to_id, if_states, raw_logits, masked_logits,
                          probabilities, mask_reasons, port_selected, selection_type, max_degree, hop_inf_us=0.0,
                          routing_mode="loose_pif", sticky_model_active=False, table_port=None):
        """Renders formatted ASCII dashboard panel for the current hop."""
        inf_ms = hop_inf_us / 1000.0
        mode_str = f"{routing_mode} (strict active)" if (routing_mode in ["strict_pif", "sticky_model"] and sticky_model_active) else routing_mode
        
        tbl_info = "N/A"
        if table_port is not None:
            if table_port < len(neighbors):
                nbr_name = idx_to_id[neighbors[table_port]]
                st = "\033[1;32mUP\033[1;34m" if (table_port < len(if_states) and if_states[table_port] == 1) else "\033[1;31mDOWN\033[1;34m"
                tbl_info = f"Port {table_port} ({nbr_name}) [{st}]"
            elif table_port == max_degree:
                tbl_info = "Port 8 (EXPLICIT DROP)"

        print("-" * 75)
        print(f"HOP {hop_count:02d} | Current Node: \033[1;36m{curr_node_id}\033[0m (idx: {curr_idx}) -> Target: \033[1;33m{dst_node_id}\033[0m (idx: {dst_idx})")
        print(f"Mode: \033[1;34m{mode_str}\033[0m | Table Route Target: \033[1;34m{tbl_info}\033[0m")
        print(f"TTL Remaining: {ttl_remaining}/{self.max_hops} | Latency: \033[1;35m{hop_inf_us:.2f} μs\033[0m ({inf_ms:.3f} ms)")
        print(f"Visited Path:  {' -> '.join(visited_history)}")
        print("-" * 75)
        print(f"{'Port':<6} {'Neighbor Node':<14} {'Link Status':<12} {'Raw Logit':<11} {'Masked Prob':<12} {'Action Status'}")
        print("-" * 75)

        for p in range(max_degree):
            if p < len(neighbors):
                nbr_id = idx_to_id[neighbors[p]]
                st_str = "\033[1;32mUP\033[0m" if (p < len(if_states) and if_states[p] == 1) else "\033[1;31mDOWN\033[0m"
                raw_l = f"{raw_logits[p]:+.3f}"
                prob_s = f"{probabilities[p]:5.1f}%"
                
                status_tag = ""
                if p == port_selected:
                    color = "\033[1;34m" if selection_type == "MATCH-ACTION TABLE ROUTE" else "\033[1;32m"
                    status_tag = f"{color}[SELECTED: {selection_type}]\033[0m"
                elif mask_reasons[p]:
                    status_tag = f"\033[1;31m{mask_reasons[p]}\033[0m"

                if table_port is not None and p == table_port and p != port_selected:
                    status_tag += " \033[1;34m[TABLE TARGET]\033[0m"

                print(f"Port {p:<1}  {nbr_id:<14} {st_str:<21} {raw_l:<11} {prob_s:<12} {status_tag}")
            else:
                raw_l = f"{raw_logits[p]:+.3f}"
                prob_s = f"{probabilities[p]:5.1f}%"
                status_tag = "[UNUSED PORT]"
                print(f"Port {p:<1}  {'N/A':<14} {'N/A':<21} {raw_l:<11} {prob_s:<12} {status_tag}")

        # DROP Class (Port 8)
        drop_raw = f"{raw_logits[max_degree]:+.3f}"
        drop_prob = f"{probabilities[max_degree]:5.1f}%"
        drop_tag = "\033[1;31m[SELECTED: EXPLICIT DROP]\033[0m" if port_selected == max_degree else ""
        if table_port == max_degree and port_selected != max_degree:
            drop_tag += " \033[1;34m[TABLE TARGET]\033[0m"
        print(f"Port 8  {'EXPLICIT DROP':<14} {'N/A':<21} {drop_raw:<11} {drop_prob:<12} {drop_tag}")
        print("-" * 75)


def build_3d_arrowheads(positions, indices, color, name_prefix, idx_to_id):
    """Builds small, solid, filled 3D pyramid arrowheads pointing along hop direction vectors."""
    import plotly.graph_objects as go
    mesh_x, mesh_y, mesh_z = [], [], []
    mesh_i, mesh_j, mesh_k = [], [], []
    hover_texts = []
    
    vert_count = 0
    for hop_idx in range(len(indices) - 1):
        u_n, v_n = indices[hop_idx], indices[hop_idx+1]
        p1, p2 = positions[u_n], positions[v_n]
        vec = p2 - p1
        L = float(np.linalg.norm(vec))
        if L < 1e-3:
            continue
        
        e1 = vec / L
        r = (p1 + p2) / max(1e-6, float(np.linalg.norm(p1 + p2)))
        e2 = np.cross(e1, r)
        e2_norm = float(np.linalg.norm(e2))
        if e2_norm < 1e-6:
            e2 = np.array([0.0, 0.0, 1.0])
        else:
            e2 = e2 / e2_norm
        e3 = np.cross(e1, e2)
        e3 = e3 / max(1e-6, float(np.linalg.norm(e3)))
            
        # Solid 3D pyramid arrowhead (fixed size in 3D space, 65% along segment)
        tip = p1 + 0.65 * vec
        w_len = 120000.0   # fixed length (120 km)
        w_width = 50000.0  # fixed width (50 km)
        if w_len > 0.4 * L:
            w_len = 0.4 * L
            w_width = 0.16 * L
        base = tip - w_len * e1
        
        v0 = tip
        v1 = base + w_width * e2
        v2 = base - w_width * e2
        v3 = base + 0.6 * w_width * e3
        
        # Add 4 vertices for this 3D pyramid
        mesh_x.extend([v0[0], v1[0], v2[0], v3[0]])
        mesh_y.extend([v0[1], v1[1], v2[1], v3[1]])
        mesh_z.extend([v0[2], v1[2], v2[2], v3[2]])
        
        # 4 Triangular faces forming solid 3D pyramid
        mesh_i.extend([vert_count,     vert_count,     vert_count,     vert_count + 1])
        mesh_j.extend([vert_count + 1, vert_count + 2, vert_count + 3, vert_count + 3])
        mesh_k.extend([vert_count + 2, vert_count + 3, vert_count + 1, vert_count + 2])
        
        lbl = f"{name_prefix} Direction: Hop {hop_idx} ({idx_to_id[u_n]}) → Hop {hop_idx+1} ({idx_to_id[v_n]})"
        hover_texts.extend([lbl, lbl, lbl, lbl])
        
        vert_count += 4

    if not mesh_x:
        return None

    return go.Mesh3d(
        x=mesh_x, y=mesh_y, z=mesh_z,
        i=mesh_i, j=mesh_j, k=mesh_k,
        color=color,
        opacity=1.0,
        flatshading=True,
        name=f'{name_prefix} Direction Arrows',
        text=hover_texts,
        hoverinfo='text'
    )


def export_route_html(snap_data, visited_indices, opt_indices, idx_to_id, output_path="interactive_route.html", model_name=None, dataset_name=None, snap_idx=0, failed_edges=None, routing_mode=None, model_used_nodes=None):
    """Exports interactive Plotly 3D HTML visualization comparing simulated path vs Dijkstra optimal path with Earth texture."""
    import plotly.graph_objects as go

    print("Exporting HTML visualization...")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    default_out_dir = os.path.join(project_root, "html_visualizations")
    
    if not os.path.isabs(output_path) and os.path.dirname(output_path) == "":
        output_path = os.path.join(default_out_dir, output_path)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    try:
        try:
            from src.visualization import generate_earth_sphere, generate_3d_spheres, export_visualization_html
        except ImportError:
            from satellite_simulator.src.visualization import generate_earth_sphere, generate_3d_spheres, export_visualization_html
        x_e, y_e, z_e, texture, colorscale = generate_earth_sphere(width=1024, height=512)
    except Exception as e:
        print(f"Warning: Could not load 3D Earth texture ({e}). Using default sphere.")
        x_e, y_e, z_e, texture, colorscale = None, None, None, None, None

    node_positions = (snap_data.x[:, :3] * 7e6).numpy()
    is_gs = (snap_data.x[:, 3] == 0.0).numpy() if snap_data.x.size(1) > 3 else np.array([idx_to_id[i].startswith("gs_") for i in range(len(snap_data.x))])
    gs_pos = node_positions[is_gs]
    gs_ids = [idx_to_id[i] for i in range(len(snap_data.x)) if is_gs[i]]

    # Extract failed edges if present
    id_to_idx = {nid: i for i, nid in idx_to_id.items()}
    if failed_edges is None:
        failed_edges = getattr(snap_data, 'failed_edges', [])

    failed_idx_pairs = set()
    if failed_edges:
        for item in failed_edges:
            if isinstance(item, (set, frozenset, list, tuple)) and len(item) == 2:
                u, v = list(item)
                u_idx = id_to_idx.get(u, u) if isinstance(u, str) else u
                v_idx = id_to_idx.get(v, v) if isinstance(v, str) else v
                if isinstance(u_idx, int) and isinstance(v_idx, int):
                    failed_idx_pairs.add(frozenset({u_idx, v_idx}))

    traces = []

    # Earth 3D Surface with Texture
    if x_e is not None and texture is not None:
        traces.append(go.Surface(
            x=x_e, y=y_e, z=z_e,
            surfacecolor=texture,
            colorscale=colorscale,
            showscale=False,
            opacity=1.0,
            name='Earth',
            hoverinfo='skip',
            lighting=dict(ambient=0.6, diffuse=0.8, roughness=0.9, specular=0.2)
        ))
    else:
        # Fallback colored sphere
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        r_earth = 6371000.0  # meters
        x_earth = r_earth * np.outer(np.cos(u), np.sin(v))
        y_earth = r_earth * np.outer(np.sin(u), np.sin(v))
        z_earth = r_earth * np.outer(np.ones(np.size(u)), np.cos(v))
        traces.append(go.Surface(
            x=x_earth, y=y_earth, z=z_earth,
            colorscale=[[0, '#0d1b2a'], [0.5, '#1b263b'], [1.0, '#415a77']],
            showscale=False, hoverinfo='none', opacity=0.85
        ))

    model_node_set = set(model_used_nodes) if model_used_nodes else set()
    std_sat_indices = [i for i in range(len(snap_data.x)) if not is_gs[i] and i not in model_node_set]
    model_sat_indices = [i for i in range(len(snap_data.x)) if not is_gs[i] and i in model_node_set]

    # Standard Satellites (Blue 3D Mesh spheres)
    if std_sat_indices:
        sat_pos = node_positions[std_sat_indices]
        sat_ids = [idx_to_id[i] for i in std_sat_indices]
        if generate_3d_spheres is not None:
            sx, sy, sz, si, sj, sk, num_verts = generate_3d_spheres(sat_pos, radius=55000.0, is_satellite=True)
            sat_text_repeated = []
            sat_customdata_repeated = []
            for txt in sat_ids:
                sat_text_repeated.extend([f"Satellite: {txt}"] * num_verts)
                sat_customdata_repeated.extend([[txt]] * num_verts)
            traces.append(go.Mesh3d(
                x=sx, y=sy, z=sz, i=si, j=sj, k=sk,
                color='#64b5f6', opacity=0.95, flatshading=True,
                text=sat_text_repeated, customdata=sat_customdata_repeated,
                hoverinfo='text',
                name='Satellites (Table Mode)'
            ))

    # Model Rerouted Satellites (Green 3D Mesh spheres, standard 55,000m radius)
    if model_sat_indices:
        model_sat_pos = node_positions[model_sat_indices]
        model_sat_ids = [idx_to_id[i] for i in model_sat_indices]
        if generate_3d_spheres is not None:
            mx, my, mz, mi, mj, mk, num_verts = generate_3d_spheres(model_sat_pos, radius=55000.0, is_satellite=True)
            model_text_repeated = []
            model_customdata_repeated = []
            for txt in model_sat_ids:
                model_text_repeated.extend([f"Satellite (Model Forwarded): {txt}"] * num_verts)
                model_customdata_repeated.extend([[txt]] * num_verts)
            traces.append(go.Mesh3d(
                x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
                color='#00ff66', opacity=0.95, flatshading=True,
                text=model_text_repeated, customdata=model_customdata_repeated,
                hoverinfo='text',
                name=f'Satellites (Model Forwarded: {len(model_sat_indices)})'
            ))

    # Ground Stations (3D Mesh spheres with per-vertex customdata for instant hover detection across entire sphere)
    if len(gs_pos) > 0:
        if generate_3d_spheres is not None:
            gx, gy, gz, gi, gj, gk, num_verts = generate_3d_spheres(gs_pos, radius=75000.0, is_satellite=False)
            gs_text_repeated = []
            gs_customdata_repeated = []
            for txt in gs_ids:
                gs_text_repeated.extend([f"Ground Station: {txt}"] * num_verts)
                gs_customdata_repeated.extend([[txt]] * num_verts)
            traces.append(go.Mesh3d(
                x=gx, y=gy, z=gz, i=gi, j=gj, k=gk,
                color='#ff7043', opacity=0.95, flatshading=True,
                text=gs_text_repeated, customdata=gs_customdata_repeated,
                hoverinfo='text',
                name='Ground Stations'
            ))

    # Active ISL Links
    edges = snap_data.edge_index.t().tolist()
    edge_x, edge_y, edge_z = [], [], []
    for u_n, v_n in edges:
        if frozenset({u_n, v_n}) in failed_idx_pairs:
            continue
        p1, p2 = node_positions[u_n], node_positions[v_n]
        edge_x.extend([p1[0], p2[0], None])
        edge_y.extend([p1[1], p2[1], None])
        edge_z.extend([p1[2], p2[2], None])

    traces.append(go.Scatter3d(
        x=edge_x, y=edge_y, z=edge_z,
        mode='lines',
        line=dict(color='rgba(135, 206, 250, 0.25)', width=1),
        name='Active ISLs',
        hoverinfo='none'
    ))

    # Failed / Broken ISL Links (Red lines with hover details)
    if failed_idx_pairs:
        failed_x, failed_y, failed_z = [], [], []
        failed_hover_text = []
        num_dashes = 25     # Frequency of dashes
        for pair in failed_idx_pairs:
            u_n, v_n = list(pair)
            if 0 <= u_n < len(node_positions) and 0 <= v_n < len(node_positions):
                p1, p2 = node_positions[u_n], node_positions[v_n]
                label = f"BROKEN LINK: {idx_to_id[u_n]} <-> {idx_to_id[v_n]}"
                for k in range(num_dashes):
                    t0 = k / num_dashes
                    t1 = (k + 0.55) / num_dashes
                    sub1 = p1 + t0 * (p2 - p1)
                    sub2 = p1 + t1 * (p2 - p1)
                    failed_x.extend([sub1[0], sub2[0], None])
                    failed_y.extend([sub1[1], sub2[1], None])
                    failed_z.extend([sub1[2], sub2[2], None])
                    failed_hover_text.extend([label, label, None])

        traces.append(go.Scatter3d(
            x=failed_x, y=failed_y, z=failed_z,
            mode='lines',
            line=dict(color='#ff1744', width=4),
            name=f'Failed Links ({len(failed_idx_pairs)})',
            hovertext=failed_hover_text,
            hoverinfo='text'
        ))

    # Dijkstra Optimal Path (Solid Yellow Line)
    if opt_indices and len(opt_indices) > 1:
        opt_x = [node_positions[n][0] for n in opt_indices]
        opt_y = [node_positions[n][1] for n in opt_indices]
        opt_z = [node_positions[n][2] for n in opt_indices]
        opt_dist_m = sum(np.linalg.norm(node_positions[u] - node_positions[v]) for u, v in zip(opt_indices[:-1], opt_indices[1:]))
        opt_dist_km = opt_dist_m / 1000.0
        opt_latency_ms = (opt_dist_m / 299792458.0) * 1000.0
        traces.append(go.Scatter3d(
            x=opt_x, y=opt_y, z=opt_z,
            mode='lines+markers',
            line=dict(color='#ffd600', width=5),
            marker=dict(size=6, color='#ffd600'),
            name=f'Optimal Path ({len(opt_indices)-1} hops, {opt_dist_km:.1f} km, {opt_latency_ms:.2f} ms)',
            hovertext=[f"Opt Hop {i}: {idx_to_id[n]}" for i, n in enumerate(opt_indices)],
            hoverinfo='text'
        ))

        # Directional Arrow Wings for Optimal Path
        opt_arrow_trace = build_3d_arrowheads(node_positions, opt_indices, '#ffd600', 'Optimal Path', idx_to_id)
        if opt_arrow_trace:
            traces.append(opt_arrow_trace)

    # Neural IPA Simulated Path
    if visited_indices and len(visited_indices) > 1:
        sim_x = [node_positions[n][0] for n in visited_indices]
        sim_y = [node_positions[n][1] for n in visited_indices]
        sim_z = [node_positions[n][2] for n in visited_indices]
        sim_dist_m = sum(np.linalg.norm(node_positions[u] - node_positions[v]) for u, v in zip(visited_indices[:-1], visited_indices[1:]))
        sim_dist_km = sim_dist_m / 1000.0
        sim_latency_ms = (sim_dist_m / 299792458.0) * 1000.0
        sim_label = f"Simulated Path ({routing_mode})" if routing_mode else "Neural IPA Path"

        # Color node markers: Green (#00e676) for nodes where Model was used, Cyan (#00ffcc) for Table nodes
        marker_colors = []
        hover_notes = []
        for i, n in enumerate(visited_indices):
            if model_used_nodes is not None and n in model_used_nodes:
                marker_colors.append('#00e676')  # Green for Model decision
                hover_notes.append(f"Hop {i:02d}: {idx_to_id[n]} [FORWARDED BY MODEL]")
            else:
                marker_colors.append('#00ffcc')  # Cyan/Blue for Table decision
                hover_notes.append(f"Hop {i:02d}: {idx_to_id[n]} [FORWARDED BY MATCH-ACTION TABLE]")

        traces.append(go.Scatter3d(
            x=sim_x, y=sim_y, z=sim_z,
            mode='lines+markers',
            line=dict(color='#00ffcc', width=7),
            marker=dict(size=8, color=marker_colors),
            name=f'{sim_label} ({len(visited_indices)-1} hops, {sim_dist_km:.1f} km, {sim_latency_ms:.2f} ms)',
            hovertext=hover_notes,
            hoverinfo='text'
        ))

        # Directional Arrow Wings for Simulated Path
        sim_arrow_trace = build_3d_arrowheads(node_positions, visited_indices, '#00ffcc', 'Simulated Path', idx_to_id)
        if sim_arrow_trace:
            traces.append(sim_arrow_trace)

    src_name = idx_to_id[visited_indices[0]] if visited_indices else "Source"
    dst_name = idx_to_id[visited_indices[-1]] if visited_indices else "Destination"

    fig = go.Figure(data=traces)
    max_range = 7e6 * 1.5

    dataset_subtitle = f"Dataset: <b>{dataset_name}</b> | " if dataset_name else ""
    model_subtitle = f"Model: <b>{model_name}</b> | " if model_name else ""
    mode_subtitle = f"Routing Mode: <b>{routing_mode}</b> | " if routing_mode else ""
    title_text = (
        f"IPA Neural Routing Path Visualization: {src_name} → {dst_name}<br>"
        f"<span style='font-size: 13px; color: #cbd5e1; font-weight: normal;'>"
        f"{dataset_subtitle}{model_subtitle}{mode_subtitle}Snapshot Index: <b>{snap_idx}</b>"
        f"</span>"
    )

    fig.update_layout(
        title=dict(
            text=title_text,
            x=0.5, y=0.96, font=dict(color='white', size=18), xanchor='center'
        ),
        paper_bgcolor='#0b0f19',
        plot_bgcolor='#0b0f19',
        showlegend=True,
        legend=dict(font=dict(color='white'), bgcolor='rgba(11, 15, 25, 0.7)', x=0.02, y=0.95),
        scene=dict(
            xaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='', range=[-max_range, max_range]),
            yaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='', range=[-max_range, max_range]),
            zaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='', range=[-max_range, max_range]),
            camera=dict(
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0),
                eye=dict(x=1.2, y=1.2, z=0.8)
            )
        ),
        margin=dict(r=0, l=0, b=0, t=50)
    )

    # Reconstruct NetworkX Graph for interactive node hover link highlighting
    import networkx as nx
    topo_graph = nx.Graph()
    for idx, pos in enumerate(node_positions):
        nid = idx_to_id[idx]
        is_sat_node = not is_gs[idx]
        if is_sat_node:
            parts = nid.split("_")
            plane = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None
            sat_idx = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None
            topo_graph.add_node(nid, type="satellite", pos=pos, plane=plane, sat_idx=sat_idx)
        else:
            topo_graph.add_node(nid, type="ground_station", pos=pos)

    for u_n, v_n in edges:
        if frozenset({u_n, v_n}) not in failed_idx_pairs:
            topo_graph.add_edge(idx_to_id[u_n], idx_to_id[v_n])

    export_visualization_html(fig, output_path, G=topo_graph)
    print(f"📊 Exported Textured 3D HTML Path Visualization to: '{os.path.abspath(output_path)}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Interactive Hop-by-Hop IPA Packet Routing Simulator.")
    parser.add_argument("--model-path", "--model", "-m", type=str, required=True, default=None, help="Path to Student PyTorch model checkpoint (.pt).")
    parser.add_argument("--onnx", "-ox", type=str, default=None, help="Path to ONNX model file (.onnx).")
    parser.add_argument("--dir", "-d", type=str, required=True, help="Directory containing dataset files.")
    parser.add_argument("--src", type=str, default=None, help="Source satellite / node ID or index.")
    parser.add_argument("--dst", type=str, default=None, help="Destination satellite / node ID or index.")
    parser.add_argument("--snap-idx", "-t",  type=int, default=0, help="Snapshot index in dataset to simulate (default: 0).")
    parser.add_argument("--max-hops", "--ttl", type=int, default=100, help="Maximum TTL/hops for packet walk (default: 100).")
    parser.add_argument("--routing-mode", "--mode", type=str, choices=["loose_pif", "strict_pif", "full_ipa"], default="loose_pif", help="Routing mode: 'loose_pif' (default, Proactive to IPA Fallback), 'strict_pif' (sticky fallback to NN model), or 'full_ipa' (always use NN model).")
    parser.add_argument("--allow-gs-relays", action=argparse.BooleanOptionalAction, default=False, help="Allow ground stations to act as intermediate relay hops (default: False)")
    parser.add_argument("--auto", action="store_true", help="Auto-play route walk to completion.")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay in seconds between steps during auto-play (default: 0.5).")
    parser.add_argument("--export-html", "--html", type=str, nargs='?', const="interactive_route.html", default=None, help="File name of the exported 3D Plotly HTML visualization of the simulated path.")
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F
    import networkx as nx
    from torch.utils.data import DataLoader

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    sat_sim_dir = os.path.join(project_root, "satellite_simulator")
    ml_model_dir = os.path.join(project_root, "ml_model")
    src_dir = os.path.join(ml_model_dir, "src")

    for path in [sat_sim_dir, project_root, ml_model_dir, src_dir, script_dir]:
        if path not in sys.path:
            sys.path.insert(0, path)

    try:
        from ml_model.src.dataset import SatelliteDataset, collate_snapshots
        from ml_model.src.student_model import MLPRouter
        from ml_model.src.model import GCNRouter
    except ImportError:
        try:
            from src.dataset import SatelliteDataset, collate_snapshots
            from src.student_model import MLPRouter
            from src.model import GCNRouter
        except ImportError:
            from dataset import SatelliteDataset, collate_snapshots
            from student_model import MLPRouter
            from model import GCNRouter

    try:
        import onnxruntime as ort
        ORT_AVAILABLE = True
    except ImportError:
        ORT_AVAILABLE = False

    simulator = InteractiveRoutingSimulator(
        dataset_dir=args.dir,
        model_path=args.model_path,
        onnx_path=args.onnx,
        max_hops=args.max_hops,
        snap_idx=args.snap_idx,
        routing_mode=args.routing_mode,
        allow_gs_relays=args.allow_gs_relays
    )

    simulator.run_interactive_session(
        snap_idx=args.snap_idx,
        src=args.src,
        dst=args.dst,
        auto_play=args.auto,
        delay=args.delay,
        export_html=args.export_html
    )
