import os
import sys
import math
import argparse
import time
import glob
import copy
import statistics

import numpy as np
import torch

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
    def __init__(self, dataset_dir, model_path=None, max_hops=100, max_degree=8, snap_idx=0, run_idx=0, routing_mode="loose_pif", allow_gs_relays=True, detect_loops=None, loop_mode="off"):
        self.dataset_dir = dataset_dir
        self.max_hops = max_hops
        self.max_degree = max_degree
        self.routing_mode = routing_mode
        self.allow_gs_relays = allow_gs_relays

        # Loop handling modes:
        #   off       - stateless: no path history is used and no loop metric is reported (default).
        #   observe   - stateless routing, but the walker records loop events for reporting.
        #   avoid     - visited-node logit penalty, no route termination.
        #   terminate - visited-node penalty and route termination on loop.
        if detect_loops is not None:  # Backwards compatibility with the old boolean flag.
            loop_mode = "terminate" if detect_loops else loop_mode
        if loop_mode not in {"off", "observe", "avoid", "terminate"}:
            raise ValueError(f"Unknown loop_mode: {loop_mode!r}")
        self.loop_mode = loop_mode
        self.apply_loop_penalty = loop_mode in {"avoid", "terminate"}
        self.terminate_loops = loop_mode == "terminate"
        self.track_loops = loop_mode != "off"
        self.detect_loops = self.terminate_loops  # Legacy attribute.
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
                selected_run = run_idx if (isinstance(run_idx, int) and 0 <= run_idx < len(topo_files)) else 0
                target_dataset_path = topo_files[selected_run]

        print(f"Loading dataset from {target_dataset_path}...")

        self.dataset = SatelliteDataset(target_dataset_path, verbose=True)
        if len(self.dataset) == 0:
            raise FileNotFoundError(f"No snapshot dataset files found in '{target_dataset_path}'. Generate dataset first.")

        if is_dir_mode and num_avail_files > 1:
            print(f"Fast-load: loaded '{os.path.basename(target_dataset_path)}' (run {selected_run+1} of {num_avail_files}, containing {len(self.dataset)} snapshot(s) from '{dataset_dir}')")
        else:
            print(f"Loaded dataset file '{os.path.basename(target_dataset_path)}' ({len(self.dataset)} snapshot(s)).")
        self.dataset_name = os.path.basename(os.path.normpath(dataset_dir))
        
        if not model_path:
            raise ValueError("Must specify --model-path (-m) for routing model inference.")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file '{model_path}' not found.")

        self.model_name = os.path.basename(model_path)
        self.model_path = model_path
        self.use_onnx = str(model_path).endswith('.onnx')
        self.pytorch_model = None
        self.onnx_session = None
        self.in_features = 42

        if self.use_onnx:
            if ORT_AVAILABLE:
                print(f"Initializing ONNX Runtime session for '{model_path}'...")
                self.onnx_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
                self.onnx_input_name = self.onnx_session.get_inputs()[0].name
                self.onnx_output_name = self.onnx_session.get_outputs()[0].name
                raw_shape = self.onnx_session.get_inputs()[0].shape
                self.in_features = raw_shape[1] if (len(raw_shape) > 1 and isinstance(raw_shape[1], int)) else 42
                print(f"ONNX Engine loaded successfully (input features: {self.in_features}).")
            else:
                raise ImportError("onnxruntime is not installed. Please install onnxruntime to run .onnx models.")

        self.is_gcn = False
        if not self.use_onnx:
            print(f"Loading PyTorch model from '{model_path}'...")
            state_dict = torch.load(model_path, map_location=self.device)
            has_in_proj = 'in_proj.weight' in state_dict
            has_att = any('att' in k for k in state_dict)
            has_conv1 = ('conv1.lin.weight' in state_dict) or ('conv1.weight' in state_dict)
            hop_features = 0
            if has_in_proj and 'classifier.0.weight' in state_dict:
                _hd = state_dict['in_proj.weight'].shape[0]
                hop_features = max(0, state_dict['classifier.0.weight'].shape[1] - _hd * 2 - 5)

            if has_in_proj and has_att:
                self.is_gcn = True
                in_features = state_dict['in_proj.weight'].shape[1]
                hidden_dim = state_dict['in_proj.weight'].shape[0]
                num_ports = state_dict['classifier.3.weight'].shape[0] if 'classifier.3.weight' in state_dict else 8
                conv_indices = set(int(k.split('.')[1]) for k in state_dict if k.startswith('convs.') and '.' in k[6:])
                num_layers = len(conv_indices) if conv_indices else 6
                heads = 4
                for att_key in ['convs.0.att', 'convs.0.att_src']:
                    if att_key in state_dict:
                        att_tensor = state_dict[att_key]
                        heads = att_tensor.shape[1] if att_tensor.dim() > 1 else att_tensor.shape[0]
                        break
                print(f"Loaded PyTorch Teacher ResGAT Checkpoint (auto-detected in_features={in_features}, hidden_dim={hidden_dim}, heads={heads}, layers={num_layers}, num_ports={num_ports}).")
                self.pytorch_model = ResGATRouter(in_features=in_features, hidden_dim=hidden_dim, heads=heads, num_layers=num_layers, num_ports=num_ports, hop_features=hop_features).to(self.device)
            elif has_in_proj:
                self.is_gcn = True
                in_features = state_dict['in_proj.weight'].shape[1]
                hidden_dim = state_dict['in_proj.weight'].shape[0]
                num_ports = state_dict['classifier.3.weight'].shape[0] if 'classifier.3.weight' in state_dict else 8
                conv_indices = set(int(k.split('.')[1]) for k in state_dict if k.startswith('convs.') and '.' in k[6:])
                num_layers = len(conv_indices) if conv_indices else 6
                print(f"Loaded PyTorch Teacher GCN Checkpoint (auto-detected in_features={in_features}, hidden_dim={hidden_dim}, layers={num_layers}, num_ports={num_ports}).")
                self.pytorch_model = GCNRouter(in_features=in_features, hidden_dim=hidden_dim, num_layers=num_layers, num_ports=num_ports, hop_features=hop_features).to(self.device)
            elif has_conv1:
                self.is_gcn = True
                conv_weight = state_dict['conv1.lin.weight'] if 'conv1.lin.weight' in state_dict else state_dict['conv1.weight']
                in_features = conv_weight.shape[1]
                hidden_dim = conv_weight.shape[0]
                num_ports = state_dict['classifier.3.weight'].shape[0] if 'classifier.3.weight' in state_dict else 8
                print(f"Loaded PyTorch Teacher GCN Checkpoint (auto-detected in_features={in_features}, hidden_dim={hidden_dim}, num_ports={num_ports}).")
                self.pytorch_model = GCNRouter(in_features=in_features, hidden_dim=hidden_dim, num_ports=num_ports).to(self.device)
            else:
                self.is_gcn = False
                hidden_dim = state_dict["fc1.weight"].shape[0] if "fc1.weight" in state_dict else 64
                in_features = state_dict["fc1.weight"].shape[1] if "fc1.weight" in state_dict else 42
                num_ports = state_dict["fc3.weight"].shape[0] if "fc3.weight" in state_dict else 8
                has_norm = "norm.weight" in state_dict
                print(f"Loaded PyTorch Student MLP Checkpoint (auto-detected in_features={in_features}, hidden_dim={hidden_dim}, num_ports={num_ports}, use_norm={has_norm}).")
                self.pytorch_model = MLPRouter(in_features=in_features, hidden_dim=hidden_dim, num_ports=num_ports, use_norm=has_norm).to(self.device)
                self.in_features = in_features

            self.pytorch_model.load_state_dict(state_dict)
            self.pytorch_model.eval()

        # Stuff to initialize CUDA/PyTorch graph allocator context
        if self.use_onnx and self.onnx_session is not None:
            dummy_in = np.zeros((1, self.in_features), dtype=np.float32)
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
                in_feat = getattr(self, 'in_features', getattr(fc1_module, 'in_features', 42) if fc1_module is not None else 42)
                dummy_in = torch.zeros((1, in_feat), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    _ = self.pytorch_model(dummy_in)[0].cpu().numpy()
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        # Headline latency: the model's own compute cost, independent of the
        # simulator loop and of whether the model routes a given hop.
        self.isolated_latency_us = self._measure_isolated_latency()
        if self.isolated_latency_us is not None:
            median_us, p95_us = self.isolated_latency_us
            print(f"Isolated model latency: {median_us:.2f} μs median (p95 {p95_us:.2f} μs) [CPU, 1 thread, batch 1]")
        elif self.is_gcn:
            print("Isolated model latency: N/A (full-snapshot graph model)")

    def _measure_isolated_latency(self, warmup: int = 200, iterations: int = 2000):
        """Median and p95 of one batch-1 forward pass (CPU, one thread).

        Mirrors eval_all.py --latency-benchmark and benchmark_inference.py:
        the timer covers only the model call on a pre-built feature vector.
        Graph models return None because a full-snapshot forward is not a
        single hop decision.
        """
        if self.is_gcn:
            return None

        in_features = int(getattr(self, "in_features", 42))

        # Prefer real student feature vectors from the loaded dataset.
        x = None
        try:
            snap = self.dataset[0]
            sx = getattr(snap, "student_x", None)
            if sx is not None and sx.numel() > 0:
                x = sx.detach().cpu().numpy().astype(np.float32)[:, :in_features]
        except Exception:
            x = None
        if x is None or x.shape[0] == 0:
            x = np.zeros((1, in_features), dtype=np.float32)
        x = x[:256]
        n = x.shape[0]

        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            if self.use_onnx:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                session = ort.InferenceSession(
                    self.model_path, sess_options=opts, providers=["CPUExecutionProvider"]
                )
                input_name = session.get_inputs()[0].name
                output_name = session.get_outputs()[0].name
                rows = [x[i:i + 1] for i in range(n)]

                def call(i):
                    session.run([output_name], {input_name: rows[i % n]})
            else:
                cpu_model = copy.deepcopy(self.pytorch_model).to("cpu").eval()
                rows = [torch.from_numpy(x[i:i + 1]) for i in range(n)]

                def call(i):
                    with torch.inference_mode():
                        cpu_model(rows[i % n])

            for i in range(warmup):
                call(i)
            times = []
            for i in range(iterations):
                t0 = time.perf_counter()
                call(i)
                times.append(time.perf_counter() - t0)
        finally:
            torch.set_num_threads(prev_threads)

        times.sort()
        median_us = statistics.median(times) * 1e6
        p95_us = times[min(len(times) - 1, math.ceil(0.95 * len(times)) - 1)] * 1e6
        return median_us, p95_us

    @staticmethod
    def _coord_scale(snap_data):
        """Physical metres per normalized coordinate unit for this snapshot."""
        return float(getattr(snap_data, 'effective_radius', 7e6))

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

        # Pre-sort neighbor lists for every node. Canonical port order is
        # lexicographic by node ID, matching RoutingSolver and dataset.py.
        neighbors_map = {}
        for node in range(num_nodes):
            raw_nbrs = list(full_graph.neighbors(node))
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
        
    def _compute_input_tensor(self, snap_data, curr, dst_idx, ingress_node, neighbors, if_states, coords_m):
        """Computes the exact feature vector and PyTorch tensor required by the model architecture."""
        ingress_port = neighbors.index(ingress_node) if (ingress_node is not None and ingress_node in neighbors) else -1
        ingress_norm = float(ingress_port + 1) / float(self.max_degree + 1)

        curr_feat = snap_data.x[curr].tolist()
        dst_feat = snap_data.x[dst_idx].tolist()

        rel_vec = [dst_feat[0] - curr_feat[0], dst_feat[1] - curr_feat[1], dst_feat[2] - curr_feat[2]]
        rel_dist = (rel_vec[0]**2 + rel_vec[1]**2 + rel_vec[2]**2) ** 0.5

        feat_vector_list = list(if_states) + [ingress_norm] + curr_feat + dst_feat
        fc1_mod = getattr(self.pytorch_model, 'fc1', None)
        in_feat = getattr(self, 'in_features', getattr(fc1_mod, 'in_features', 42) if fc1_mod is not None else 42)
        if in_feat >= 25:
            feat_vector_list += rel_vec + [rel_dist]
        if in_feat >= 33:
            coord_scale = self._coord_scale(snap_data)
            curr_pos_m = [curr_feat[0] * coord_scale, curr_feat[1] * coord_scale, curr_feat[2] * coord_scale]
            dst_pos_m = [dst_feat[0] * coord_scale, dst_feat[1] * coord_scale, dst_feat[2] * coord_scale]
            nbr_positions_m = [[snap_data.x[nbr, 0].item() * coord_scale, snap_data.x[nbr, 1].item() * coord_scale, snap_data.x[nbr, 2].item() * coord_scale] for nbr in neighbors[:self.max_degree]]
            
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
        return inp_tensor, feat_vector_list, ingress_port

    def _format_desc(self, snap_data, visited, opt_path, dst_idx, loop_info=None, avg_inf_us=None, reactive_path=None):
        try:
            from src.visualization import format_path_metrics_desc
        except ImportError:
            from satellite_simulator.src.visualization import format_path_metrics_desc
        coords_m = snap_data.x[:, :3] * self._coord_scale(snap_data)
        node_pos_np = coords_m.cpu().numpy() if hasattr(coords_m, 'cpu') else np.array(coords_m)
        is_deliv = (len(visited) > 1 and visited[-1] == dst_idx)
        return format_path_metrics_desc(node_pos_np, visited, opt_path, is_delivered=is_deliv, loop_info=loop_info, avg_inf_us=avg_inf_us, isolated_latency_us=self.isolated_latency_us, reactive_indices=reactive_path)

    def simulate_path_for_snapshot(self, snap_idx, src, dst, routing_mode=None):
        """Simulates autonomous hop-by-hop packet walk on a snapshot without interactive prompts."""
        snap_data = self.dataset[snap_idx]
        num_nodes = snap_data.x.size(0)
        node_ids = getattr(snap_data, 'node_ids', [f"node_{i}" for i in range(num_nodes)])
        id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
        idx_to_id = {i: nid for i, nid in enumerate(node_ids)}

        src_idx = id_to_idx.get(src, src if isinstance(src, int) else 0)
        dst_idx = id_to_idx.get(dst, dst if isinstance(dst, int) else num_nodes - 1)

        failed_edges_snap = getattr(snap_data, 'failed_edges', [])
        failed_set = set(frozenset(e) for e in failed_edges_snap)

        coords_m = snap_data.x[:, :3] * self._coord_scale(snap_data)
        full_topo_graph = nx.Graph()
        full_topo_graph.add_nodes_from(range(num_nodes))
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
                gs_indices = [i for i, nid in enumerate(node_ids) if nid.startswith("gs_") or (hasattr(snap_data, "x") and snap_data.x[i, 3].item() == 0.0)]
                for g_idx in gs_indices:
                    if g_idx != src_idx and g_idx != dst_idx:
                        if active_g.has_node(g_idx):
                            active_g.remove_node(g_idx)
            return active_g

        match_action_table = self._build_match_action_table(full_topo_graph, num_nodes, id_to_idx, idx_to_id, coords_m=coords_m, snap_data=snap_data)
        
        try:
            active_g = get_active_graph()
            opt_path = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
        except Exception:
            opt_path = []

        try:
            from satellite_simulator.src.routing import RoutingSolver
            solver = RoutingSolver()
        except ImportError:
            try:
                from src.routing import RoutingSolver
                solver = RoutingSolver()
            except ImportError:
                solver = None

        gs_nodes_set = set(i for i, nid in enumerate(node_ids) if nid.startswith("gs_") or (hasattr(snap_data, "x") and snap_data.x[i, 3].item() == 0.0))
        reactive_path = solver.solve_reactive_dijkstra_path(full_topo_graph, failed_set, src_idx, dst_idx, max_ttl=self.max_hops, allow_gs_relays=self.allow_gs_relays, gs_nodes=gs_nodes_set, loop_mode=self.loop_mode) if solver else []

        mode = routing_mode or self.routing_mode
        curr = src_idx
        visited = [curr]
        model_used_nodes = set()
        ingress_node = None
        sticky_model_active = False
        hop_count = 0
        hop_decisions = {}
        loop_info = None
        total_inf_time_us = 0.0
        inf_hops_count = 0

        while len(visited) <= self.max_hops and curr != dst_idx:
            # Canonical port order: lexicographic by node ID.
            neighbors = sorted(full_topo_graph.neighbors(curr), key=lambda nbr: idx_to_id[nbr])

            if_states = [0 if frozenset({curr, nbr}) in failed_set else 1 for nbr in neighbors[:self.max_degree]]
            if len(if_states) < self.max_degree:
                if_states += [0] * (self.max_degree - len(if_states))

            ingress_port = neighbors.index(ingress_node) if (ingress_node is not None and ingress_node in neighbors) else -1

            # Forwarding decision matching run_interactive_session exactly
            table_port = match_action_table.get(dst_idx, {}).get(curr, self.max_degree)
            
            is_table_disallowed = False
            if not self.allow_gs_relays and table_port < len(neighbors):
                tbl_nbr = neighbors[table_port]
                is_tbl_gs = (snap_data.x[tbl_nbr, 3].item() == 0.0) or idx_to_id[tbl_nbr].startswith("gs_")
                if is_tbl_gs and tbl_nbr != dst_idx:
                    is_table_disallowed = True

            use_model = False
            if mode in ["full_ipa", "always_model"]:
                use_model = True
            elif mode in ["strict_pif", "sticky_model"] and sticky_model_active:
                use_model = True
            else:
                if (table_port >= self.max_degree or 
                    table_port >= len(if_states) or 
                    if_states[table_port] == 0 or 
                    table_port == ingress_port or 
                    is_table_disallowed):
                    use_model = True
                    if mode in ["strict_pif", "sticky_model"]:
                        sticky_model_active = True

            inp_tensor, feat_vector, _ = self._compute_input_tensor(
                snap_data, curr, dst_idx, ingress_node, neighbors, if_states, coords_m
            )
            if not self.use_onnx and self.device.type == 'cuda':
                torch.cuda.synchronize()
            t_inf_start = time.perf_counter()
            if self.use_onnx:
                raw_logits = self.onnx_session.run([self.onnx_output_name], {self.onnx_input_name: inp_tensor.numpy().astype(np.float32)})[0][0]
            elif self.is_gcn:
                curr_t = torch.tensor([curr], dtype=torch.long, device=self.device)
                dst_t = torch.tensor([dst_idx], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    raw_logits = self.pytorch_model(snap_data.x.to(self.device), snap_data.edge_index.to(self.device), curr_t, dst_t, hop_x=inp_tensor.to(self.device))[0].cpu().numpy()
            else:
                with torch.no_grad():
                    raw_logits = self.pytorch_model(inp_tensor.to(self.device))[0].cpu().numpy()
            if not self.use_onnx and self.device.type == 'cuda':
                torch.cuda.synchronize()
            t_inf_end = time.perf_counter()
            hop_inf_us = (t_inf_end - t_inf_start) * 1e6

            masked_logits = raw_logits.copy()
            mask_reasons = [""] * len(raw_logits)
            if 0 <= ingress_port < self.max_degree:
                masked_logits[ingress_port] = -float('inf')
                mask_reasons[ingress_port] = "[MASKED: INGRESS SPLIT-HORIZON]"
            if self.apply_loop_penalty:
                for idx_nbr, nbr in enumerate(neighbors[:self.max_degree]):
                    if nbr in visited and idx_nbr != ingress_port:
                        v_count = visited.count(nbr)
                        masked_logits[idx_nbr] -= 10.0 * v_count
                        mask_reasons[idx_nbr] = f"[SOFT DECAY: VISITED ({v_count}x)]"
            if not self.allow_gs_relays:
                for idx_nbr, nbr in enumerate(neighbors[:self.max_degree]):
                    if ((snap_data.x[nbr, 3].item() == 0.0) or idx_to_id[nbr].startswith("gs_")) and nbr != dst_idx:
                        masked_logits[idx_nbr] = -float('inf')
                        mask_reasons[idx_nbr] = "[MASKED: INTERMEDIATE GROUND STATION]"
            for idx_nbr, st in enumerate(if_states[:self.max_degree]):
                if st == 0:
                    masked_logits[idx_nbr] = -float('inf')
                    mask_reasons[idx_nbr] = "[LINK DOWN]"

            probabilities = softmax_np(masked_logits) * 100.0
            sorted_candidate_ports = np.argsort(-masked_logits)
            top1_raw = int(np.argmax(raw_logits))

            if use_model:
                if curr != dst_idx:
                    model_used_nodes.add(curr)
                has_drop_class = (len(raw_logits) > self.max_degree)
                port_selected = self.max_degree
                selection_type = "EXPLICIT DROP" if has_drop_class else "PHYSICAL DROP"
                for p in sorted_candidate_ports:
                    if p < len(neighbors) and p < len(if_states) and if_states[p] == 1 and masked_logits[p] > -1e8:
                        port_selected = p
                        if mode in ["strict_pif", "sticky_model"] and sticky_model_active:
                            selection_type = "STRICT PIF ROUTE"
                        elif mode not in ["full_ipa", "always_model"]:
                            selection_type = "TABLE LINK FAILURE -> FALLBACK TO MODEL"
                        else:
                            selection_type = "PRIMARY TOP-1 ROUTE" if p == top1_raw else "RANK-BASED ACTIVE FALLBACK"
                        break
            else:
                port_selected = table_port
                selection_type = "MATCH-ACTION TABLE ROUTE"

            # The model is evaluated on every hop to render probabilities, even
            # when the match-action table supplies the routing decision. Count
            # and time every invocation so the displayed value is real.
            total_inf_time_us += hop_inf_us
            inf_hops_count += 1

            optimal_port = None
            if opt_path and curr in opt_path:
                opt_indices = [i for i, n in enumerate(opt_path) if n == curr and i < len(opt_path) - 1]
                if opt_indices:
                    best_i = min(opt_indices, key=lambda i: abs(i - hop_count))
                    opt_nbr = opt_path[best_i + 1]
                    if opt_nbr in neighbors:
                        optimal_port = neighbors.index(opt_nbr)

            reactive_port = None
            if reactive_path and curr in reactive_path:
                react_indices = [i for i, n in enumerate(reactive_path) if n == curr and i < len(reactive_path) - 1]
                if react_indices:
                    best_i = min(react_indices, key=lambda i: abs(i - hop_count))
                    react_nbr = reactive_path[best_i + 1]
                    if react_nbr in neighbors:
                        reactive_port = neighbors.index(react_nbr)

            dec = self._build_hop_decision(
                hop_count=hop_count,
                curr_node_id=idx_to_id[curr],
                dst_node_id=idx_to_id[dst_idx],
                routing_mode=mode,
                selection_type=selection_type,
                port_selected=port_selected,
                hop_inf_us=hop_inf_us,
                table_port=table_port,
                neighbors=neighbors,
                idx_to_id=idx_to_id,
                if_states=if_states,
                raw_logits=raw_logits,
                probabilities=probabilities,
                mask_reasons=mask_reasons,
                max_degree=self.max_degree,
                optimal_port=optimal_port,
                reactive_port=reactive_port
            )
            curr_node_str = idx_to_id[curr]
            if curr_node_str not in hop_decisions:
                hop_decisions[curr_node_str] = []
            hop_decisions[curr_node_str].append(dec)

            if port_selected >= len(neighbors) or port_selected == self.max_degree:
                break
            next_node = neighbors[port_selected]
            if self.track_loops and visited.count(next_node) >= 2:
                loop_info = {
                    'detected_at_idx': int(curr),
                    'detected_at_id': str(idx_to_id[curr]),
                    'target_idx': int(next_node),
                    'target_id': str(idx_to_id[next_node]),
                    'prior_hops': [int(i) for i, n in enumerate(visited) if n == next_node],
                    'hop_count': int(hop_count),
                    'port_selected': int(port_selected)
                }
                if self.terminate_loops:
                    break
            
            ingress_node = curr
            curr = next_node
            visited.append(curr)
            hop_count += 1

        avg_inf_us = total_inf_time_us / max(1, inf_hops_count) if inf_hops_count > 0 else 0.0
        if hop_decisions:
            for n_id, d_list in hop_decisions.items():
                for d in d_list:
                    d['avg_inf_us'] = avg_inf_us

        desc = self._format_desc(snap_data, visited, opt_path, dst_idx, loop_info=loop_info, avg_inf_us=avg_inf_us, reactive_path=reactive_path)

        return {
            'snap_data': snap_data,
            'visited_indices': visited,
            'opt_indices': opt_path,
            'reactive_indices': reactive_path,
            'idx_to_id': idx_to_id,
            'snap_idx': snap_idx,
            'failed_edges': list(failed_set),
            'model_used_nodes': model_used_nodes,
            'label': f"Snapshot {snap_idx}",
            'desc': desc,
            'hop_decisions': hop_decisions,
            'loop_info': loop_info,
            'avg_inf_us': avg_inf_us
        }

    def _build_hop_decision(self, hop_count, curr_node_id, dst_node_id, routing_mode,
                            selection_type, port_selected, hop_inf_us, table_port,
                            neighbors, idx_to_id, if_states, raw_logits,
                            probabilities, mask_reasons, max_degree, optimal_port=None, reactive_port=None):
        """Constructs a serializable dictionary of hop routing decisions & interface port status."""
        has_drop_class = (raw_logits is not None and len(raw_logits) > max_degree)
        selected_nbr_name = idx_to_id[neighbors[port_selected]] if port_selected < len(neighbors) else (
            'EXPLICIT DROP' if has_drop_class and port_selected == max_degree else ('PHYSICAL DROP' if port_selected >= max_degree else 'N/A')
        )
        table_nbr_name = idx_to_id[neighbors[table_port]] if (table_port is not None and table_port < len(neighbors)) else (
            'EXPLICIT DROP' if has_drop_class and table_port == max_degree else 'N/A'
        )
        table_status = (
            'UP' if (table_port < len(if_states) and if_states[table_port] == 1) else 'DOWN'
        ) if (table_port is not None and table_port < len(neighbors)) else 'N/A'

        opt_nbr_name = idx_to_id[neighbors[optimal_port]] if (optimal_port is not None and optimal_port < len(neighbors)) else (
            'EXPLICIT DROP' if has_drop_class and optimal_port == max_degree else 'N/A'
        )
        opt_status = (
            'UP' if (optimal_port < len(if_states) and if_states[optimal_port] == 1) else 'DOWN'
        ) if (optimal_port is not None and optimal_port < len(neighbors)) else 'N/A'

        react_nbr_name = idx_to_id[neighbors[reactive_port]] if (reactive_port is not None and reactive_port < len(neighbors)) else (
            'EXPLICIT DROP' if has_drop_class and reactive_port == max_degree else 'N/A'
        )
        react_status = (
            'UP' if (reactive_port < len(if_states) and if_states[reactive_port] == 1) else 'DOWN'
        ) if (reactive_port is not None and reactive_port < len(neighbors)) else 'N/A'

        ports_info = []
        num_display_ports = len(raw_logits) if raw_logits is not None else max_degree
        for p in range(num_display_ports):
            is_optimal = (optimal_port is not None and p == optimal_port)
            is_reactive = (reactive_port is not None and p == reactive_port)
            if p < max_degree:
                if p < len(neighbors):
                    nbr_id = idx_to_id[neighbors[p]]
                    link_status = 'UP' if (p < len(if_states) and if_states[p] == 1) else 'DOWN'
                    raw_l = f"{raw_logits[p]:+.3f}" if raw_logits is not None else "N/A"
                    prob_s = f"{probabilities[p]:5.1f}%" if probabilities is not None else "N/A"
                    mask_r = mask_reasons[p] if (mask_reasons and p < len(mask_reasons)) else ""
                    is_selected = (p == port_selected)
                    is_table = (table_port is not None and p == table_port)
                else:
                    nbr_id = 'N/A'
                    link_status = 'N/A'
                    raw_l = f"{raw_logits[p]:+.3f}" if raw_logits is not None else "N/A"
                    prob_s = f"{probabilities[p]:5.1f}%" if probabilities is not None else "N/A"
                    mask_r = "[UNUSED PORT]"
                    is_selected = (p == port_selected)
                    is_table = False
            else:
                # Port 8: Explicit Drop (only for legacy 9-class checkpoints)
                nbr_id = 'EXPLICIT DROP'
                link_status = 'N/A'
                raw_l = f"{raw_logits[p]:+.3f}" if raw_logits is not None else "N/A"
                prob_s = f"{probabilities[p]:5.1f}%" if probabilities is not None else "N/A"
                mask_r = ""
                is_selected = (port_selected == p)
                is_table = (table_port == p)

            status_tag = ""
            if is_selected:
                status_tag = f"[SELECTED: {selection_type}]"
            elif mask_r:
                status_tag = mask_r
            if is_table and not is_selected:
                if status_tag:
                    status_tag += " [TABLE TARGET]"
                else:
                    status_tag = "[TABLE TARGET]"

            if is_optimal:
                if status_tag:
                    status_tag += " [GLOBAL ORACLE CHOICE]"
                else:
                    status_tag = "[GLOBAL ORACLE CHOICE]"

            if is_reactive:
                if status_tag:
                    status_tag += " [LOCAL DIJKSTRA CHOICE]"
                else:
                    status_tag = "[LOCAL DIJKSTRA CHOICE]"

            ports_info.append({
                'port': int(p),
                'neighbor': str(nbr_id),
                'neighbor_id': str(nbr_id),
                'status': str(link_status),
                'is_active': bool(link_status == 'UP'),
                'raw_logit': str(raw_l),
                'logit': str(raw_l),
                'prob': str(prob_s),
                'action': str(status_tag),
                'is_selected': bool(is_selected),
                'is_table': bool(is_table),
                'is_optimal': bool(is_optimal),
                'is_oracle': bool(is_optimal),
                'is_reactive': bool(is_reactive),
                'is_local_dijkstra': bool(is_reactive)
            })

        table_info = "N/A"
        if table_port is not None:
            if table_port < len(neighbors):
                table_info = f"Port {table_port} ({table_nbr_name}) [{table_status}]"
            elif table_port == max_degree:
                table_info = "Port 8 (EXPLICIT DROP)" if has_drop_class else "NO ROUTE (PHYSICAL DROP)"

        optimal_info = None
        if optimal_port is not None:
            if optimal_port < len(neighbors):
                optimal_info = f"Port {optimal_port} ({opt_nbr_name}) [{opt_status}]"
            elif optimal_port == max_degree:
                optimal_info = "Port 8 (EXPLICIT DROP)" if has_drop_class else "NO ROUTE (PHYSICAL DROP)"

        reactive_info = None
        if reactive_port is not None:
            if reactive_port < len(neighbors):
                reactive_info = f"Port {reactive_port} ({react_nbr_name}) [{react_status}]"
            elif reactive_port == max_degree:
                reactive_info = "Port 8 (EXPLICIT DROP)" if has_drop_class else "NO ROUTE (PHYSICAL DROP)"

        return {
            'hop_count': int(hop_count),
            'curr': str(curr_node_id),
            'dst': str(dst_node_id),
            'mode': str(routing_mode),
            'selection_type': str(selection_type),
            'port_selected': int(port_selected),
            'selected_neighbor': str(selected_nbr_name),
            'hop_inf_us': float(hop_inf_us),
            'table_port': int(table_port) if table_port is not None else None,
            'table_neighbor': str(table_nbr_name),
            'table_status': str(table_status),
            'table_info': str(table_info),
            'optimal_port': int(optimal_port) if optimal_port is not None else None,
            'optimal_neighbor': str(opt_nbr_name) if optimal_port is not None else None,
            'optimal_status': str(opt_status) if optimal_port is not None else None,
            'optimal_info': optimal_info,
            'oracle_port': int(optimal_port) if optimal_port is not None else None,
            'oracle_neighbor': str(opt_nbr_name) if optimal_port is not None else None,
            'oracle_status': str(opt_status) if optimal_port is not None else None,
            'oracle_info': optimal_info,
            'reactive_port': int(reactive_port) if reactive_port is not None else None,
            'reactive_neighbor': str(react_nbr_name) if reactive_port is not None else None,
            'reactive_status': str(react_status) if reactive_port is not None else None,
            'reactive_info': reactive_info,
            'local_dijkstra_port': int(reactive_port) if reactive_port is not None else None,
            'local_dijkstra_neighbor': str(react_nbr_name) if reactive_port is not None else None,
            'local_dijkstra_status': str(react_status) if reactive_port is not None else None,
            'local_dijkstra_info': reactive_info,
            'ports': ports_info
        }

    def _export_session_html(self, snap_data, visited, opt_p, idx_to_id, export_html, snap_idx, failed_set, current_mode, model_used_nodes, multi_snap=False, num_snaps=None, src_idx=None, dst_idx=None, hop_decisions=None, loop_info=None, avg_inf_us=None, reactive_p=None):
        if not export_html:
            return
        if avg_inf_us is not None and hop_decisions:
            for n_id, d_list in hop_decisions.items():
                for d in d_list:
                    d['avg_inf_us'] = avg_inf_us

        if multi_snap and len(self.dataset) > 1:
            if num_snaps is None and len(self.dataset) > 20:
                print("ℹ️ Note: --num-snaps not specified. Generating 20 snapshots for responsive browser 3D rendering (use --num-snaps N to change).")
                num_eval = 20
            else:
                num_eval = min(num_snaps or len(self.dataset), len(self.dataset))
            src_name = idx_to_id.get(src_idx, str(src_idx))
            dst_name = idx_to_id.get(dst_idx, str(dst_idx))
            print(f"\nEvaluating route '{src_name}' → '{dst_name}' across {num_eval} snapshots for multi-snapshot slider...")
            frames = []
            try:
                from tqdm import tqdm
                snap_iter = tqdm(range(num_eval), desc="Simulating snapshots", unit="snap")
            except ImportError:
                snap_iter = range(num_eval)

            for s_i in snap_iter:
                if s_i == snap_idx:
                    # Exactly match interactive session for this snapshot (including any user-injected failures)
                    desc = self._format_desc(snap_data, visited, opt_p, dst_idx, loop_info=loop_info, avg_inf_us=avg_inf_us, reactive_path=reactive_p)

                    frames.append({
                        'snap_data': snap_data,
                        'visited_indices': visited,
                        'opt_indices': opt_p,
                        'reactive_indices': reactive_p,
                        'idx_to_id': idx_to_id,
                        'snap_idx': snap_idx,
                        'failed_edges': list(failed_set),
                        'model_used_nodes': model_used_nodes,
                        'label': f"Snapshot {snap_idx}",
                        'desc': desc,
                        'hop_decisions': hop_decisions or {},
                        'loop_info': loop_info,
                        'avg_inf_us': avg_inf_us
                    })
                else:
                    f = self.simulate_path_for_snapshot(s_i, src_name, dst_name, routing_mode=current_mode)
                    frames.append(f)
            export_route_html(frames=frames, output_path=export_html, model_name=self.model_name, dataset_name=self.dataset_name, snap_idx=snap_idx, routing_mode=current_mode)
        else:
            export_route_html(snap_data, visited, opt_p, idx_to_id, export_html, model_name=self.model_name, dataset_name=self.dataset_name, snap_idx=snap_idx, failed_edges=failed_set, routing_mode=current_mode, model_used_nodes=model_used_nodes, hop_decisions=hop_decisions, loop_info=loop_info, avg_inf_us=avg_inf_us, reactive_indices=reactive_p)

    def run_interactive_session(self, snap_idx=0, src=None, dst=None, auto_play=False, delay=0.5, export_html=None, multi_snap=False, num_snaps=None):
        """Runs the interactive hop-by-hop simulator loop for a selected route."""
        if multi_snap and not export_html:
            export_html = "route.html"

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
        coords_m = snap_data.x[:, :3] * self._coord_scale(snap_data)  # Denormalize XYZ coordinates to meters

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
        hop_decisions = {}
        loop_info = None
        current_auto = True if multi_snap else auto_play
        current_delay = 0.0 if multi_snap else delay
        total_inf_time_us = 0.0
        inf_hops_count = 0

        print("\n" + "="*75)
        print("          IPA INTERACTIVE HOP-BY-HOP ROUTING SIMULATOR")
        print("="*75)
        if not multi_snap:
            print(f"Snapshot Index: {snap_idx} | Total Satellites: {num_nodes} | Mode: {current_mode}")
        else:
            print(f"Total Satellites: {num_nodes} | Mode: {current_mode}")
        print(f"Source Node:      {idx_to_id[src_idx]} (idx: {src_idx})")
        print(f"Destination Node: {idx_to_id[dst_idx]} (idx: {dst_idx})")
        try:
            active_g = get_active_graph()
            opt_path = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
            if not multi_snap and opt_path:
                opt_dist_km = sum(active_g[u][v]['weight'] for u, v in zip(opt_path[:-1], opt_path[1:])) / 1000.0
                opt_latency_ms = (opt_dist_km * 1000.0 / 299792458.0) * 1000.0
                print(f"Global Oracle Path:  {len(opt_path)-1} hops ({opt_dist_km:.1f} km, {opt_latency_ms:.2f} ms latency)")
                print(f"  Path: {' -> '.join([idx_to_id[n] for n in opt_path])}")
            elif not multi_snap:
                print("Global Oracle Path:  N/A (Graph Disconnected)")
        except Exception:
            active_g = get_active_graph()
            opt_path = []
            if not multi_snap:
                print("Global Oracle Path:  N/A (Graph Disconnected)")

        try:
            from satellite_simulator.src.routing import RoutingSolver
            solver = RoutingSolver()
        except ImportError:
            try:
                from src.routing import RoutingSolver
                solver = RoutingSolver()
            except ImportError:
                solver = None

        gs_nodes_set = set(gs_indices)
        reactive_path = solver.solve_reactive_dijkstra_path(full_topo_graph, failed_set, src_idx, dst_idx, max_ttl=self.max_hops, allow_gs_relays=self.allow_gs_relays, gs_nodes=gs_nodes_set, loop_mode=self.loop_mode) if solver else []
        if not multi_snap and reactive_path and reactive_path[-1] == dst_idx:
            react_dist_km = sum(full_topo_graph[u][v]['weight'] for u, v in zip(reactive_path[:-1], reactive_path[1:])) / 1000.0
            react_latency_ms = (react_dist_km * 1000.0 / 299792458.0) * 1000.0
            print(f"Local Oracle Path: {len(reactive_path)-1} hops ({react_dist_km:.1f} km, {react_latency_ms:.2f} ms latency)")
            print(f"  Path: {' -> '.join([idx_to_id[n] for n in reactive_path])}")
        elif not multi_snap:
            print("Local Oracle Path: N/A (Failed or Dropped)")
        print("="*75 + "\n")

        while True:
            # Check Destination Arrival
            if curr == dst_idx:
                avg_inf_us = total_inf_time_us / max(1, inf_hops_count)
                
                sim_dist_m = sum(full_topo_graph[u][v]['weight'] for u, v in zip(visited[:-1], visited[1:])) if len(visited) > 1 else 0.0
                sim_dist_km = sim_dist_m / 1000.0
                sim_latency_ms = (sim_dist_m / 299792458.0) * 1000.0

                if not multi_snap:
                    print("\n" + "*"*75)
                    print(f"🎉 SUCCESS! Destination '{idx_to_id[dst_idx]}' reached in {hop_count} hops.")
                    print(f"    Total Path Distance:       {sim_dist_km:.1f} km ({sim_latency_ms:.2f} ms propagation delay)")
                    if getattr(self, "isolated_latency_us", None) is not None:
                        iso_med, iso_p95 = self.isolated_latency_us
                        print(f"    Model Latency (isolated):  {iso_med:.2f} μs median (p95 {iso_p95:.2f} μs) [CPU, 1 thread]")
                    print(f"    Avg Call Time (in-situ):   {avg_inf_us:.2f} μs per model invocation")
                    try:
                        active_g = get_active_graph()
                        opt_p = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
                        opt_len = len(opt_p) - 1
                        opt_dist_m = sum(active_g[u][v]['weight'] for u, v in zip(opt_p[:-1], opt_p[1:]))
                        opt_dist_km = opt_dist_m / 1000.0
                        opt_latency_ms = (opt_dist_m / 299792458.0) * 1000.0
                        hop_stretch = float(hop_count) / float(opt_len) if opt_len > 0 else 1.0
                        dist_stretch = sim_dist_m / opt_dist_m if opt_dist_m > 0 else 1.0

                        print(f"    Global Oracle:  {opt_len} hops ({opt_dist_km:.1f} km, {opt_latency_ms:.2f} ms)")
                        print(f"      Hop Count Stretch:       {hop_stretch:.3f}x ({hop_count}/{opt_len} hops)")
                        print(f"      Path Distance Stretch:   {dist_stretch:.3f}x ({sim_dist_km:.1f} km / {opt_dist_km:.1f} km)")
                    except Exception:
                        pass

                    if reactive_path and reactive_path[-1] == dst_idx:
                        react_len = len(reactive_path) - 1
                        react_dist_m = sum(full_topo_graph[u][v]['weight'] for u, v in zip(reactive_path[:-1], reactive_path[1:]))
                        react_dist_km = react_dist_m / 1000.0
                        react_latency_ms = (react_dist_m / 299792458.0) * 1000.0
                        react_hop_stretch = float(hop_count) / float(react_len) if react_len > 0 else 1.0
                        react_dist_stretch = sim_dist_m / react_dist_m if react_dist_m > 0 else 1.0

                        print(f"    Local Oracle: {react_len} hops ({react_dist_km:.1f} km, {react_latency_ms:.2f} ms)")
                        print(f"      Hop Count Stretch:       {react_hop_stretch:.3f}x ({hop_count}/{react_len} hops)")
                        print(f"      Path Distance Stretch:   {react_dist_stretch:.3f}x ({sim_dist_km:.1f} km / {react_dist_km:.1f} km)")
                    print("*"*75 + "\n")

                if export_html:
                    try:
                        active_g = get_active_graph()
                        opt_p = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
                    except Exception:
                        opt_p = []
                    self._export_session_html(snap_data, visited, opt_p, idx_to_id, export_html, snap_idx, failed_set, current_mode, model_used_nodes, multi_snap=multi_snap, num_snaps=num_snaps, src_idx=src_idx, dst_idx=dst_idx, hop_decisions=hop_decisions, loop_info=None, avg_inf_us=avg_inf_us, reactive_p=reactive_path)
                break

            # Determine neighbors from full topology in canonical port order.
            neighbors = sorted(full_topo_graph.neighbors(curr), key=lambda nbr: idx_to_id[nbr])

            # Extract Interface States
            if_states = []
            for nbr in neighbors[:self.max_degree]:
                if frozenset({curr, nbr}) in failed_set:
                    if_states.append(0)  # Broken link
                else:
                    if_states.append(1)  # Active link
            if len(if_states) < self.max_degree:
                if_states += [0] * (self.max_degree - len(if_states))

            inp_tensor, feat_vector_list, ingress_port = self._compute_input_tensor(
                snap_data, curr, dst_idx, ingress_node, neighbors, if_states, coords_m
            )
            ingress_norm = float(ingress_port + 1) / float(self.max_degree + 1)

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
                    raw_logits = self.pytorch_model(snap_data.x.to(self.device), snap_data.edge_index.to(self.device), curr_t, dst_t, hop_x=inp_tensor.to(self.device))[0].cpu().numpy()
            else:
                with torch.no_grad():
                    raw_logits = self.pytorch_model(inp_tensor.to(self.device))[0].cpu().numpy()
            if not self.use_onnx and self.device.type == 'cuda':
                torch.cuda.synchronize()
            t_inf_end = time.perf_counter()

            # Apply Data Plane Masking
            masked_logits = raw_logits.copy()
            mask_reasons = [""] * len(raw_logits)

            # Mask Ingress Port (Split-Horizon)
            if ingress_port >= 0 and ingress_port < self.max_degree:
                masked_logits[ingress_port] = -float('inf')
                mask_reasons[ingress_port] = "[MASKED: INGRESS SPLIT-HORIZON]"

            # Apply Soft Logit Penalty for Visited Nodes (Full path visit-count decay)
            if self.apply_loop_penalty:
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
                has_drop_class = (len(raw_logits) > self.max_degree)
                port_selected = self.max_degree
                selection_type = "EXPLICIT DROP" if has_drop_class else "PHYSICAL DROP"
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
            else:
                port_selected = table_port
                selection_type = "MATCH-ACTION TABLE ROUTE"

            # The model is evaluated on every hop to render probabilities, even
            # when the match-action table supplies the routing decision. Count
            # and time every invocation so the displayed value is real.
            total_inf_time_us += hop_inf_us
            inf_hops_count += 1

            optimal_port = None
            if opt_path and curr in opt_path:
                opt_indices = [i for i, n in enumerate(opt_path) if n == curr and i < len(opt_path) - 1]
                if opt_indices:
                    best_i = min(opt_indices, key=lambda i: abs(i - hop_count))
                    opt_nbr = opt_path[best_i + 1]
                    if opt_nbr in neighbors:
                        optimal_port = neighbors.index(opt_nbr)

            reactive_port = None
            if reactive_path and curr in reactive_path:
                react_indices = [i for i, n in enumerate(reactive_path) if n == curr and i < len(reactive_path) - 1]
                if react_indices:
                    best_i = min(react_indices, key=lambda i: abs(i - hop_count))
                    react_nbr = reactive_path[best_i + 1]
                    if react_nbr in neighbors:
                        reactive_port = neighbors.index(react_nbr)

            dec = self._build_hop_decision(
                hop_count=hop_count,
                curr_node_id=idx_to_id[curr],
                dst_node_id=idx_to_id[dst_idx],
                routing_mode=current_mode,
                selection_type=selection_type,
                port_selected=port_selected,
                hop_inf_us=hop_inf_us,
                table_port=table_port,
                neighbors=neighbors,
                idx_to_id=idx_to_id,
                if_states=if_states,
                raw_logits=raw_logits,
                probabilities=probabilities,
                mask_reasons=mask_reasons,
                max_degree=self.max_degree,
                optimal_port=optimal_port,
                reactive_port=reactive_port
            )
            curr_node_str = idx_to_id[curr]
            if curr_node_str not in hop_decisions:
                hop_decisions[curr_node_str] = []
            hop_decisions[curr_node_str].append(dec)

            # Print Hop Dashboard Panel (suppressed when multi_snap is active)
            if not multi_snap:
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
                    table_port=table_port,
                    optimal_port=optimal_port,
                    reactive_port=reactive_port
                )

            # Check Termination Conditions (Packet Drop, TTL Exceeded, or Loop Detected)
            is_loop = False
            if self.track_loops and port_selected < len(neighbors) and visited.count(neighbors[port_selected]) >= 2:
                is_loop = self.terminate_loops
                target_node = neighbors[port_selected]
                loop_info = {
                    'detected_at_idx': int(curr),
                    'detected_at_id': str(idx_to_id[curr]),
                    'target_idx': int(target_node),
                    'target_id': str(idx_to_id[target_node]),
                    'prior_hops': [int(i) for i, n in enumerate(visited) if n == target_node],
                    'hop_count': int(hop_count),
                    'port_selected': int(port_selected)
                }

            if port_selected == self.max_degree or ttl_remaining <= 0 or is_loop:
                if not multi_snap:
                    if port_selected == self.max_degree:
                        print("\n" + "!"*75)
                        print(f"🛑 PACKET DROPPED at Hop {hop_count} on Node '{idx_to_id[curr]}'. No viable forwarding port available.")
                        print("!"*75 + "\n")
                    elif ttl_remaining <= 0:
                        print("\n" + "!"*75)
                        print(f"⏱️ TTL EXCEEDED (Max Hops {self.max_hops} reached). Packet dropped.")
                        print("!"*75 + "\n")
                    elif is_loop:
                        print("\n" + "!"*75)
                        print(f"🔄 ROUTING LOOP DETECTED! Next node was visited multiple times.")
                        print("!"*75 + "\n")

                if export_html:
                    curr_avg_inf_us = total_inf_time_us / max(1, inf_hops_count) if inf_hops_count > 0 else 0.0
                    try:
                        active_g = get_active_graph()
                        opt_p = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
                    except Exception:
                        opt_p = []
                    self._export_session_html(snap_data, visited, opt_p, idx_to_id, export_html, snap_idx, failed_set, current_mode, model_used_nodes, multi_snap=multi_snap, num_snaps=num_snaps, src_idx=src_idx, dst_idx=dst_idx, hop_decisions=hop_decisions, loop_info=loop_info, avg_inf_us=curr_avg_inf_us, reactive_p=reactive_path)
                break

            next_node = neighbors[port_selected]

            # Handle Controls / User Prompts
            if current_auto:
                if current_delay > 0:
                    time.sleep(current_delay)
                user_cmd = ""
            else:
                prompt_msg = "\n[Commands: Enter (step) | a (auto) | t (routing table) | f (fail port) | m (change mode) | v (input vector) | r (reset) | q (quit)] > "
                user_cmd = input(prompt_msg).strip().lower()

            if user_cmd == 'q' or user_cmd == 'quit':
                print("Exiting interactive simulator.")
                if export_html:
                    curr_avg_inf_us = total_inf_time_us / max(1, inf_hops_count) if inf_hops_count > 0 else 0.0
                    try:
                        active_g = get_active_graph()
                        opt_p = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
                    except Exception:
                        opt_p = []
                    self._export_session_html(snap_data, visited, opt_p, idx_to_id, export_html, snap_idx, failed_set, current_mode, model_used_nodes, multi_snap=multi_snap, num_snaps=num_snaps, src_idx=src_idx, dst_idx=dst_idx, hop_decisions=hop_decisions, loop_info=loop_info, avg_inf_us=curr_avg_inf_us, reactive_p=reactive_path)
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
                hop_decisions = {}
                loop_info = None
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
                        try:
                            active_g = get_active_graph()
                            opt_path = nx.dijkstra_path(active_g, src_idx, dst_idx, weight='weight')
                        except Exception:
                            opt_path = []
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
                          routing_mode="loose_pif", sticky_model_active=False, table_port=None, optimal_port=None, reactive_port=None):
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

        opt_info = None
        if optimal_port is not None:
            if optimal_port < len(neighbors):
                opt_nbr_name = idx_to_id[neighbors[optimal_port]]
                st_opt = "\033[1;32mUP\033[1;33m" if (optimal_port < len(if_states) and if_states[optimal_port] == 1) else "\033[1;31mDOWN\033[1;33m"
                opt_info = f"Port {optimal_port} ({opt_nbr_name}) [{st_opt}]"
            elif optimal_port == max_degree:
                opt_info = "Port 8 (EXPLICIT DROP)"

        react_info = None
        if reactive_port is not None:
            if reactive_port < len(neighbors):
                react_nbr_name = idx_to_id[neighbors[reactive_port]]
                st_react = "\033[1;32mUP\033[38;5;208m" if (reactive_port < len(if_states) and if_states[reactive_port] == 1) else "\033[1;31mDOWN\033[38;5;208m"
                react_info = f"Port {reactive_port} ({react_nbr_name}) [{st_react}]"
            elif reactive_port == max_degree:
                react_info = "Port 8 (EXPLICIT DROP)"

        print("-" * 88)
        print(f"HOP {hop_count:02d} | Current Node: \033[1;36m{curr_node_id}\033[0m (idx: {curr_idx}) -> Target: \033[1;33m{dst_node_id}\033[0m (idx: {dst_idx})")
        header_line = f"Mode: \033[1;34m{mode_str}\033[0m | Table Route Target: \033[1;34m{tbl_info}\033[0m"
        if opt_info is not None:
            header_line += f" | Global Oracle Choice: \033[1;33m{opt_info}\033[0m"
        if react_info is not None:
            header_line += f" | Local Oracle: \033[38;5;208m{react_info}\033[0m"
        print(header_line)
        print(f"TTL Remaining: {ttl_remaining}/{self.max_hops}")
        latency_parts = []
        if getattr(self, "isolated_latency_us", None) is not None:
            latency_parts.append(f"Model latency (isolated): {self.isolated_latency_us[0]:.2f} μs")
        latency_parts.append(f"Call time (in-situ): \033[1;35m{hop_inf_us:.2f} μs\033[0m ({inf_ms:.3f} ms)")
        print(" | ".join(latency_parts))
        print(f"Visited Path:  {' -> '.join(visited_history)}")
        print("-" * 88)
        print(f"{'Port':<6} {'Neighbor Node':<14} {'Link Status':<12} {'Raw Logit':<11} {'Masked Prob':<12} {'Action Status'}")
        print("-" * 88)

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

                if optimal_port is not None and p == optimal_port:
                    status_tag += " \033[1;33m[GLOBAL ORACLE CHOICE]\033[0m"

                if reactive_port is not None and p == reactive_port:
                    status_tag += " \033[38;5;208m[LOCAL DIJKSTRA CHOICE]\033[0m"

                print(f"Port {p:<1}  {nbr_id:<14} {st_str:<21} {raw_l:<11} {prob_s:<12} {status_tag}")
            else:
                raw_l = f"{raw_logits[p]:+.3f}"
                prob_s = f"{probabilities[p]:5.1f}%"
                status_tag = "[UNUSED PORT]"
                if optimal_port is not None and p == optimal_port:
                    status_tag += " \033[1;33m[GLOBAL ORACLE CHOICE]\033[0m"
                if reactive_port is not None and p == reactive_port:
                    status_tag += " \033[38;5;208m[LOCAL DIJKSTRA CHOICE]\033[0m"
                print(f"Port {p:<1}  {'N/A':<14} {'N/A':<21} {raw_l:<11} {prob_s:<12} {status_tag}")

        # DROP Class (Port 8) - only if model has 9 classes
        if max_degree < len(raw_logits):
            drop_raw = f"{raw_logits[max_degree]:+.3f}"
            drop_prob = f"{probabilities[max_degree]:5.1f}%"
            drop_tag = "\033[1;31m[SELECTED: EXPLICIT DROP]\033[0m" if port_selected == max_degree else ""
            if table_port == max_degree and port_selected != max_degree:
                drop_tag += " \033[1;34m[TABLE TARGET]\033[0m"
            if optimal_port == max_degree:
                drop_tag += " \033[1;33m[GLOBAL ORACLE CHOICE]\033[0m"
            if reactive_port == max_degree:
                drop_tag += " \033[38;5;208m[LOCAL DIJKSTRA CHOICE]\033[0m"
            print(f"Port 8  {'EXPLICIT DROP':<14} {'N/A':<21} {drop_raw:<11} {drop_prob:<12} {drop_tag}")
        print("-" * 88)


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
            
        # Solid 3D pyramid arrowhead (55 km length, 60% along segment)
        tip = p1 + 0.60 * vec
        w_len = 55000.0    # fixed length (55 km)
        w_width = 18000.0  # fixed width (18 km)
        if w_len > 0.28 * L:
            w_len = 0.28 * L
            w_width = 0.09 * L
        base = tip - w_len * e1
        
        v0 = tip
        v1 = base + w_width * e2
        v2 = base - w_width * e2
        v3 = base + 0.5 * w_width * e3
        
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


def export_route_html(snap_data=None, visited_indices=None, opt_indices=None, idx_to_id=None, output_path="route.html", model_name=None, dataset_name=None, snap_idx=0, failed_edges=None, routing_mode=None, model_used_nodes=None, *, frames=None, reactive_indices=None, **kwargs):
    """Exports interactive Plotly 3D HTML visualization using the unified shared visualization engine."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    default_out_dir = os.path.join(project_root, "html_visualizations")
    
    if not os.path.isabs(output_path) and os.path.dirname(output_path) == "":
        output_path = os.path.join(default_out_dir, output_path)

    try:
        from src.visualization import export_route_html as _export_route_html
    except ImportError:
        from satellite_simulator.src.visualization import export_route_html as _export_route_html

    return _export_route_html(
        snap_data=snap_data,
        visited_indices=visited_indices,
        opt_indices=opt_indices,
        idx_to_id=idx_to_id,
        output_path=output_path,
        model_name=model_name,
        dataset_name=dataset_name,
        snap_idx=snap_idx,
        failed_edges=failed_edges,
        routing_mode=routing_mode,
        model_used_nodes=model_used_nodes,
        frames=frames,
        reactive_indices=reactive_indices,
        **kwargs
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Interactive Hop-by-Hop IPA Packet Routing Simulator.",
        epilog=(
            "examples:\n"
            "  # Follow a single route step by step and export the 3D HTML view.\n"
            "  python interactive_simulator.py -m checkpoints/student.pt -d data_960s --src gs_1 --dst London\n"
            "\n"
            "  # Auto-play the route quickly without opening the visualization.\n"
            "  python interactive_simulator.py -m checkpoints/student.pt -d data_960s --src 12 --dst 987 --auto --delay 0.1 --no-viz\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    input_group = parser.add_argument_group("input")
    route_group = parser.add_argument_group("route")
    play_group = parser.add_argument_group("playback")
    viz_group = parser.add_argument_group("visualization")

    input_group.add_argument("--model-path", "--model", "-m", type=str, required=True, help="Path to Student PyTorch model checkpoint (.pt) or ONNX model file (.onnx).")
    input_group.add_argument("--dir", "--data", "--dataset", "-d", type=str, required=True, help="Directory containing dataset files.")
    input_group.add_argument("--run-idx", "--run", type=int, default=0, help="Run index to load from multi-run dataset directory (default: 0).")
    input_group.add_argument("--snap-idx", "-t", type=int, default=0, help="Snapshot index in dataset to simulate (default: 0).")

    route_group.add_argument("--src", type=str, default=None, help="Source satellite / node ID or index (default: None, auto-select the first connected ground station).")
    route_group.add_argument("--dst", type=str, default=None, help="Destination satellite / node ID or index (default: None, auto-select a connected ground station).")
    route_group.add_argument("--routing-mode", "--mode", type=str, choices=["loose_pif", "strict_pif", "full_ipa"], default="loose_pif", help="Routing mode: 'loose_pif' (default, Proactive to IPA Fallback), 'strict_pif' (sticky fallback to NN model), or 'full_ipa' (always use NN model).")
    route_group.add_argument("--max-hops", "--ttl", type=int, default=100, help="Maximum TTL/hops for packet walk (default: 100).")
    route_group.add_argument("--allow-gs-relays", action=argparse.BooleanOptionalAction, default=False, help="Allow ground stations to act as intermediate relay hops (default: False).")
    route_group.add_argument("--loop-mode", type=str, default="off", choices=["off", "observe", "avoid", "terminate"], help="Loop handling: 'off' = stateless (no path history, no loop metric; default), 'observe' = stateless routing with loop metrics, 'avoid' = visited-node logit penalty, 'terminate' = penalty plus route termination.")
    route_group.add_argument("--detect-loops", action="store_true", default=False, help=argparse.SUPPRESS)

    play_group.add_argument("--auto", action="store_true", help="Auto-play route walk to completion (default: False).")
    play_group.add_argument("--delay", type=float, default=0.5, help="Delay in seconds between steps during auto-play (default: 0.5).")

    viz_group.add_argument("--visualization", "--viz", "--export-html", "--html", dest="visualization", type=str, nargs='?', const="route.html", default="route.html", help="Generate interactive 3D HTML visualization (default: 'route.html'). Pass a custom filename (e.g. --html test.html) or --no-visualization to skip.")
    viz_group.add_argument("--no-visualization", "--no-viz", "--no-html", dest="visualization", action="store_const", const=None, help="Skip generating HTML visualization.")
    viz_group.add_argument("--multi-snap", "--all-snaps", action="store_true", help="Evaluate route and export multi-snapshot slider in HTML visualization across dataset snapshots (default: False).")
    viz_group.add_argument("--num-snaps", type=int, default=None, help="Number of snapshots to simulate for multi-snapshot slider (default: all available snapshots).")

    args = parser.parse_args()

    if args.detect_loops:
        args.loop_mode = "terminate"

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
        from ml_model.src.model import GCNRouter, ResGATRouter
    except ImportError:
        try:
            from src.dataset import SatelliteDataset, collate_snapshots
            from src.student_model import MLPRouter
            from src.model import GCNRouter, ResGATRouter
        except ImportError:
            from dataset import SatelliteDataset, collate_snapshots
            from student_model import MLPRouter
            from model import GCNRouter, ResGATRouter

    try:
        import onnxruntime as ort
        ORT_AVAILABLE = True
    except ImportError:
        ORT_AVAILABLE = False

    simulator = InteractiveRoutingSimulator(
        dataset_dir=args.dir,
        model_path=args.model_path,
        max_hops=args.max_hops,
        snap_idx=args.snap_idx,
        run_idx=args.run_idx,
        routing_mode=args.routing_mode,
        allow_gs_relays=args.allow_gs_relays,
        loop_mode=args.loop_mode
    )

    export_html_target = args.visualization
    if args.multi_snap and not export_html_target:
        export_html_target = "route.html"

    simulator.run_interactive_session(
        snap_idx=args.snap_idx,
        src=args.src,
        dst=args.dst,
        auto_play=args.auto,
        delay=args.delay,
        export_html=export_html_target,
        multi_snap=args.multi_snap,
        num_snaps=args.num_snaps
    )
