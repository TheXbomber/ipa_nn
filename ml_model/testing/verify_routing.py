import os
import sys
import statistics

script_dir = os.path.dirname(os.path.abspath(__file__))
ml_model_dir = os.path.dirname(script_dir)
project_root = os.path.dirname(ml_model_dir)
sat_sim_dir = os.path.join(project_root, "satellite_simulator")
for p in [project_root, ml_model_dir, sat_sim_dir, script_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

_RoutingSolver = None
_routing_solver_checked = False

def get_routing_solver_cls():
    global _RoutingSolver, _routing_solver_checked
    if _routing_solver_checked:
        return _RoutingSolver
    _routing_solver_checked = True
    try:
        import importlib.util
        routing_py_path = os.path.join(project_root, "satellite_simulator", "src", "routing.py")
        if os.path.exists(routing_py_path):
            _spec = importlib.util.spec_from_file_location("sat_routing_solver", routing_py_path)
            _mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
            _RoutingSolver = getattr(_mod, "RoutingSolver", None)
    except Exception as e:
        _RoutingSolver = None
        print(f"Warning: could not import RoutingSolver ({e}); Local Oracle (per-hop Dijkstra) baselines will be unavailable.", flush=True)
    return _RoutingSolver

def get_snapshot_eval_cache(data, target_dst_idx=None, max_routes_per_snap=None, max_degree=8, use_cache=True):
    # The cache includes route pairs and tables, which depend on the target and
    # route cap. Reuse it only for the same request; otherwise a later call with
    # different arguments would silently evaluate the old pairs.
    cache_signature = (target_dst_idx, max_routes_per_snap, max_degree)
    if use_cache and hasattr(data, '_eval_cache'):
        cached = data._eval_cache
        if isinstance(cached, dict) and cached.get('signature') == cache_signature:
            return cached

    import torch
    import networkx as nx

    num_nodes = data.x.size(0)
    node_ids = getattr(data, 'node_ids', None)
    has_node_ids = (node_ids is not None and len(node_ids) == num_nodes)
    idx_to_id = {i: nid for i, nid in enumerate(node_ids)} if has_node_ids else {}

    active_g = nx.Graph()
    full_topo_graph = nx.Graph()
    active_g.add_nodes_from(range(num_nodes))
    full_topo_graph.add_nodes_from(range(num_nodes))
    coord_scale = float(getattr(data, 'effective_radius', 7e6))
    coords_m = data.x[:, :3] * coord_scale

    failed_edges_snap = getattr(data, 'failed_edges', [])
    failed_set_snap = set(frozenset(e) for e in failed_edges_snap)

    for u, v in data.edge_index.t().tolist():
        pu, pv = coords_m[u], coords_m[v]
        dist_m = float(torch.norm(pu - pv).item())
        active_g.add_edge(u, v, weight=dist_m)
        full_topo_graph.add_edge(u, v, weight=dist_m)

    for item in failed_edges_snap:
        if isinstance(item, (list, tuple, set, frozenset)) and len(item) == 2:
            u_idx, v_idx = list(item)
            if isinstance(u_idx, int) and isinstance(v_idx, int) and 0 <= u_idx < num_nodes and 0 <= v_idx < num_nodes:
                pu, pv = coords_m[u_idx], coords_m[v_idx]
                dist_m = float(torch.norm(pu - pv).item())
                full_topo_graph.add_edge(u_idx, v_idx, weight=dist_m)

    gs_nodes = [i for i in range(num_nodes) if (data.x[i, 3].item() == 0.0) or (has_node_ids and not idx_to_id[i].startswith("sat_"))]
    if target_dst_idx is not None:
        all_sources = gs_nodes if gs_nodes else list(range(num_nodes))
        distinct_pairs = [(src, target_dst_idx) for src in all_sources if src != target_dst_idx]
    else:
        distinct_pairs = [(gs1, gs2) for gs1 in gs_nodes for gs2 in gs_nodes if gs1 != gs2]

    if max_routes_per_snap is not None and max_routes_per_snap > 0:
        distinct_pairs = distinct_pairs[:max_routes_per_snap]

    g_sat_only = full_topo_graph.copy()
    for n in gs_nodes:
        if n in g_sat_only:
            g_sat_only.remove_node(n)

    # Canonical port order: lexicographic by node ID, matching RoutingSolver
    # and ml_model/src/dataset.py. Failed links stay in the list because their
    # physical ports still exist (and are masked via interface_states).
    neighbors_map = {}
    for source_node in range(num_nodes):
        raw_nbrs = list(full_topo_graph.neighbors(source_node))
        if has_node_ids:
            raw_nbrs.sort(key=lambda nbr: idx_to_id[nbr])
        else:
            raw_nbrs.sort()
        neighbors_map[source_node] = raw_nbrs

    sat_paths = {}
    for sat_node in g_sat_only.nodes():
        try:
            sat_paths[sat_node] = nx.single_source_dijkstra(g_sat_only, sat_node, weight='weight')
        except Exception:
            pass

    distinct_dsts = set(dst for _, dst in distinct_pairs)
    table_all = {d: {} for d in distinct_dsts}

    for dst in distinct_dsts:
        if dst in gs_nodes:
            gs_dst = dst
            gs_dst_sat_nbrs = [(nbr, full_topo_graph[gs_dst][nbr].get('weight', 1.0)) for nbr in full_topo_graph.neighbors(gs_dst) if nbr in g_sat_only]
            if not gs_dst_sat_nbrs:
                continue

            for sat_src in g_sat_only.nodes():
                if sat_src not in sat_paths:
                    table_all[gs_dst][sat_src] = None
                    continue

                if full_topo_graph.has_edge(sat_src, gs_dst):
                    nbrs = neighbors_map[sat_src]
                    if gs_dst in nbrs[:max_degree]:
                        table_all[gs_dst][sat_src] = nbrs.index(gs_dst)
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
                    if next_sat in nbrs[:max_degree]:
                        table_all[gs_dst][sat_src] = nbrs.index(next_sat)
                    else:
                        table_all[gs_dst][sat_src] = None
                else:
                    table_all[gs_dst][sat_src] = None

            for gs_src in gs_nodes:
                if gs_src == gs_dst:
                    continue
                gs_src_nbrs = [(nbr, full_topo_graph[gs_src][nbr].get('weight', 1.0)) for nbr in full_topo_graph.neighbors(gs_src) if nbr in g_sat_only]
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
                    if best_uplink_sat in nbrs[:max_degree]:
                        table_all[gs_dst][gs_src] = nbrs.index(best_uplink_sat)
                    else:
                        table_all[gs_dst][gs_src] = None

        else:
            sat_dst = dst
            for sat_src in g_sat_only.nodes():
                if sat_src == sat_dst:
                    table_all[sat_dst][sat_src] = None
                    continue
                if sat_src in sat_paths:
                    distances, paths = sat_paths[sat_src]
                    if sat_dst in paths and len(paths[sat_dst]) > 1:
                        next_sat = paths[sat_dst][1]
                        nbrs = neighbors_map[sat_src]
                        if next_sat in nbrs[:max_degree]:
                            table_all[sat_dst][sat_src] = nbrs.index(next_sat)
                        else:
                            table_all[sat_dst][sat_src] = None
                    else:
                        table_all[sat_dst][sat_src] = None

            for gs_src in gs_nodes:
                gs_src_nbrs = [(nbr, full_topo_graph[gs_src][nbr].get('weight', 1.0)) for nbr in full_topo_graph.neighbors(gs_src) if nbr in g_sat_only]
                best_d = float('inf')
                best_uplink_sat = None
                for u_sat, w_up in gs_src_nbrs:
                    if u_sat in sat_paths:
                        distances, _ = sat_paths[u_sat]
                        if sat_dst in distances:
                            tot = w_up + distances[sat_dst]
                            if tot < best_d:
                                best_d = tot
                                best_uplink_sat = u_sat
                if best_uplink_sat is not None:
                    nbrs = neighbors_map[gs_src]
                    if best_uplink_sat in nbrs[:max_degree]:
                        table_all[sat_dst][gs_src] = nbrs.index(best_uplink_sat)
                    else:
                        table_all[sat_dst][gs_src] = None

    eval_cache = {
        'active_g': active_g,
        'full_topo_graph': full_topo_graph,
        'table_all': table_all,
        'neighbors_map': neighbors_map,
        'distinct_pairs': distinct_pairs,
        'gs_nodes': gs_nodes,
        'failed_set_snap': failed_set_snap,
        'coord_scale': coord_scale,
        'signature': cache_signature,
        'oracle_paths': {},
        'reactive_paths': {}
    }
    if use_cache:
        data._eval_cache = eval_cache
    return eval_cache

def verify_dataset_routing(model, loader, device, max_hops=100, max_degree=8, routing_mode="loose_pif", target_destination=None, only_model_routes=False, eval_path_match=False, detect_loops=None, loop_mode="off", max_routes_per_snap=None, use_cache=True, mask_dead_ports=True, timing_warmup=10):
    import torch
    import math
    import time
    import networkx as nx
    from tqdm import tqdm
    try:
        from src.model import GCNRouter, ResGATRouter
    except ImportError:
        from model import GCNRouter, ResGATRouter

    # Loop handling modes:
    #   off       - stateless: no path history is used and no loop metric is reported (default).
    #   observe   - stateless routing, but the walker records loop events for reporting.
    #   avoid     - visited-node logit penalty, no route termination.
    #   terminate - visited-node penalty and route termination on loop.
    if loop_mode not in {"off", "observe", "avoid", "terminate"}:
        raise ValueError(f"Unknown loop_mode: {loop_mode!r}")
    if detect_loops is not None:  # Backwards compatibility with the old boolean flag.
        loop_mode = "terminate" if detect_loops else loop_mode
    apply_loop_penalty = loop_mode in {"avoid", "terminate"}
    terminate_loops = loop_mode == "terminate"
    track_loops = loop_mode != "off"

    model.eval()
    is_gcn = hasattr(model, 'conv1') or hasattr(model, 'convs') or isinstance(model, GCNRouter) or isinstance(model, ResGATRouter)
    solver_cls = get_routing_solver_cls()
    solver = solver_cls() if solver_cls is not None else None
    
    total_samples = 0
    correct_hops = 0
    
    total_simulated_routes = 0
    routes_with_model = 0
    total_model_hops = 0
    model_hops_per_route = []

    total_routes = 0
    successful_routes = 0
    reachable_routes = 0
    reachable_successful_routes = 0
    exact_path_matches = 0
    loop_routes = 0
    dropped_routes = 0
    ttl_exceeded_routes = 0
    path_stretches = []

    reactive_exact_path_matches = 0
    reactive_path_stretches = []

    total_inf_time_s = 0.0
    total_inf_hops = 0
    inf_times = []
    timed_inf_hops = 0
    warned_target_not_found = False

    mode_scope = " (ONLY routes using model decisions)" if only_model_routes else ""
    print(f"\nStarting IPA Path & Hop-Level Verification (Routing Mode: '{routing_mode}'{mode_scope}, Mask Dead Ports: {mask_dead_ports})...")
    
    with torch.no_grad():
        pbar = tqdm(loader, desc="Simulating Packet Walks", unit="snap", leave=False)
        for snap_idx, data in enumerate(pbar):
            if not hasattr(data, 'student_x') or data.student_x.size(0) == 0:
                continue
            data = data.to(device)
            num_nodes = data.x.size(0)
            if num_nodes < 2:
                continue

            node_ids = getattr(data, 'node_ids', None)
            has_node_ids = (node_ids is not None and len(node_ids) == num_nodes)
            idx_to_id = {i: nid for i, nid in enumerate(node_ids)} if has_node_ids else {}

            target_dst_idx = None
            if target_destination is not None and has_node_ids:
                target_str = str(target_destination).strip().lower()
                for idx, nid in idx_to_id.items():
                    if str(nid).lower() == target_str or target_str in str(nid).lower():
                        target_dst_idx = idx
                        break

            if target_dst_idx is None and hasattr(data, 'dst_idx') and data.dst_idx.numel() > 0:
                unique_dsts = torch.unique(data.dst_idx).tolist()
                if len(unique_dsts) == 1:
                    target_dst_idx = unique_dsts[0]

            if target_destination is not None and target_dst_idx is None and not warned_target_not_found:
                print(
                    f"Warning: target destination '{target_destination}' was not found in the snapshot node IDs; "
                    "evaluating all ground-station pairs instead.",
                    flush=True,
                )
                warned_target_not_found = True

            # Hop Accuracy (pure node-to-node prediction accuracy)
            if target_dst_idx is not None and hasattr(data, 'dst_idx') and data.dst_idx.numel() == data.y.numel():
                mask = (data.dst_idx == target_dst_idx)
            else:
                mask = slice(None)

            if isinstance(mask, slice) or mask.any():
                if is_gcn:
                    logits = model(data.x, data.edge_index, data.src_idx, data.dst_idx, hop_x=data.student_x)
                else:
                    fc1_module = getattr(model, 'fc1', None)
                    in_feat = getattr(model, 'in_features', getattr(fc1_module, 'in_features', 42) if fc1_module is not None else 42)
                    logits = model(data.student_x[:, :in_feat])

                # Apply data-plane valid-port mask (UP links + non-crankback ingress)
                num_ports = logits.shape[-1]
                valid = (data.student_x[:, :num_ports] != 0)
                ingress_idx = (data.student_x[:, num_ports] * (num_ports + 1)).round().long() - 1
                rows = torch.arange(data.student_x.size(0), device=logits.device)
                ok = (ingress_idx >= 0) & (ingress_idx < num_ports) & (valid.sum(dim=-1) > 1)
                valid[rows[ok], ingress_idx[ok]] = False
                valid[rows, data.y] = True

                preds = logits.masked_fill(~valid, -1e9).argmax(dim=-1)
                
                correct_hops += (preds[mask] == data.y[mask]).sum().item()
                total_samples += (data.y[mask].size(0) if not isinstance(mask, slice) else data.y.size(0))


            eval_cache = get_snapshot_eval_cache(
                data,
                target_dst_idx=target_dst_idx,
                max_routes_per_snap=max_routes_per_snap,
                max_degree=max_degree,
                use_cache=use_cache
            )
            active_g = eval_cache['active_g']
            full_topo_graph = eval_cache['full_topo_graph']
            table_all = eval_cache['table_all']
            neighbors_map = eval_cache['neighbors_map']
            distinct_pairs = eval_cache['distinct_pairs']
            gs_nodes = eval_cache['gs_nodes']
            failed_set_snap = eval_cache['failed_set_snap']
            coord_scale = float(getattr(data, 'effective_radius', eval_cache.get('coord_scale', 7e6)))
            nx_graph = active_g

            gcn_h = None
            if is_gcn and hasattr(model, 'compute_backbone'):
                gcn_h = model.compute_backbone(data.x, data.edge_index)

            for src, dst in distinct_pairs:
                total_simulated_routes += 1
                is_physically_reachable = nx.has_path(active_g, src, dst)

                curr = src
                visited = [curr]
                ingress_node = None
                ttl_remaining = max_hops
                route_done = False
                model_active_sticky = False
                route_model_hops = 0
                route_outcome = None
                route_had_loop = False

                while not route_done and ttl_remaining > 0:
                    node_ids = getattr(data, 'node_ids', None)
                    if node_ids is not None and len(node_ids) == num_nodes:
                        idx_to_id = {i: nid for i, nid in enumerate(node_ids)}
                        neighbors = sorted(full_topo_graph.neighbors(curr), key=lambda nbr: idx_to_id[nbr])
                    else:
                        neighbors = sorted(full_topo_graph.neighbors(curr))

                    if not neighbors:
                        route_outcome = 'drop'
                        route_done = True
                        break

                    failed_edges_snap = getattr(data, 'failed_edges', [])
                    failed_set_snap = set(frozenset(e) for e in failed_edges_snap)

                    if_states = []
                    for nbr in neighbors[:max_degree]:
                        if frozenset({curr, nbr}) in failed_set_snap:
                            if_states.append(0)
                        else:
                            if_states.append(1)
                    if len(if_states) < max_degree:
                        if_states += [0] * (max_degree - len(if_states))

                    ingress_port = neighbors.index(ingress_node) if (ingress_node is not None and ingress_node in neighbors) else -1
                    ingress_norm = float(ingress_port + 1) / float(max_degree + 1)

                    table_port = table_all.get(dst, {}).get(curr, None)
                    table_port_valid = (
                        table_port is not None and
                        table_port < len(neighbors) and
                        table_port < len(if_states) and
                        if_states[table_port] == 1 and
                        table_port != ingress_port
                    )

                    use_model = False
                    if routing_mode in ['full_ipa', 'always_model', 'model_only']:
                        use_model = True
                    elif routing_mode in ['strict_pif', 'sticky_model', 'table_fallback_sticky']:
                        if model_active_sticky:
                            use_model = True
                        elif not table_port_valid:
                            use_model = True
                            model_active_sticky = True
                    elif routing_mode in ['loose_pif', 'return_table', 'table_fallback_return']:
                        if not table_port_valid:
                            use_model = True

                    if not use_model:
                        port_pred = table_port
                    else:
                        route_model_hops += 1
                        curr_feat = data.x[curr].tolist()
                        dst_feat = data.x[dst].tolist()

                        rel_vec = [dst_feat[0] - curr_feat[0], dst_feat[1] - curr_feat[1], dst_feat[2] - curr_feat[2]]
                        rel_dist = (rel_vec[0]**2 + rel_vec[1]**2 + rel_vec[2]**2) ** 0.5

                        feat_vec = if_states + [ingress_norm] + curr_feat + dst_feat
                        fc1_module = getattr(model, 'fc1', None)
                        in_feat = getattr(model, 'in_features', getattr(fc1_module, 'in_features', 42) if fc1_module is not None else 42)
                        if in_feat >= 25:
                            feat_vec += rel_vec + [rel_dist]
                        if in_feat >= 33:
                            curr_pos_m = [curr_feat[0] * coord_scale, curr_feat[1] * coord_scale, curr_feat[2] * coord_scale]
                            dst_pos_m = [dst_feat[0] * coord_scale, dst_feat[1] * coord_scale, dst_feat[2] * coord_scale]
                            nbr_positions_m = [[data.x[nbr, 0].item() * coord_scale, data.x[nbr, 1].item() * coord_scale, data.x[nbr, 2].item() * coord_scale] for nbr in neighbors[:max_degree]]
                            
                            dx, dy, dz = dst_pos_m[0] - curr_pos_m[0], dst_pos_m[1] - curr_pos_m[1], dst_pos_m[2] - curr_pos_m[2]
                            d_norm = (dx**2 + dy**2 + dz**2)**0.5 + 1e-6
                            ux_d, uy_d, uz_d = dx / d_norm, dy / d_norm, dz / d_norm
                            
                            cosines = []
                            for p in range(max_degree):
                                if p < len(nbr_positions_m):
                                    xn, yn, zn = nbr_positions_m[p][0], nbr_positions_m[p][1], nbr_positions_m[p][2]
                                    vx, vy, vz = xn - curr_pos_m[0], yn - curr_pos_m[1], zn - curr_pos_m[2]
                                    v_norm = (vx**2 + vy**2 + vz**2)**0.5 + 1e-6
                                    cosines.append(float((vx * ux_d + vy * uy_d + vz * uz_d) / v_norm))
                                else:
                                    cosines.append(-1.0)
                            feat_vec += cosines
                        if in_feat >= 42:
                            d_curr = ((dst_pos_m[0] - curr_pos_m[0])**2 + (dst_pos_m[1] - curr_pos_m[1])**2 + (dst_pos_m[2] - curr_pos_m[2])**2)**0.5 + 1e-6
                            progress = []
                            for p in range(max_degree):
                                if p < len(nbr_positions_m):
                                    xn, yn, zn = nbr_positions_m[p][0], nbr_positions_m[p][1], nbr_positions_m[p][2]
                                    d_nbr = ((dst_pos_m[0] - xn)**2 + (dst_pos_m[1] - yn)**2 + (dst_pos_m[2] - zn)**2)**0.5
                                    progress.append(float((d_curr - d_nbr) / d_curr))
                                else:
                                    progress.append(0.0)
                            feat_vec += progress

                            p_curr = curr_feat[4] if len(curr_feat) > 4 else -0.1
                            p_dst = dst_feat[4] if len(dst_feat) > 4 else -0.1
                            rel_plane = abs(p_dst - p_curr) if (p_curr >= 0.0 and p_dst >= 0.0) else 0.0
                            feat_vec.append(float(rel_plane))

                        if is_gcn:
                            curr_t = torch.tensor([curr], dtype=torch.long, device=device)
                            dst_t = torch.tensor([dst], dtype=torch.long, device=device)
                            hop_t = torch.tensor(feat_vec, dtype=torch.float32, device=device).unsqueeze(0) if getattr(model, 'hop_features', 0) > 0 else None
                            if device.type == 'cuda': torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            if gcn_h is not None:
                                logits_raw = model.forward_from_embeddings(gcn_h, data.x, curr_t, dst_t, hop_x=hop_t)[0]
                            else:
                                logits_raw = model(data.x, data.edge_index, curr_t, dst_t, hop_x=hop_t)[0]
                            if device.type == 'cuda': torch.cuda.synchronize()
                            t1 = time.perf_counter()
                        else:
                            # The ONNX wrapper executes on CPU, so keep its input there;
                            # otherwise a device-to-host copy lands inside the timed region.
                            inp_device = torch.device('cpu') if getattr(model, 'onnx_path', None) else device
                            inp_vec = torch.tensor(feat_vec, dtype=torch.float32).unsqueeze(0).to(inp_device)
                            if inp_device.type == 'cuda': torch.cuda.synchronize()
                            t0 = time.perf_counter()
                            logits_raw = model(inp_vec)[0]
                            if inp_device.type == 'cuda': torch.cuda.synchronize()
                            t1 = time.perf_counter()
                        
                        total_inf_time_s += (t1 - t0)
                        total_inf_hops += 1
                        if total_inf_hops > timing_warmup:
                            inf_times.append(t1 - t0)
                            timed_inf_hops += 1
                        logits = logits_raw.clone()

                        if mask_dead_ports:
                            for idx_nbr, nbr in enumerate(neighbors[:max_degree]):
                                if idx_nbr < len(if_states) and if_states[idx_nbr] == 0:
                                    logits[idx_nbr] = -float('inf')

                        for idx_nbr, nbr in enumerate(neighbors[:max_degree]):
                            is_nbr_gs = (data.x[nbr, 3].item() == 0.0) or (hasattr(data, "node_ids") and data.node_ids[nbr].startswith("gs_"))
                            if is_nbr_gs and nbr != dst:
                                logits[idx_nbr] = -float('inf')

                        # Only mask ingress if at least one other valid non-GS forward port exists
                        valid_non_ing = [
                            idx_nbr for idx_nbr in range(min(len(neighbors), max_degree))
                            if idx_nbr != ingress_port and logits[idx_nbr] > -float('inf')
                        ]
                        if len(valid_non_ing) > 0 and 0 <= ingress_port < max_degree:
                            logits[ingress_port] = -float('inf')

                        if apply_loop_penalty:
                            for idx_nbr, nbr in enumerate(neighbors[:max_degree]):
                                if nbr in visited and idx_nbr != ingress_port:
                                    v_cnt = visited.count(nbr)
                                    logits[idx_nbr] -= 10.0 * v_cnt

                        # if mask_dead_ports:
                        #     for idx_nbr, nbr in enumerate(neighbors[:max_degree]):
                        #         if idx_nbr < len(if_states) and if_states[idx_nbr] == 0:
                        #             logits[idx_nbr] = -float('inf')

                        # if ingress_port >= 0 and ingress_port < max_degree:
                        #     logits[ingress_port] = -float('inf')

                        # if apply_loop_penalty:
                        #     for idx_nbr, nbr in enumerate(neighbors[:max_degree]):
                        #         if nbr in visited and idx_nbr != ingress_port:
                        #             v_cnt = visited.count(nbr)
                        #             logits[idx_nbr] -= 10.0 * v_cnt

                        for idx_nbr, nbr in enumerate(neighbors[:max_degree]):
                            is_nbr_gs = (data.x[nbr, 3].item() == 0.0) or (hasattr(data, "node_ids") and data.node_ids[nbr].startswith("gs_"))
                            if is_nbr_gs and nbr != dst:
                                logits[idx_nbr] = -float('inf')

                        sorted_candidate_ports = torch.argsort(logits, descending=True).tolist()
                        port_pred = None
                        for p in sorted_candidate_ports:
                            if p < len(neighbors) and p < max_degree and logits[p] > -float('inf'):
                                port_pred = p
                                break

                    if port_pred is None or port_pred >= len(neighbors):
                        route_outcome = 'drop'
                        route_done = True
                        break

                    next_node = neighbors[port_pred]

                    # Verify physical connectivity
                    if frozenset({curr, next_node}) in failed_set_snap:
                        route_outcome = 'drop'
                        route_done = True
                        break

                    if next_node == dst:
                        route_outcome = 'success'
                        route_done = True
                        break

                    # Allow one revisit before counting a loop, matching the
                    # interactive simulator's detection rule. In observe mode the
                    # event is recorded but routing continues unchanged.
                    if track_loops and visited.count(next_node) >= 2:
                        route_had_loop = True
                        if terminate_loops:
                            route_outcome = 'loop'
                            route_done = True
                            break

                    ingress_node = curr
                    curr = next_node
                    visited.append(curr)
                    ttl_remaining -= 1

                if not route_done and ttl_remaining <= 0:
                    route_outcome = 'ttl_exceeded'

                model_used = (route_model_hops > 0)
                if model_used:
                    routes_with_model += 1
                    total_model_hops += route_model_hops
                    model_hops_per_route.append(route_model_hops)

                if only_model_routes and not model_used:
                    continue

                total_routes += 1
                if is_physically_reachable:
                    reachable_routes += 1
                if route_had_loop:
                    loop_routes += 1

                if route_outcome == 'success':
                    successful_routes += 1
                    if is_physically_reachable:
                        reachable_successful_routes += 1
                    full_path = visited + [dst]
                    sim_dist_m = sum(full_topo_graph[u][v]['weight'] for u, v in zip(full_path[:-1], full_path[1:]))

                    try:
                        pair_key = (src, dst)
                        if pair_key in eval_cache['oracle_paths']:
                            opt_p, opt_dist_m = eval_cache['oracle_paths'][pair_key]
                        else:
                            opt_p = nx.dijkstra_path(nx_graph, src, dst, weight='weight')
                            opt_dist_m = sum(nx_graph[u][v]['weight'] for u, v in zip(opt_p[:-1], opt_p[1:]))
                            eval_cache['oracle_paths'][pair_key] = (opt_p, opt_dist_m)

                        if eval_path_match and full_path == opt_p:
                            exact_path_matches += 1
                        if opt_dist_m > 0:
                            path_stretches.append(sim_dist_m / opt_dist_m)
                    except Exception:
                        pass

                    if solver is not None:
                        try:
                            pair_key = (src, dst)
                            if pair_key in eval_cache['reactive_paths']:
                                reactive_p, react_dist_m = eval_cache['reactive_paths'][pair_key]
                            else:
                                reactive_p = solver.solve_reactive_dijkstra_path(
                                    full_topo_graph, failed_set_snap, src, dst,
                                    max_ttl=max_hops, allow_gs_relays=False, gs_nodes=set(gs_nodes),
                                    loop_mode=loop_mode
                                )
                                react_dist_m = sum(full_topo_graph[u][v]['weight'] for u, v in zip(reactive_p[:-1], reactive_p[1:])) if (reactive_p and reactive_p[-1] == dst) else 0.0
                                eval_cache['reactive_paths'][pair_key] = (reactive_p, react_dist_m)

                            if reactive_p and reactive_p[-1] == dst:
                                if eval_path_match and full_path == reactive_p:
                                    reactive_exact_path_matches += 1
                                if react_dist_m > 0:
                                    reactive_path_stretches.append(sim_dist_m / react_dist_m)
                        except Exception:
                            pass
                elif route_outcome == 'drop':
                    dropped_routes += 1
                elif route_outcome == 'ttl_exceeded':
                    ttl_exceeded_routes += 1

    acc = (correct_hops / total_samples * 100.0) if total_samples > 0 else 0.0
    route_success_acc = (successful_routes / max(1, total_routes) * 100.0)
    reachable_deliv_acc = (reachable_successful_routes / max(1, reachable_routes) * 100.0) if reachable_routes > 0 else 0.0
    avg_stretch = (sum(path_stretches) / len(path_stretches)) if path_stretches else 1.0
    exact_match_acc = (exact_path_matches / max(1, reachable_routes) * 100.0) if reachable_routes > 0 else 0.0

    reactive_match_acc = (reactive_exact_path_matches / max(1, reachable_routes) * 100.0) if reachable_routes > 0 else 0.0
    reactive_avg_stretch = (sum(reactive_path_stretches) / len(reactive_path_stretches)) if reactive_path_stretches else 1.0

    avg_inf_us = (total_inf_time_s / max(1, total_inf_hops)) * 1e6

    # Median is reported as the primary latency figure: the mean is skewed by
    # cold-start and scheduler outliers.
    if inf_times:
        med_inf_us = statistics.median(inf_times) * 1e6
        mean_timed_us = (sum(inf_times) / len(inf_times)) * 1e6
        ordered = sorted(inf_times)
        p95_idx = max(0, min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1))
        p95_inf_us = ordered[p95_idx] * 1e6
    else:
        med_inf_us = mean_timed_us = p95_inf_us = avg_inf_us
        # Too few calls to exclude the warm-up window; report every call instead
        # of an n=0 that contradicts the quoted median.
        timed_inf_hops = total_inf_hops

    pct_model_routes = (routes_with_model / max(1, total_simulated_routes)) * 100.0
    avg_model_hops_when_used = (total_model_hops / max(1, routes_with_model)) if routes_with_model > 0 else 0.0

    print("\n" + "="*60)
    print("        IPA END-TO-END PATH ROUTING REPORT")
    print("="*60)
    print(f"Total Per-Hop Decisions Evaluated: {total_samples}")
    print(f"Per-Hop Decision Accuracy:       {correct_hops} / {total_samples} ({acc:.2f}%)")
    print(f"Median Per-Hop Call Time:        {med_inf_us:.2f} μs ({med_inf_us / 1000.0:.4f} ms) [n={timed_inf_hops}, mean {mean_timed_us:.2f} μs, p95 {p95_inf_us:.2f} μs]")
    print(f"Average Per-Hop Call Time:       {mean_timed_us:.2f} μs ({mean_timed_us / 1000.0:.4f} ms)")
    print("-"*60)
    print("End-to-End Traffic Path Evaluation:")
    if only_model_routes:
        print("  Evaluation Filter:              [ONLY ROUTES USING MODEL DECISIONS]")
        print(f"  Excluded Table-Only Routes:     {total_simulated_routes - routes_with_model} / {total_simulated_routes}")
    print(f"  Total Simulated Routes:         {total_simulated_routes}")
    print(f"  Routes Using Model Decisions:   {routes_with_model} / {total_simulated_routes} ({pct_model_routes:.2f}%)")
    print(f"  Total Model Invocations:        {total_model_hops} ({avg_model_hops_when_used:.2f} hp/rt)")
    print(f"  Total Evaluated Routes:         {total_routes}")
    print(f"  Physically Reachable Routes:    {reachable_routes} / {max(1, total_routes)} ({(reachable_routes/max(1,total_routes))*100.0:.2f}%)")
    print(f"  Reachable Path Delivery Rate:   {reachable_successful_routes} / {max(1, reachable_routes)} ({reachable_deliv_acc:.2f}%)")
    print(f"  Overall Delivery Rate:          {successful_routes} / {max(1, total_routes)} ({route_success_acc:.2f}%)")
    print(f"  Global Oracle Stretch: {avg_stretch:.3f}x")
    print(f"  Local Oracle Stretch: {reactive_avg_stretch:.3f}x")
    if eval_path_match:
        print(f"  Global Oracle Match: {exact_path_matches} / {max(1, reachable_routes)} ({exact_match_acc:.2f}%)")
        print(f"  Local Oracle Match: {reactive_exact_path_matches} / {max(1, reachable_routes)} ({reactive_match_acc:.2f}%)")
    else:
        print("  Global Oracle Match: N/A (disabled, pass --eval-path-match to enable)")
        print("  Local Oracle Match: N/A (disabled, pass --eval-path-match to enable)")
    if track_loops:
        print(f"  Loop Mode:                       {loop_mode}")
        print(f"  Routing Loop Rate:              {loop_routes} ({loop_routes/max(1,total_routes)*100:.2f}%)")
    print(f"  Physical Drop Rate:             {dropped_routes} ({dropped_routes/max(1,total_routes)*100:.2f}%)")
    print(f"  TTL Exceeded Rate:              {ttl_exceeded_routes} ({ttl_exceeded_routes/max(1,total_routes)*100:.2f}%)")
    print("="*60 + "\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Verify Hop-by-Hop and End-to-End Routing Accuracy.",
        epilog=(
            "examples:\n"
            "  # Full IPA report on 200 routes per snapshot, with path-match and loop metrics.\n"
            "  python verify_routing.py -m checkpoints/st.pt -d data_960s --routing-mode full_ipa --max-routes 200 --seed 42 --eval-path-match --loop-mode observe\n"
            "\n"
            "  # Model quality on the routes that actually invoke the network.\n"
            "  python verify_routing.py -m checkpoints/st.pt -d data_960s --routing-mode loose_pif --only-model-routes --seed 42\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    input_group = parser.add_argument_group("input")
    routing_group = parser.add_argument_group("routing")
    eval_group = parser.add_argument_group("evaluation")

    input_group.add_argument("--model", "--model-path", "-m", type=str, required=True, help="Path to Student MLP model checkpoint (.pt).")
    input_group.add_argument("--dir", "--data", "--dataset", "--dataset-dir", "-d", type=str, nargs="+", required=True, help="Space-separated directories or file paths containing dataset files.")
    input_group.add_argument("--num-snaps", type=int, default=None, help="Maximum number of snapshots to evaluate (default: None for all snapshots).")
    input_group.add_argument("--eval-all", "--no-split", action="store_true", default=False, help="Evaluate every snapshot in the dataset instead of a random 80/20 validation subset.")
    input_group.add_argument("--no-cache", action="store_true", default=False, help="Disable reading/writing fast disk cache (pyg_cache_v2.pt) and re-parse raw JSONL files.")

    routing_group.add_argument("--routing-mode", "--mode", type=str, default="loose_pif", choices=["loose_pif", "strict_pif", "full_ipa"], help="Routing mode: 'loose_pif' (table-first, return to table after failure), 'strict_pif' (table-first, stick to model after failure), 'full_ipa' (always use model).")
    routing_group.add_argument("--max-hops", "--ttl", type=int, default=100, help="Maximum TTL/hops for packet walk simulation (default: 100).")
    routing_group.add_argument("--target-destination", "--target-dst", type=str, default=None, help="Target a specific destination node ID (e.g. 'Sydney', 'Tokyo'). If set or auto-detected, end-to-end evaluation will target this destination.")
    routing_group.add_argument("--loop-mode", type=str, default="off", choices=["off", "observe", "avoid", "terminate"], help="Loop handling: 'off' = stateless (no path history, no loop metric; default), 'observe' = stateless routing with loop metrics, 'avoid' = visited-node logit penalty, 'terminate' = penalty plus route termination.")
    routing_group.add_argument("--detect-loops", action="store_true", default=False, help=argparse.SUPPRESS)
    routing_group.add_argument("--mask-dead-ports", dest="mask_dead_ports", action="store_true", default=True, help="Enable switch interface masking for dead links (default: True).")
    routing_group.add_argument("--no-mask-dead-ports", dest="mask_dead_ports", action="store_false", help="Disable switch interface masking.")

    eval_group.add_argument("--seed", type=int, default=None, help="Optional random seed for validation dataset split (default: None for random unseeded split).")
    eval_group.add_argument("--max-routes", type=int, default=100, help="Maximum routes per snapshot to simulate (default: 100, set 0 for all routes)")
    eval_group.add_argument("--only-model-routes", "--eval-model-only", action="store_true", help="Only evaluate routes where the model decision was used at least once (excludes pure table routes).")
    eval_group.add_argument("--eval-path-match", "--eval-path-matches", "--path-match", action="store_true", default=False, help="Evaluate exact path match against the Global Oracle and Local Oracle baselines (default: False / disabled). Path stretch is always computed.")
    eval_group.add_argument("--normalize-scale", action="store_true", help="Use scale-invariant normalized features to evaluate constellations of different sizes (default: False, uses legacy scale).")
    eval_group.add_argument("--latency-device", type=str, default="auto", choices=["auto", "cpu"], help="Device used for model inference during the walk: 'auto' (GPU if available) or 'cpu' (host-side, gives comparable per-hop latency; default: auto).")
    args = parser.parse_args()

    if args.detect_loops:
        args.loop_mode = "terminate"

    import torch
    from torch.utils.data import DataLoader

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ml_model_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(ml_model_dir)
    src_dir = os.path.join(ml_model_dir, "src")

    for p in [project_root, ml_model_dir, src_dir, script_dir]:
        if p not in sys.path:
            sys.path.insert(0, p)

    try:
        from src.student_model import MLPRouter
        from src.model import GCNRouter, ResGATRouter
        from src.dataset import SatelliteDataset, collate_snapshots
        from src.onnx_wrapper import ONNXRouterWrapper
    except ImportError:
        from student_model import MLPRouter
        from model import GCNRouter, ResGATRouter
        from dataset import SatelliteDataset, collate_snapshots
        from onnx_wrapper import ONNXRouterWrapper

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    force_cpu = getattr(args, "latency_device", "auto") == "cpu"
    if force_cpu:
        device = torch.device("cpu")
        torch.set_num_threads(1)
        print("Latency device: forced CPU (host-side inference timing)")
    print(f"Using device: {device}")

    student_checkpoint = args.model
    if not os.path.exists(student_checkpoint):
        print(f"Error: Student checkpoint '{student_checkpoint}' not found.")
        sys.exit(1)

    data_dir = args.dir
    print(f"Loading test dataset from: {data_dir}")
    full_dataset = SatelliteDataset(data_dir, normalize_scale=args.normalize_scale, use_cache=not args.no_cache)

    if args.eval_all:
        val_dataset = full_dataset
        print(f"Evaluating all {len(full_dataset)} snapshot(s) (no train/validation split).", flush=True)
    else:
        if args.seed is None:
            print("Warning: no --seed provided; the 80/20 validation split is random and results will not be reproducible.", flush=True)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        generator = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
        _, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size], generator=generator)
    if args.num_snaps is not None and args.num_snaps < len(val_dataset):
        val_dataset = torch.utils.data.Subset(val_dataset, range(args.num_snaps))
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_snapshots)

    if student_checkpoint.endswith('.onnx'):
        model = ONNXRouterWrapper(student_checkpoint, num_threads=1 if force_cpu else None)
        print(f"Loaded ONNX Router Model: '{os.path.abspath(student_checkpoint)}' (in_features={model.in_features}, num_ports={model.num_ports}).")
    else:
        student_state = torch.load(student_checkpoint, map_location=device)
        has_in_proj = 'in_proj.weight' in student_state
        has_att = any('att' in k for k in student_state)
        hop_features = 0
        if has_in_proj and 'classifier.0.weight' in student_state:
            _hd = student_state['in_proj.weight'].shape[0]
            hop_features = max(0, student_state['classifier.0.weight'].shape[1] - _hd * 2 - 5)
        
        if has_in_proj and has_att:
            auto_in_features = student_state['in_proj.weight'].shape[1]
            auto_hidden_dim = student_state['in_proj.weight'].shape[0]
            num_ports = student_state['classifier.3.weight'].shape[0] if 'classifier.3.weight' in student_state else 8
            conv_indices = set(int(k.split('.')[1]) for k in student_state if k.startswith('convs.') and '.' in k[6:])
            num_layers = len(conv_indices) if conv_indices else 6
            heads = 4
            for att_key in ['convs.0.att', 'convs.0.att_src']:
                if att_key in student_state:
                    att_tensor = student_state[att_key]
                    heads = att_tensor.shape[1] if att_tensor.dim() > 1 else att_tensor.shape[0]
                    break
            model = ResGATRouter(in_features=auto_in_features, hidden_dim=auto_hidden_dim, heads=heads, num_layers=num_layers, num_ports=num_ports, hop_features=hop_features).to(device)
            print(f"Loaded Teacher ResGATRouter checkpoint (auto-detected in_features={auto_in_features}, hidden_dim={auto_hidden_dim}, heads={heads}, layers={num_layers}, hop_features={hop_features}).")
        elif has_in_proj:
            auto_in_features = student_state['in_proj.weight'].shape[1]
            auto_hidden_dim = student_state['in_proj.weight'].shape[0]
            num_ports = student_state['classifier.3.weight'].shape[0] if 'classifier.3.weight' in student_state else 8
            conv_indices = set(int(k.split('.')[1]) for k in student_state if k.startswith('convs.') and '.' in k[6:])
            num_layers = len(conv_indices) if conv_indices else 6
            model = GCNRouter(in_features=auto_in_features, hidden_dim=auto_hidden_dim, num_layers=num_layers, num_ports=num_ports, hop_features=hop_features).to(device)
            print(f"Loaded Teacher GCNRouter checkpoint (auto-detected in_features={auto_in_features}, hidden_dim={auto_hidden_dim}, layers={num_layers}, hop_features={hop_features}).")
        else:
            auto_in_features = student_state["fc1.weight"].shape[1] if "fc1.weight" in student_state else 33
            auto_hidden_dim = student_state["fc1.weight"].shape[0] if "fc1.weight" in student_state else 64
            num_ports = student_state['fc3.weight'].shape[0] if 'fc3.weight' in student_state else 8
            has_norm = "norm.weight" in student_state
            model = MLPRouter(in_features=auto_in_features, hidden_dim=auto_hidden_dim, num_ports=num_ports, use_norm=has_norm).to(device)
            print(f"Loaded Student MLP checkpoint (auto-detected in_features={auto_in_features}, hidden_dim={auto_hidden_dim}, use_norm={has_norm}).")

        model.load_state_dict(student_state)
        model.eval()

    verify_dataset_routing(
        model, val_loader, device,
        max_hops=args.max_hops,
        routing_mode=args.routing_mode,
        target_destination=args.target_destination,
        only_model_routes=args.only_model_routes,
        eval_path_match=args.eval_path_match,
        loop_mode=args.loop_mode,
        max_routes_per_snap=args.max_routes,
        use_cache=not args.no_cache,
        mask_dead_ports=args.mask_dead_ports
    )