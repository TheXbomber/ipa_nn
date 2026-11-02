import os
import sys
import argparse
import json
import random

def load_ground_stations_from_json(json_path: str) -> list:
    """
    Loads ground stations from a JSON file containing an array of objects with id, lat, lon.
    """
    from src import GroundStation
    with open(json_path, "r") as f:
        data = json.load(f)
    stations = []
    for item in data:
        s_id = str(item.get("id", item.get("station_id", f"gs_{len(stations)+1}")))
        lat = float(item["lat"] if "lat" in item else item["lat_deg"])
        lon = float(item["lon"] if "lon" in item else item["lon_deg"])
        alt = float(item.get("alt_m", item.get("alt", 0.0)))
        stations.append(GroundStation(s_id, lat, lon, alt))
    return stations

def generate_random_ground_stations(num_stations: int, seed: int = None) -> list:
    """
    Generates a list of GroundStation objects distributed uniformly on the Earth's surface.
    """
    import numpy as np
    from src import GroundStation
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random
    stations = []
    for idx in range(num_stations):
        lon = rng.uniform(-180.0, 180.0)
        sin_lat = rng.uniform(-1.0, 1.0)
        lat = np.degrees(np.arcsin(sin_lat))
        station_id = f"gs_{idx+1}"
        stations.append(GroundStation(station_id, lat, lon))
    return stations

def get_random_walker_config(seed: int = None):
    """
    Generates a random valid Walker Delta constellation configuration.
    """
    planes_options = [4, 5, 6, 8, 10]
    sats_per_plane_options = [10, 12, 16, 20, 24]
    inclinations = [30.0, 45.0, 53.0, 70.0, 85.0, 97.4]
    altitudes_km = [500.0, 550.0, 600.0, 750.0, 900.0, 1100.0]
    
    if seed is not None:
        prng = random.Random(seed)
    else:
        prng = random
        
    P = prng.choice(planes_options)
    S = prng.choice(sats_per_plane_options)
    T = P * S
    F = prng.randint(0, P - 1)
    inc = prng.choice(inclinations)
    alt = prng.choice(altitudes_km)
    
    return T, P, F, inc, alt

def get_run_config(run_idx: int, args):
    """
    Deterministically computes constellation parameters and ground stations for a given run_idx.
    """
    run_seed = (args.seed + run_idx * 1000) if args.seed is not None else None
    
    if args.random_constellation:
        T, P, F, inc, alt = get_random_walker_config(seed=run_seed)
    else:
        T, P, F, inc, alt = (args.num_sats, args.planes, args.phasing, args.inclination, args.altitude)
        
    if args.stations_file is not None and os.path.exists(args.stations_file):
        ground_stations = load_ground_stations_from_json(args.stations_file)
    else:
        gs_seed = (run_seed + 1) if run_seed is not None else None
        ground_stations = generate_random_ground_stations(args.num_rand_stations, seed=gs_seed)
        
    return T, P, F, inc, alt, ground_stations

def process_timestep_task(task_tuple):
    run_idx, t_idx, t, args = task_tuple
    
    import numpy as np
    import networkx as nx
    from src import WalkerDeltaConstellation, SatelliteRoutingSimulator
    
    T, P, F, inc, alt, ground_stations = get_run_config(run_idx, args)
    
    constellation = WalkerDeltaConstellation(T=T, P=P, F=F, i_deg=inc, h_km=alt)
    
    simulator = SatelliteRoutingSimulator(
        constellation=constellation,
        ground_stations=ground_stations,
        max_isl_distance=args.max_isl,
        min_elevation_deg=args.min_elevation,
        inter_plane_strategy=args.inter_plane_strategy,
        gsl_strategy=args.gsl_strategy,
        max_gsl_links=args.max_gsl_links
    )
    
    # Run simulation step at time t
    G, paths = simulator.run_step(t)
    
    # Deterministic seed for step-level failures and target sampling
    if args.seed is not None:
        step_seed = args.seed + run_idx * 1000 + t_idx * 17 + 100
        prng = random.Random(step_seed)
        num_rng = np.random.RandomState(step_seed)
    else:
        prng = random
        num_rng = np.random
        
    nodes_list = list(G.nodes())
    target_dst = None
    if getattr(args, 'target_destination', None):
        target_str = str(args.target_destination).strip()
        match = [n for n in nodes_list if str(n).lower() == target_str.lower()]
        if match:
            target_dst = match[0]
        else:
            match_sub = [n for n in nodes_list if target_str.lower() in str(n).lower()]
            if match_sub:
                target_dst = match_sub[0]
            else:
                target_dst = args.target_destination

    num_failures = prng.randint(0, args.max_failures)
    all_edges = list(G.edges())
    failure_strategy = getattr(args, 'failure_strategy', 'random')
    
    if all_edges and num_failures > 0:
        if failure_strategy in ('targeted', 'hybrid'):
            active_path_edges = set()
            if target_dst is not None and target_dst in G:
                try:
                    all_paths = nx.single_target_dijkstra_path(G, target_dst, weight='weight')
                    for src_node, p in all_paths.items():
                        for i in range(len(p) - 1):
                            u, v = p[i], p[i+1]
                            if G.has_edge(u, v):
                                active_path_edges.add((u, v) if u < v else (v, u))
                except Exception:
                    pass
            
            if not active_path_edges:
                gs_nodes = [n for n, d in G.nodes(data=True) if d.get('type') == 'ground_station']
                if len(gs_nodes) >= 2:
                    for i in range(len(gs_nodes)):
                        for j in range(i + 1, len(gs_nodes)):
                            try:
                                p = nx.shortest_path(G, gs_nodes[i], gs_nodes[j], weight='weight')
                                for k in range(len(p) - 1):
                                    u, v = p[k], p[k+1]
                                    if G.has_edge(u, v):
                                        active_path_edges.add((u, v) if u < v else (v, u))
                            except nx.NetworkXNoPath:
                                continue
                else:
                    sample_nodes = list(G.nodes())
                    for _ in range(min(30, len(sample_nodes))):
                        s_pair = num_rng.choice(sample_nodes, size=2, replace=False)
                        try:
                            p = nx.shortest_path(G, s_pair[0], s_pair[1], weight='weight')
                            for k in range(len(p) - 1):
                                u, v = p[k], p[k+1]
                                if G.has_edge(u, v):
                                    active_path_edges.add((u, v) if u < v else (v, u))
                        except nx.NetworkXNoPath:
                            continue

            active_candidates = [e for e in all_edges if (e[0], e[1]) in active_path_edges or (e[1], e[0]) in active_path_edges]
            
            if failure_strategy == 'targeted' and active_candidates:
                if len(active_candidates) >= num_failures:
                    failed_indices = num_rng.choice(len(active_candidates), size=num_failures, replace=False)
                    failed_edges = [active_candidates[idx] for idx in failed_indices]
                else:
                    failed_edges = list(active_candidates)
                    remaining = [e for e in all_edges if e not in failed_edges]
                    needed = num_failures - len(failed_edges)
                    if remaining and needed > 0:
                        rem_indices = num_rng.choice(len(remaining), size=min(needed, len(remaining)), replace=False)
                        failed_edges.extend([remaining[idx] for idx in rem_indices])
            elif failure_strategy == 'hybrid' and active_candidates:
                hybrid_ratio = getattr(args, 'hybrid_ratio', 0.5)
                hybrid_ratio = max(0.0, min(1.0, float(hybrid_ratio)))
                num_targeted = int(round(num_failures * hybrid_ratio))
                if num_failures > 0 and hybrid_ratio > 0.0 and num_targeted == 0:
                    num_targeted = 1
                num_targeted = min(num_targeted, len(active_candidates))
                t_indices = num_rng.choice(len(active_candidates), size=num_targeted, replace=False)
                failed_edges = [active_candidates[idx] for idx in t_indices]
                
                remaining = [e for e in all_edges if e not in failed_edges]
                needed = num_failures - len(failed_edges)
                if remaining and needed > 0:
                    r_indices = num_rng.choice(len(remaining), size=min(needed, len(remaining)), replace=False)
                    failed_edges.extend([remaining[idx] for idx in r_indices])
            else:
                selected_indices = num_rng.choice(len(all_edges), size=min(num_failures, len(all_edges)), replace=False)
                failed_edges = [all_edges[idx] for idx in selected_indices]
        else:
            selected_indices = num_rng.choice(len(all_edges), size=min(num_failures, len(all_edges)), replace=False)
            failed_edges = [all_edges[idx] for idx in selected_indices]
    else:
        failed_edges = []
        
    failed_set = set(frozenset(e) for e in failed_edges)
    
    # Export Topology record
    nodes_data = {}
    for node, data in G.nodes(data=True):
        pos_list = data['pos'].tolist() if isinstance(data['pos'], np.ndarray) else list(data['pos'])
        nodes_data[node] = {
            'type': data['type'],
            'pos': pos_list,
            'plane': data.get('plane', None),
            'sat_idx': data.get('sat_idx', None)
        }
        
    edges_data = []
    for u, v, data in G.edges(data=True):
        is_failed = frozenset({u, v}) in failed_set
        edges_data.append({
            'source': u,
            'target': v,
            'type': data['type'],
            'weight': float(data['weight']),
            'distance': float(data['distance']),
            'failed': is_failed
        })
        
    top_record = {
        'timestep': float(t),
        'nodes': nodes_data,
        'edges': edges_data,
        'failed_edges': [list(e) for e in failed_edges]
    }
    
    # Export Hop-by-Hop LOCAL Rerouting Dataset
    local_records = []
    num_nodes = len(nodes_list)
    cache = {} if (target_dst is not None and target_dst in G) else None
    if num_nodes > 1:
        for src in nodes_list:
            if target_dst is not None and target_dst in G:
                if src == target_dst:
                    continue
                targets = [target_dst]
            else:
                other_nodes = [n for n in nodes_list if n != src]
                targets = num_rng.choice(other_nodes, size=min(10, len(other_nodes)), replace=False)
                
            for dst in targets:
                hops = simulator.routing_solver.solve_local_reroute(G, failed_set, src, dst, cache=cache)
                local_records.extend(hops)
                
    rout_record = {
        'timestep': float(t),
        'local_hop_records': local_records
    }
    if getattr(args, 'save_routing_tables', False):
        routing_tables = {}
        for node in G.nodes():
            routing_tables[node] = simulator.routing_solver.get_routing_table(G, node)
        rout_record['next_hop_tables'] = routing_tables
    
    return run_idx, t_idx, json.dumps(top_record), json.dumps(rout_record)

def save_run_dataset(run_idx: int, timesteps: list[float], timestep_records: dict, output_dir: str, pbar=None):
    top_filename = f"topology_run{run_idx}.jsonl"
    rout_filename = f"routing_run{run_idx}.jsonl"
    
    top_path = os.path.join(output_dir, top_filename)
    rout_path = os.path.join(output_dir, rout_filename)
    
    with open(top_path, "w") as f_top, open(rout_path, "w") as f_rout:
        for t_idx in range(len(timesteps)):
            top_json_str, rout_json_str = timestep_records[t_idx]
            f_top.write(top_json_str + "\n")
            f_rout.write(rout_json_str + "\n")
            
    msg = f" -> [Run {run_idx}] Saved: {top_filename} and {rout_filename}"
    if pbar is not None:
        pbar.write(msg)
    else:
        print(msg, flush=True)

def main():
    default_workers = os.cpu_count() or 4
    
    parser = argparse.ArgumentParser(
        description="Batch Satellite Constellation Simulator for ML Dataset Generation.",
        epilog=(
            "examples:\n"
            "  # Default run: fixed 960/40/1 Walker constellation, 6 random ground\n"
            "  # stations, and hybrid link failures (50% targeted / 50% random).\n"
            "  python generate_dataset.py --dir my_dataset --runs 4\n"
            "\n"
            "  # Random Walker constellation per run (deterministic from --seed):\n"
            "  python generate_dataset.py --dir sweep --runs 8 --random-constellation --seed 42\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    out_group = parser.add_argument_group("dataset output")
    rand_group = parser.add_argument_group(
        "constellation generation",
        "All randomness is derived from --seed, so identical arguments give identical datasets.",
    )
    net_group = parser.add_argument_group("network topology")
    fail_group = parser.add_argument_group("link failures")

    out_group.add_argument("--runs", type=int, default=5, help="Number of simulation runs to generate (default: 5).")
    out_group.add_argument("--dir", "--data", "--dataset", "-d", type=str, required=True, help="Output directory for training datasets.")
    out_group.add_argument("--duration", type=float, default=600.0, help="Simulation duration per run in seconds (default: 600.0s).")
    out_group.add_argument("--step", type=float, default=60.0, help="Time step in seconds (default: 60.0s).")
    out_group.add_argument("--workers", "-w", type=int, default=default_workers, help=f"Number of parallel CPU worker processes (default: {default_workers}).")
    out_group.add_argument("--save-routing-tables", action="store_true", default=False, help="Save full N x N Dijkstra next-hop routing tables per snapshot (default: False; creates huge datasets).")

    rand_group.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42).")
    rand_group.add_argument("--random-constellation", action="store_true", default=False, help="Draw a new random Walker constellation for every run (default: False, use the fixed geometry from --num-sats, --planes, --phasing, --inclination and --altitude).")
    rand_group.add_argument("--num-sats", "--sats", type=int, default=960, help="Total number of satellites T for fixed constellation (default: 960).")
    rand_group.add_argument("--planes", type=int, default=40, help="Number of orbital planes P for fixed constellation (default: 40).")
    rand_group.add_argument("--phasing", type=int, default=1, help="Phasing parameter F for fixed constellation (default: 1).")
    rand_group.add_argument("--inclination", "--inc", type=float, default=53.0, help="Inclination in degrees for fixed constellation (default: 53.0).")
    rand_group.add_argument("--altitude", "--alt", type=float, default=550.0, help="Altitude in km for fixed constellation (default: 550.0).")
    rand_group.add_argument("--stations", "--stations-file", dest="stations_file", type=str, default=None, help="Path to JSON file specifying custom ground stations (default: None, generate random stations).")
    rand_group.add_argument("--num-rand-stations", type=int, default=6, help="Number of random ground stations to generate per run (default: 6).")
    rand_group.add_argument("--target-destination", "--target-dst", type=str, default=None, help="Target a specific destination node ID (e.g. 'Tokyo', 'London', 'gs_1'). If specified, all generated hop records in dataset will target this single destination (default: None, sample random destinations).")

    net_group.add_argument("--max-isl", type=float, default=4500000.0, help="Maximum ISL distance in meters (default: 4500000.0 = 4500km).")
    net_group.add_argument("--min-elevation", type=float, default=25.0, help="Minimum GSL elevation threshold in degrees (default: 25.0).")
    net_group.add_argument("--inter-plane-strategy", type=str, default="closest", choices=["grid", "closest", "closest_adj_plane", "furthest", "plane_agnostic", "knn", "none"], help="Strategy for inter-plane ISLs: 'closest' (closest across any plane), 'closest_adj_plane' (closest in adjacent plane), 'furthest' (furthest across any plane), 'grid', or 'none' (default: 'closest').")
    net_group.add_argument("--gsl-strategy", type=str, default="closest_k", choices=["closest", "closest_k", "all_visible"], help="Strategy for GSL connections ('closest', 'closest_k', or 'all_visible', default: 'closest_k').")
    net_group.add_argument("--max-gsl-links", type=int, default=8, help="Maximum GSL links per Ground Station for closest_k strategy (default: 8).")

    fail_group.add_argument("--max-failures", "-k", type=int, default=6, help="Maximum number of simultaneous link failures K (default: 6).")
    fail_group.add_argument("--failure-strategy", type=str, default="hybrid", choices=["random", "targeted", "hybrid"], help="Strategy for link failure generation: 'random' (uniform across graph), 'targeted' (specifically along calculated active shortest paths), or 'hybrid' (mix of targeted and random; default).")
    fail_group.add_argument("--hybrid-ratio", "--hybrid-split", dest="hybrid_ratio", type=float, default=0.5, help="Fraction of failures that are targeted in 'hybrid' failure strategy (float from 0.0 to 1.0, default: 0.5 for 50%% targeted / 50%% random).")
    
    args = parser.parse_args()
    
    import numpy as np
    from concurrent.futures import ProcessPoolExecutor, as_completed
    try:
        from tqdm import tqdm
        TQDM_AVAILABLE = True
    except ImportError:
        TQDM_AVAILABLE = False
    
    # Auto-resolve ground stations file if not specified
    if args.stations_file is None:
        possible_paths = [
            "ground_stations.json",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ground_stations.json"),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "ground_stations.json")
        ]
        for p in possible_paths:
            if os.path.exists(p):
                if args.target_destination:
                    try:
                        with open(p, "r") as f_check:
                            gs_data = json.load(f_check)
                        if any(str(item.get("id", "")).lower() == str(args.target_destination).lower() for item in gs_data):
                            args.stations_file = os.path.abspath(p)
                            break
                    except Exception:
                        pass
                else:
                    args.stations_file = os.path.abspath(p)
                    break

    # Pre-flight check: verify target_destination exists
    if args.target_destination:
        _, _, _, _, _, sample_gs = get_run_config(1, args)
        gs_ids = [gs.station_id for gs in sample_gs]
        target_str = str(args.target_destination).strip().lower()
        found = any(gs.lower() == target_str or target_str in gs.lower() for gs in gs_ids)
        if not found:
            raise ValueError(
                f"Target destination '{args.target_destination}' was not found in ground stations!\n"
                f"Available ground stations: {gs_ids}\n"
                f"Please provide the path to ground stations via --stations <path/to/ground_stations.json>."
            )

    os.makedirs(args.dir, exist_ok=True)
    
    timesteps = list(np.arange(0.0, args.duration, args.step))
    num_timesteps = len(timesteps)
    
    task_list = []
    for run_idx in range(1, args.runs + 1):
        for t_idx, t in enumerate(timesteps):
            task_list.append((run_idx, t_idx, float(t), args))
            
    num_workers = min(args.workers, len(task_list)) if args.workers > 0 else 1
    
    print("=" * 70)
    print(f"Starting batch simulation to generate {args.runs} dataset run(s)...")
    print(f"Output Directory: {os.path.abspath(args.dir)}")
    print(f"Parallel Workers: {num_workers} CPU process(es) (across {len(task_list)} total timestep tasks)")
    if args.stations_file is not None:
        print(f"Ground Stations: Loading from '{args.stations_file}'")
    else:
        print(f"Ground Stations: Generating {args.num_rand_stations} random stations per run")
    if args.random_constellation:
        print(f"Constellation Geometry: Random Walker configuration per run")
    else:
        print(f"Constellation Geometry: Fixed Walker {args.inclination}° {args.num_sats}/{args.planes}/{args.phasing} at {args.altitude}km altitude")
    print(f"Simulation parameters: Duration = {args.duration}s, Step = {args.step}s ({num_timesteps} steps/run), Max ISL = {args.max_isl/1000.0:.0f}km, Strategy = {args.inter_plane_strategy}")
    if args.target_destination:
        print(f"Target Destination: Single destination mode targeting '{args.target_destination}'")
    else:
        print(f"Target Destination: Random destination sampling across graph")
    if args.failure_strategy == 'hybrid':
        print(f"Failure Strategy: '{args.failure_strategy}' ({args.hybrid_ratio:.0%} targeted / {1.0 - args.hybrid_ratio:.0%} random, max failures = {args.max_failures})")
    else:
        print(f"Failure Strategy: '{args.failure_strategy}' (max failures = {args.max_failures})")
    print("=" * 70)
    
    # Store records per run: run_idx -> {t_idx: (top_rec, rout_rec)}
    run_records = {run_idx: {} for run_idx in range(1, args.runs + 1)}
    saved_runs = set()
    
    pbar = tqdm(total=len(task_list), desc="Generating Timestep Snapshots", unit="task") if TQDM_AVAILABLE else None

    if num_workers > 1:
        executor = ProcessPoolExecutor(max_workers=num_workers)
        try:
            futures = [executor.submit(process_timestep_task, task) for task in task_list]
            for future in as_completed(futures):
                run_idx, t_idx, top_str, rout_str = future.result()
                run_records[run_idx][t_idx] = (top_str, rout_str)
                if pbar is not None:
                    pbar.update(1)
                else:
                    print(f" [Step {t_idx+1}/{num_timesteps} of Run {run_idx}] Timestep {timesteps[t_idx]}s computed", flush=True)
                
                # If all timesteps for this run have completed, save dataset files
                if len(run_records[run_idx]) == num_timesteps and run_idx not in saved_runs:
                    save_run_dataset(run_idx, timesteps, run_records[run_idx], args.dir, pbar=pbar)
                    saved_runs.add(run_idx)
        except KeyboardInterrupt:
            if pbar is not None:
                pbar.close()
            print("\n[!] Simulation interrupted by user. Terminating worker processes...", flush=True)
            import signal
            for pid in list(getattr(executor, '_processes', {}).keys()):
                try:
                    os.kill(pid, signal.SIGKILL)
                except Exception:
                    pass
            executor.shutdown(wait=False, cancel_futures=True)
            sys.exit(130)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
    else:
        for task in task_list:
            run_idx, t_idx, top_str, rout_str = process_timestep_task(task)
            run_records[run_idx][t_idx] = (top_str, rout_str)
            if pbar is not None:
                pbar.update(1)
            else:
                print(f" [Step {t_idx+1}/{num_timesteps} of Run {run_idx}] Timestep {timesteps[t_idx]}s computed", flush=True)
            if len(run_records[run_idx]) == num_timesteps and run_idx not in saved_runs:
                save_run_dataset(run_idx, timesteps, run_records[run_idx], args.dir, pbar=pbar)
                saved_runs.add(run_idx)

    if pbar is not None:
        pbar.close()
                
    print("\n" + "=" * 70)
    print(f"Batch generation completed successfully! {args.runs} run(s) generated in '{args.dir}'.")
    print("=" * 70)

if __name__ == "__main__":
    main()

