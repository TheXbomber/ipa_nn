#!/usr/bin/env python3
import os
import json
import argparse
import glob

def load_ground_stations_from_json(json_path: str):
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

def load_existing_dataset(dataset_path: str, run_idx: int = 0):
    """
    Loads network topology from an existing dataset JSONL file or directory containing topology dataset JSONL file(s).
    Reconstructs network graphs over timesteps, solves shortest paths for ground station pairs,
    and returns sim_results dictionary and metrics DataFrame.
    """
    import numpy as np
    import pandas as pd
    import networkx as nx
    from tqdm import tqdm
    from src import RoutingSolver

    if os.path.isdir(dataset_path):
        default_top = os.path.join(dataset_path, "topology_dataset.jsonl")
        if os.path.exists(default_top):
            jsonl_files = [default_top]
        else:
            jsonl_files = sorted(glob.glob(os.path.join(dataset_path, "topology*.jsonl")))
            if not jsonl_files:
                jsonl_files = sorted(glob.glob(os.path.join(dataset_path, "*.jsonl")))
            if jsonl_files:
                num_avail = len(jsonl_files)
                selected_run = run_idx if (isinstance(run_idx, int) and 0 <= run_idx < num_avail) else 0
                jsonl_files = [jsonl_files[selected_run]]
                if num_avail > 1:
                    print(f"Loaded run {selected_run+1} of {num_avail} ('{os.path.basename(jsonl_files[0])}') from '{dataset_path}'.")
    else:
        jsonl_files = [dataset_path]

    if not jsonl_files or not any(os.path.exists(f) for f in jsonl_files):
        raise FileNotFoundError(f"No topology dataset JSONL files found at: '{dataset_path}'")

    print(f"Loading topology dataset from {len(jsonl_files)} file(s)...")
    sim_results = {}
    metrics_history = []
    routing_solver = RoutingSolver()

    step_offset = 0.0
    for file_idx, jsonl_file in enumerate(jsonl_files):
        filename = os.path.basename(jsonl_file)
        with open(jsonl_file, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        desc_text = f"Loading topology ({filename})"
        for line in tqdm(lines, desc=desc_text, unit="step"):
            record = json.loads(line)
            t = float(record["timestep"]) + step_offset

            G = nx.Graph()
            for node_id, data in record.get("nodes", {}).items():
                G.add_node(
                    node_id,
                    type=data.get("type", "satellite"),
                    pos=np.array(data["pos"], dtype=float) if "pos" in data else np.zeros(3),
                    plane=data.get("plane"),
                    sat_idx=data.get("sat_idx")
                )

            failed_set = set()
            for fe in record.get("failed_edges", []):
                if isinstance(fe, (list, tuple)) and len(fe) == 2:
                    failed_set.add(frozenset({fe[0], fe[1]}))

            for edge in record.get("edges", []):
                u = edge["source"]
                v = edge["target"]
                is_failed = edge.get("failed", False) or (frozenset({u, v}) in failed_set)
                G.add_edge(
                    u, v,
                    type=edge.get("type", "intra_isl"),
                    weight=float(edge.get("weight", edge.get("distance", 0.0))),
                    distance=float(edge.get("distance", 0.0)),
                    failed=is_failed
                )

            # Ensure any additional failed_edges in record are added as failed edges in G
            for fe in record.get("failed_edges", []):
                if isinstance(fe, (list, tuple)) and len(fe) == 2:
                    u, v = fe[0], fe[1]
                    if u in G and v in G and not G.has_edge(u, v):
                        G.add_edge(u, v, type="intra_isl", weight=float('inf'), distance=0.0, failed=True)

            ground_stations = [n for n, d in G.nodes(data=True) if d.get("type") == "ground_station"]
            G_active = nx.subgraph_view(G, filter_edge=lambda u, v: not G[u][v].get("failed", False))
            paths = routing_solver.solve_all_ground_station_pairs(G_active, ground_stations)
            metrics = routing_solver.compute_network_metrics(G_active, ground_stations)
            metrics["time"] = t
            metrics_history.append(metrics)

            sim_results[t] = (G, paths)

        if sim_results:
            step_offset = max(sim_results.keys()) + 60.0

    df_metrics = pd.DataFrame(metrics_history)
    print(f"Successfully loaded {len(sim_results)} timesteps from dataset.")
    return sim_results, df_metrics

def main(
    T=100, P=5, F=2, inc=53.0, alt=550.0,
    gs_1=None, gs_2=None, stations_file=None,
    duration=1800.0, step=60.0,
    min_elevation=25.0, inter_plane_strategy='closest', gsl_strategy='all_visible',
    max_gsl_links=8,
    export_dataset=True, visualization="satellite_network_simulation.html", load_dataset=None, run_idx=0
):
    import pandas as pd
    from src import (
        WalkerDeltaConstellation,
        GroundStation,
        SatelliteRoutingSimulator,
        export_route_html
    )

    print("=" * 60)
    
    if load_dataset:
        print(f"Loading existing dataset from: {load_dataset}")
        sim_results, df = load_existing_dataset(load_dataset, run_idx=run_idx)
        export_dataset = False
    else:
        # Define Walker Delta constellation:
        # T satellites
        # P planes
        # F phasing
        # inc degree of inclination
        # alt km of altitude.
        print(f"Initializing Walker Delta Constellation: {inc:g}° {T}/{P}/{F} at {alt} km altitude...")
        constellation = WalkerDeltaConstellation(T=T, P=P, F=F, i_deg=inc, h_km=alt)
        print(f"Total satellites generated: {len(constellation.satellites)}")
        
        # Define Ground Stations
        print("\nDefining Ground Stations...")
        if stations_file is not None and os.path.exists(stations_file):
            print(f"Loading ground stations from file '{stations_file}'...")
            ground_stations = load_ground_stations_from_json(stations_file)
        else:
            if stations_file is not None:
                print(f"Warning: Ground stations file '{stations_file}' not found. Falling back to default list.")
            ground_stations = [
                GroundStation("New York", 40.7128, -74.0060),
                GroundStation("London", 51.5074, -0.1278),
                GroundStation("Tokyo", 35.6762, 139.6503),
                GroundStation("Sydney", -33.8688, 151.2093),
                GroundStation("Cape Town", -33.9249, 18.4241)
            ]
        for gs in ground_stations:
            print(f" - {gs.station_id}: Lat {gs.lat_deg}°, Lon {gs.lon_deg}°")

        # Create Simulator
        print("\nInitializing Simulator...")
        simulator = SatelliteRoutingSimulator(
            constellation=constellation,
            ground_stations=ground_stations,
            max_isl_distance=4500000.0, # ISLs can be up to 4500 km
            min_elevation_deg=min_elevation,
            inter_plane_strategy=inter_plane_strategy,
            gsl_strategy=gsl_strategy,
            max_gsl_links=max_gsl_links
        )

        # Run Simulation
        steps_count = int(duration / step) if step > 0 else 0
        print(f"Running simulation for {duration / 60:.1f} minutes in {steps_count} steps (step = {step}s)...")
        
        sim_results = simulator.run_simulation(duration_s=duration, step_s=step)
        df = simulator.get_metrics_dataframe()
    
    # Print quick summary of metrics
    print("\nSimulation Metrics Summary:")
    print(df.to_string(index=False, formatters={
        'connected_fraction': '{:,.1%}'.format,
        'avg_latency_ms': '{:,.2f} ms'.format,
        'max_latency_ms': '{:,.2f} ms'.format,
        'avg_hops': '{:,.2f}'.format,
        'time': '{:,.0f}s'.format
    }))
    
    # Export dataset for AI training
    if export_dataset and not load_dataset:
        output_dir = './demo_data'
        print(f"\nExporting dataset to directory '{output_dir}'...")
        simulator.export_dataset(sim_results, output_dir)
        print(f" - Created {os.path.join(output_dir, 'topology_dataset.jsonl')}")
        print(f" - Created {os.path.join(output_dir, 'routing_dataset.jsonl')}")
    else:
        if load_dataset:
            print("\nSkipping dataset export (dataset loaded from existing file).")
        else:
            print("\nSkipping dataset export (--no-export-dataset).")

    # Generate a 3D HTML visualization
    if visualization:
        if isinstance(visualization, str) and visualization.lower() not in ("true", "1", "yes"):
            viz_path = visualization
        else:
            viz_path = "satellite_network_simulation.html"
        if not viz_path.endswith('.html'):
            viz_path = f"{viz_path}.html"
        if gs_1 and gs_2:
            highlight_pair = (gs_1, gs_2)
            print(f"\nGenerating 3D interactive visualization with timestep slider for {highlight_pair[0]} <-> {highlight_pair[1]}...")
            title = f"Satellite Constellation Simulation: {highlight_pair[0]} ↔ {highlight_pair[1]}"
        else:
            highlight_pair = None
            print("\nGenerating 3D interactive visualization with timestep slider (full constellation network topology, no path)...")
            title = "Satellite Constellation Network Simulation"

        export_route_html(
            sim_results=sim_results,
            highlight_pair=highlight_pair,
            output_path=viz_path,
            title=title,
            show_progress=True
        )
        print(f"3D Animated Visualization saved as: {os.path.abspath(viz_path)}")
    else:
        print("\nSkipping 3D visualization generation (--no-visualization).")
        
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Walker Delta Constellation Routing Simulation",
        epilog=(
            "examples:\n"
            "  # Default demo (100 sats / 5 planes) with HTML animation.\n"
            "  python demo.py\n"
            "\n"
            "  # Larger constellation, custom endpoints, no dataset export.\n"
            "  python demo.py -T 960 -P 40 -F 1 -gs1 'New York' -gs2 Tokyo --no-export-dataset\n"
            "\n"
            "  # Replay an existing dataset instead of simulating a new one.\n"
            "  python demo.py --load-dataset demo_data --run-idx 0\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    constellation_group = parser.add_argument_group("constellation")
    stations_group = parser.add_argument_group("ground stations")
    sim_group = parser.add_argument_group("simulation")
    net_group = parser.add_argument_group("network topology")
    data_group = parser.add_argument_group("dataset")
    viz_group = parser.add_argument_group("visualization")

    constellation_group.add_argument("-T", "--satellites", type=int, default=100, help="Total number of satellites (default: 100)")
    constellation_group.add_argument("-P", "--planes", type=int, default=5, help="Number of orbital planes (default: 5)")
    constellation_group.add_argument("-F", "--phasing", type=int, default=2, help="Phasing parameter (default: 2)")
    constellation_group.add_argument("-i", "--inclination", type=float, default=53.0, help="Inclination in degrees (default: 53.0)")
    constellation_group.add_argument("-a", "--altitude", type=float, default=550.0, help="Altitude in km (default: 550.0)")

    stations_group.add_argument("-gs1", "--ground_station_1", "--ground-station-1", "--src", dest="ground_station_1", type=str, default=None, help="First ground station / source (default: None)")
    stations_group.add_argument("-gs2", "--ground_station_2", "--ground-station-2", "--dst", dest="ground_station_2", type=str, default=None, help="Second ground station / destination (default: None)")
    stations_group.add_argument("--stations", "--stations-file", dest="stations_file", type=str, default=None, help="Path to JSON file specifying custom ground stations (default: None, use the built-in New York / London / Tokyo / Sydney / Cape Town list)")

    sim_group.add_argument("-d", "--duration", type=float, default=1800.0, help="Simulation duration in seconds (default: 1800.0s / 30 mins)")
    sim_group.add_argument("-s", "--step", "--timestep", dest="step", type=float, default=60.0, help="Simulation time step in seconds (default: 60.0s)")

    net_group.add_argument("--min-elevation", type=float, default=25.0, help="Minimum GSL elevation threshold in degrees (default: 25.0)")
    net_group.add_argument("--inter-plane-strategy", type=str, default="closest", choices=["grid", "closest", "closest_adj_plane", "furthest", "plane_agnostic", "knn", "none"], help="Strategy for inter-plane ISLs: 'closest', 'closest_adj_plane', 'furthest', 'grid', 'none' (default: 'closest')")
    net_group.add_argument("--gsl-strategy", type=str, default="closest_k", choices=["closest", "closest_k", "all_visible"], help="Strategy for GSL connections (default: 'closest_k')")
    net_group.add_argument("--max-gsl-links", type=int, default=8, help="Maximum GSL links per Ground Station for closest_k strategy (default: 8)")

    data_group.add_argument("--load-dataset", "--load-dir", dest="load_dataset", type=str, default=None, help="Path to an existing dataset directory or topology_dataset.jsonl file to load instead of generating a new simulation (default: None)")
    data_group.add_argument("--run-idx", "--run", type=int, default=0, help="Run index to load from multi-run dataset directory (default: 0)")
    data_group.add_argument("--export-dataset", action=argparse.BooleanOptionalAction, default=True, help="Export topology and routing dataset JSONL files (default: True). Use --no-export-dataset to skip.")

    viz_group.add_argument("--visualization", "--viz", dest="visualization", nargs="?", const="satellite_network_simulation.html", default="satellite_network_simulation.html", help="Generate interactive 3D HTML visualization with optional file name (e.g. --visualization [file-name] or --viz [file-name], default: 'satellite_network_simulation.html').")
    viz_group.add_argument("--no-visualization", "--no-viz", dest="visualization", action="store_false", help="Skip 3D HTML visualization generation.")

    args = parser.parse_args()

    main(
        T=args.satellites,
        P=args.planes,
        F=args.phasing,
        inc=args.inclination,
        alt=args.altitude,
        gs_1=args.ground_station_1,
        gs_2=args.ground_station_2,
        stations_file=args.stations_file,
        duration=args.duration,
        step=args.step,
        min_elevation=args.min_elevation,
        inter_plane_strategy=args.inter_plane_strategy,
        gsl_strategy=args.gsl_strategy,
        max_gsl_links=args.max_gsl_links,
        export_dataset=args.export_dataset,
        visualization=args.visualization,
        load_dataset=args.load_dataset,
        run_idx=args.run_idx
    )


