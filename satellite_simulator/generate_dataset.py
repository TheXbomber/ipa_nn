import os
import argparse
import numpy as np
import random
from src import (
    WalkerDeltaConstellation,
    GroundStation,
    SatelliteRoutingSimulator
)

def load_ground_stations_from_json(json_path: str) -> list[GroundStation]:
    """
    Loads ground stations from a JSON file containing an array of objects with id, lat, lon (if we don't generate them randomly).
    """
    import json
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

def generate_random_ground_stations(num_stations: int) -> list[GroundStation]:
    """
    Generates a list of GroundStation objects distributed uniformly on the Earth's surface (if we don't load them from the JSON file).
    """
    stations = []
    for idx in range(num_stations):
        # Uniform distribution on a sphere:
        # Longitude is uniformly distributed between -180 and 180 degrees
        lon = np.random.uniform(-180.0, 180.0)
        # Latitude is distributed such that sin(latitude) is uniform between -1 and 1
        sin_lat = np.random.uniform(-1.0, 1.0)
        lat = np.degrees(np.arcsin(sin_lat))
        
        station_id = f"gs_{idx+1}"
        stations.append(GroundStation(station_id, lat, lon))
    return stations

def get_random_walker_config():
    """
    Generates a random valid Walker Delta constellation configuration (if we don't use the fixed one).
    """
    # Realistic options for Low Earth Orbit constellations
    planes_options = [4, 5, 6, 8, 10]
    sats_per_plane_options = [10, 12, 16, 20, 24]
    inclinations = [30.0, 45.0, 53.0, 70.0, 85.0, 97.4]
    altitudes_km = [500.0, 550.0, 600.0, 750.0, 900.0, 1100.0]
    
    P = random.choice(planes_options)
    S = random.choice(sats_per_plane_options)
    T = P * S
    
    # Phasing parameter F must be an integer between 0 and P-1
    F = random.randint(0, P - 1)
    
    inc = random.choice(inclinations)
    alt = random.choice(altitudes_km)
    
    return T, P, F, inc, alt

def main():
    parser = argparse.ArgumentParser(description="Batch Satellite Constellation Simulator for ML Dataset Generation.")
    parser.add_argument("--runs", type=int, default=5, help="Number of simulation runs to generate (default: 5).")
    parser.add_argument("--dir", "-d", type=str, required=True, help="Output directory for training datasets.")
    parser.add_argument("--duration", type=float, default=600.0, help="Simulation duration per run in seconds (default: 600.0s).")
    parser.add_argument("--step", type=float, default=60.0, help="Time step in seconds (default: 60.0s).")
    parser.add_argument("--stations", "--stations-file", dest="stations_file", type=str, default=None, help="Path to JSON file specifying custom ground stations.")
    parser.add_argument("--num-rand-stations", type=int, default=6, help="Number of ground stations to generate per run (default: 6).")
    parser.add_argument("--max-failures", "-k", type=int, default=6, help="Maximum number of simultaneous link failures K (default: 6).")
    parser.add_argument("--max-isl", type=float, default=4500000.0, help="Maximum ISL distance in meters (default: 4500000.0 = 4500km).")
    parser.add_argument("--inter-plane-strategy", type=str, default="closest", choices=["grid", "closest", "none"], help="Strategy for inter-plane ISLs ('grid', 'closest', or 'none', default: 'closest').")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42).")
    
    # Constellation parameters
    parser.add_argument("--fixed-constellation", action=argparse.BooleanOptionalAction, default=True, help="Use fixed constellation geometry across runs (default: True). Use --no-fixed-constellation for random per run.")
    parser.add_argument("--num-sats", "--sats", type=int, default=100, help="Total number of satellites T for fixed constellation (default: 100).")
    parser.add_argument("--planes", type=int, default=10, help="Number of orbital planes P for fixed constellation (default: 10).")
    parser.add_argument("--phasing", type=int, default=1, help="Phasing parameter F for fixed constellation (default: 1).")
    parser.add_argument("--inclination", "--inc", type=float, default=53.0, help="Inclination in degrees for fixed constellation (default: 53.0).")
    parser.add_argument("--altitude", "--alt", type=float, default=550.0, help="Altitude in km for fixed constellation (default: 550.0).")
    
    args = parser.parse_args()
    
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        
    os.makedirs(args.dir, exist_ok=True)
    
    print("=" * 70)
    print(f"Starting batch simulation to generate {args.runs} datasets...")
    print(f"Output Directory: {os.path.abspath(args.dir)}")
    if args.stations_file is not None:
        print(f"Ground Stations: Loading from '{args.stations_file}'")
    else:
        print(f"Ground Stations: Generating {args.num_rand_stations} random stations per run")
    if args.fixed_constellation:
        print(f"Constellation Geometry: Fixed Walker {args.inclination}° {args.num_sats}/{args.planes}/{args.phasing} at {args.altitude}km altitude")
    else:
        print(f"Constellation Geometry: Random Walker configuration per run")
    print(f"Simulation parameters: Duration = {args.duration}s, Step = {args.step}s, Max ISL = {args.max_isl/1000.0:.0f}km, Strategy = {args.inter_plane_strategy}")
    print("=" * 70)
    
    # Fixed reference constellation configuration
    fixed_config = (args.num_sats, args.planes, args.phasing, args.inclination, args.altitude)

    for run_idx in range(1, args.runs + 1):
        if args.fixed_constellation:
            T, P, F, inc, alt = fixed_config
        else:
            T, P, F, inc, alt = get_random_walker_config()
        
        print(f"\n[Run {run_idx}/{args.runs}] Config: Walker {inc}° {T}/{P}/{F} at {alt} km altitude")
        
        if args.stations_file is not None and os.path.exists(args.stations_file):
            ground_stations = load_ground_stations_from_json(args.stations_file)
        else:
            ground_stations = generate_random_ground_stations(args.num_rand_stations)
        constellation = WalkerDeltaConstellation(T=T, P=P, F=F, i_deg=inc, h_km=alt)
        
        simulator = SatelliteRoutingSimulator(
            constellation=constellation,
            ground_stations=ground_stations,
            max_isl_distance=args.max_isl,
            min_elevation_deg=25,
            inter_plane_strategy=args.inter_plane_strategy,
            gsl_strategy='closest'
        )
        
        sim_results = simulator.run_simulation(duration_s=args.duration, step_s=args.step)
        
        # Inject random link failures (0 to max_failures) per timestep
        failed_edges_per_step = {}
        for t, (G, _) in sim_results.items():
            num_failures = random.randint(0, args.max_failures)
            all_edges = list(G.edges())
            if all_edges and num_failures > 0:
                selected_indices = np.random.choice(len(all_edges), size=min(num_failures, len(all_edges)), replace=False)
                failed_edges_per_step[t] = [all_edges[idx] for idx in selected_indices]
            else:
                failed_edges_per_step[t] = []
        
        top_filename = f"topology_run{run_idx}.jsonl"
        rout_filename = f"routing_run{run_idx}.jsonl"
        
        simulator.export_dataset(
            sim_results=sim_results,
            output_dir=args.dir,
            topology_filename=top_filename,
            routing_filename=rout_filename,
            failed_edges_per_step=failed_edges_per_step
        )
        
        print(f" -> Saved: {top_filename} and {rout_filename}")
        
    print("\n" + "=" * 70)
    print(f"Batch generation completed successfully! {args.runs} runs generated in '{args.dir}'.")
    print("=" * 70)

if __name__ == "__main__":
    main()
