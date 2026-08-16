import os
import argparse
import numpy as np
import random
from src import (
    WalkerDeltaConstellation,
    GroundStation,
    SatelliteRoutingSimulator
)

def generate_random_ground_stations(num_stations: int) -> list[GroundStation]:
    """
    Generates a list of GroundStation objects distributed uniformly on the Earth's surface.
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
    Generates a random valid Walker Delta constellation configuration.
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
    parser.add_argument("--runs", type=int, default=10, help="Number of simulation runs to generate.")
    parser.add_argument("--dir", type=str, default="./dataset", help="Output directory for training datasets.")
    parser.add_argument("--duration", type=float, default=1200.0, help="Simulation duration per run in seconds.")
    parser.add_argument("--step", type=float, default=60.0, help="Time step in seconds.")
    parser.add_argument("--stations", type=int, default=8, help="Number of ground stations to generate per run.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    
    args = parser.parse_args()
    
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        
    os.makedirs(args.dir, exist_ok=True)
    
    print("=" * 70)
    print(f"Starting batch simulation to generate {args.runs} datasets...")
    print(f"Output Directory: {os.path.abspath(args.dir)}")
    print(f"Simulation parameters: Duration = {args.duration}s, Step = {args.step}s, Stations/run = {args.stations}")
    print("=" * 70)
    
    for run_idx in range(1, args.runs + 1):
        # 1. Generate random Walker constellation
        T, P, F, inc, alt = get_random_walker_config()
        
        print(f"\n[Run {run_idx}/{args.runs}] Config: Walker {inc}° {T}/{P}/{F} at {alt} km altitude")
        print(f" -> Generating {args.stations} ground stations...")
        ground_stations = generate_random_ground_stations(args.stations)
        
        # 2. Initialize constellation
        constellation = WalkerDeltaConstellation(T=T, P=P, F=F, i_deg=inc, h_km=alt)
        
        # 3. Setup simulator
        # Using a line-of-sight threshold and realistic parameters
        simulator = SatelliteRoutingSimulator(
            constellation=constellation,
            ground_stations=ground_stations,
            max_isl_distance=4500000.0,  # 4500 km max range
            min_elevation_deg=10.0,      # 10 degrees min elevation GSL
            inter_plane_strategy='closest',
            gsl_strategy='closest'
        )
        
        # 4. Run simulation
        print(f" -> Simulating {int(args.duration/args.step)} timesteps...")
        sim_results = simulator.run_simulation(duration_s=args.duration, step_s=args.step)
        
        # 5. Export dataset files with the specific format expected by the ML Agent:
        # topology_run{run_id}.jsonl and routing_run{run_id}.jsonl
        top_filename = f"topology_run{run_idx}.jsonl"
        rout_filename = f"routing_run{run_idx}.jsonl"
        
        simulator.export_dataset(
            sim_results=sim_results,
            output_dir=args.dir,
            topology_filename=top_filename,
            routing_filename=rout_filename
        )
        
        # Print metrics summary
        df = simulator.get_metrics_dataframe()
        avg_conn = df['connected_fraction'].mean()
        avg_lat = df[df['avg_latency_ms'] != float('inf')]['avg_latency_ms'].mean()
        print(f" -> Finished. Avg Connectivity: {avg_conn:.1%}, Avg Latency: {avg_lat:.2f} ms")
        print(f" -> Saved: {top_filename} and {rout_filename}")
        
    print("\n" + "=" * 70)
    print(f"Batch generation completed successfully! {args.runs} runs generated in '{args.dir}'.")
    print("=" * 70)

if __name__ == "__main__":
    main()
