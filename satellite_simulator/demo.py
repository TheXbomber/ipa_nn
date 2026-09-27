import os
import json
import argparse

from src import (
    WalkerDeltaConstellation,
    GroundStation,
    SatelliteRoutingSimulator,
    create_animated_3d_visualization,
    export_visualization_html
)

def load_ground_stations_from_json(json_path: str) -> list[GroundStation]:
    """
    Loads ground stations from a JSON file containing an array of objects with id, lat, lon.
    """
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

def main(
    T=100, P=5, F=2, inc=53.0, alt=550.0,
    gs_1="London", gs_2="Tokyo", stations_file=None,
    duration=1800.0, step=60.0,
    min_elevation=25.0, inter_plane_strategy='closest', gsl_strategy='all_visible',
    export_dataset=True, visualization=True
):
    print("=" * 60)
    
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
        gsl_strategy=gsl_strategy
    )

    # Run Simulation
    steps_count = int(duration / step) if step > 0 else 0
    print(f"Running simulation for {duration / 60:.1f} minutes in {steps_count} steps (step = {step}s)...")
    
    sim_results = simulator.run_simulation(duration_s=duration, step_s=step)
    
    # Print quick summary of metrics
    df = simulator.get_metrics_dataframe()
    print("\nSimulation Metrics Summary:")
    print(df.to_string(index=False, formatters={
        'connected_fraction': '{:,.1%}'.format,
        'avg_latency_ms': '{:,.2f} ms'.format,
        'max_latency_ms': '{:,.2f} ms'.format,
        'avg_hops': '{:,.2f}'.format,
        'time': '{:,.0f}s'.format
    }))
    
    # Export dataset for AI training
    if export_dataset:
        output_dir = './demo_data'
        print(f"\nExporting dataset to directory '{output_dir}'...")
        simulator.export_dataset(sim_results, output_dir)
        print(f" - Created {os.path.join(output_dir, 'topology_dataset.jsonl')}")
        print(f" - Created {os.path.join(output_dir, 'routing_dataset.jsonl')}")
    else:
        print("\nSkipping dataset export (--no-export-dataset).")

    # Generate a 3D HTML visualization
    if visualization:
        highlight_pair = (gs_1, gs_2)
        print(f"\nGenerating 3D interactive visualization with timestep slider for {highlight_pair[0]} <-> {highlight_pair[1]}...")
        
        fig = create_animated_3d_visualization(
            sim_results=sim_results,
            highlight_pair=highlight_pair,
            title="Satellite Network Routing Simulation"
        )
        
        viz_path = "satellite_network_simulation.html"
        export_visualization_html(fig, viz_path)
        print(f"3D Animated Visualization saved as: {os.path.abspath(viz_path)}")
    else:
        print("\nSkipping 3D visualization generation (--no-visualization).")
        
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Walker Delta Constellation Routing Simulation")
    parser.add_argument("-T", "--satellites", type=int, default=100, help="Total number of satellites (default: 100)")
    parser.add_argument("-P", "--planes", type=int, default=5, help="Number of orbital planes (default: 5)")
    parser.add_argument("-F", "--phasing", type=int, default=2, help="Phasing parameter (default: 2)")
    parser.add_argument("-i", "--inclination", type=float, default=53.0, help="Inclination in degrees (default: 53.0)")
    parser.add_argument("-a", "--altitude", type=float, default=550.0, help="Altitude in km (default: 550.0)")
    parser.add_argument("-gs1", "--ground_station_1", type=str, default="London", help="First ground station (default: London)")
    parser.add_argument("-gs2", "--ground_station_2", type=str, default="Tokyo", help="Second ground station (default: Tokyo)")
    parser.add_argument("--stations", "--stations-file", dest="stations_file", type=str, default=None, help="Path to JSON file specifying custom ground stations")
    parser.add_argument("-d", "--duration", type=float, default=1800.0, help="Simulation duration in seconds (default: 1800.0s / 30 mins)")
    parser.add_argument("-s", "--step", "--timestep", dest="step", type=float, default=60.0, help="Simulation time step in seconds (default: 60.0s)")
    parser.add_argument("--min-elevation", type=float, default=25.0, help="Minimum GSL elevation threshold in degrees (default: 25.0)")
    parser.add_argument("--inter-plane-strategy", type=str, default="closest", choices=["grid", "closest", "none"], help="Strategy for inter-plane ISLs (default: 'closest')")
    parser.add_argument("--gsl-strategy", type=str, default="closest_k", choices=["closest", "closest_k", "all_visible"], help="Strategy for GSL connections (default: 'closest_k')")
    parser.add_argument("--max-gsl-links", type=int, default=8, help="Maximum GSL links per Ground Station for closest_k strategy (default: 8)")
    parser.add_argument("--export-dataset", action=argparse.BooleanOptionalAction, default=True, help="Export topology and routing dataset JSONL files (default: True). Use --no-export-dataset to skip.")
    parser.add_argument("--visualization", "--viz", dest="visualization", action=argparse.BooleanOptionalAction, default=True, help="Generate interactive 3D HTML visualization (default: True). Use --no-visualization to skip.")
    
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
        export_dataset=args.export_dataset,
        visualization=args.visualization
    )
