import os
from src import (
    WalkerDeltaConstellation,
    GroundStation,
    SatelliteRoutingSimulator,
    create_animated_3d_visualization,
    export_visualization_html
)

def main():
    print("=" * 60)
    # 1. Define Walker Delta constellation: 100 satellites, 5 planes, phasing 2
    # This is a 53-degree inclined constellation at 550 km altitude.
    T = 100
    P = 5
    F = 2
    inc = 53.0
    alt = 550.0
    
    print(f"Initializing Walker Delta Constellation: {inc:g}° {T}/{P}/{F} at {alt} km altitude...")
    constellation = WalkerDeltaConstellation(T=T, P=P, F=F, i_deg=inc, h_km=alt)
    print(f"Total satellites generated: {len(constellation.satellites)}")
    
    # 2. Define Ground Stations across the globe
    print("\nDefining Ground Stations...")
    ground_stations = [
        GroundStation("New York", 40.7128, -74.0060),
        GroundStation("London", 51.5074, -0.1278),
        GroundStation("Tokyo", 35.6762, 139.6503),
        GroundStation("Sydney", -33.8688, 151.2093),
        GroundStation("Cape Town", -33.9249, 18.4241)
    ]
    for gs in ground_stations:
        print(f" - {gs.station_id}: Lat {gs.lat_deg}°, Lon {gs.lon_deg}°")

    # 3. Create Simulator
    print("\nInitializing Simulator...")
    # GSL elevation threshold is set to 15 degrees, ISLs up to 4500 km
    simulator = SatelliteRoutingSimulator(
        constellation=constellation,
        ground_stations=ground_stations,
        max_isl_distance=4500000.0,
        min_elevation_deg=15.0,
        inter_plane_strategy='closest', # Try 'grid' or 'closest'
        gsl_strategy='closest'       # Connect each GS to closest visible satellite
    )

    # 4. Run Simulation over 30 minutes (1800 seconds) with a 60 second step size
    duration = 1800.0
    step = 60.0
    steps_count = int(duration / step)
    print(f"Running simulation for {duration / 60:.0f} minutes in {steps_count} steps...")
    
    sim_results = simulator.run_simulation(duration_s=duration, step_s=step)
    
    # 5. Print quick summary of metrics
    df = simulator.get_metrics_dataframe()
    print("\nSimulation Metrics Summary:")
    print(df.to_string(index=False, formatters={
        'connected_fraction': '{:,.1%}'.format,
        'avg_latency_ms': '{:,.2f} ms'.format,
        'max_latency_ms': '{:,.2f} ms'.format,
        'avg_hops': '{:,.2f}'.format,
        'time': '{:,.0f}s'.format
    }))
    
    # 6. Export dataset for AI training
    output_dir = './dataset'
    print(f"\nExporting dataset to directory '{output_dir}'...")
    simulator.export_dataset(sim_results, output_dir)
    print(f" - Created {os.path.join(output_dir, 'topology_dataset.jsonl')}")
    print(f" - Created {os.path.join(output_dir, 'routing_dataset.jsonl')}")

    # 7. Generate a 3D HTML visualization with a slider for all timesteps
    # We will track the routing path between London and Tokyo (which was connected at t=0)
    # to show off dynamic link transitions.
    highlight_pair = ("London", "Tokyo")
    print(f"\nGenerating 3D interactive visualization with timestep slider for {highlight_pair[0]} <-> {highlight_pair[1]}...")
    
    fig = create_animated_3d_visualization(
        sim_results=sim_results,
        highlight_pair=highlight_pair,
        title="Satellite Network Routing Simulation"
    )
    
    viz_path = "satellite_network_simulation.html"
    export_visualization_html(fig, viz_path)
    print(f"3D Animated Visualization saved as: {os.path.abspath(viz_path)}")
    print("=" * 60)

if __name__ == "__main__":
    main()
