import os
import json
import pandas as pd
import networkx as nx
from src.constellation import WalkerDeltaConstellation
from src.ground_station import GroundStation
from src.topology import NetworkTopology
from src.routing import RoutingSolver

class SatelliteRoutingSimulator:
    """
    Orchestrates the satellite routing simulation over time steps.
    Supports running the simulation, tracking metrics, and exporting training data.
    """
    def __init__(self, constellation: WalkerDeltaConstellation, ground_stations: list[GroundStation],
                 max_isl_distance: float = 5000000.0, min_elevation_deg: float = 10.0,
                 inter_plane_strategy: str = 'grid', gsl_strategy: str = 'closest',
                 atmosphere_margin_m: float = 80000.0):
        
        self.constellation = constellation
        self.ground_stations = ground_stations
        
        self.topology_builder = NetworkTopology(
            constellation=constellation,
            ground_stations=ground_stations,
            max_isl_distance=max_isl_distance,
            min_elevation_deg=min_elevation_deg,
            inter_plane_strategy=inter_plane_strategy,
            gsl_strategy=gsl_strategy,
            atmosphere_margin_m=atmosphere_margin_m
        )
        
        self.routing_solver = RoutingSolver()
        self.metrics_history = []

    def run_step(self, t: float) -> tuple[nx.Graph, list[dict]]:
        """
        Runs a single simulation step at time t.
        
        Args:
            t: Time in seconds since t=0.
            
        Returns:
            A tuple of (Graph at t, list of ground-station-to-ground-station paths details).
        """
        # 1. Build the network topology graph at time t
        G = self.topology_builder.build_graph(t)
        
        # 2. Compute shortest paths between all pairs of ground stations
        paths = self.routing_solver.solve_all_ground_station_pairs(G, self.ground_stations)
        
        # 3. Compute network performance metrics
        metrics = self.routing_solver.compute_network_metrics(G, self.ground_stations)
        metrics['time'] = t
        self.metrics_history.append(metrics)
        
        return G, paths

    def run_simulation(self, duration_s: float, step_s: float) -> dict[float, tuple[nx.Graph, list[dict]]]:
        """
        Runs the simulation over a duration with a specific time step.
        
        Args:
            duration_s: Total simulation duration in seconds.
            step_s: Time step in seconds.
            
        Returns:
            Dictionary mapping timestamp -> (Graph, paths_list)
        """
        results = {}
        self.metrics_history = [] # reset history
        
        timesteps = np.arange(0.0, duration_s, step_s)
        for t in timesteps:
            G, paths = self.run_step(t)
            results[t] = (G, paths)
            
        return results

    def get_metrics_dataframe(self) -> pd.DataFrame:
        """
        Returns the collected metrics history as a Pandas DataFrame.
        """
        return pd.DataFrame(self.metrics_history)

    def export_dataset(self, sim_results: dict[float, tuple[nx.Graph, list[dict]]], output_dir: str):
        """
        Exports the simulation results into structured training datasets for AI modeling.
        
        Saves two main JSON Lines datasets:
        1. topology_dataset.jsonl: Holds the network topology structure at each timestep (nodes & active edges).
        2. routing_dataset.jsonl: Holds shortest-path routing queries and ground-truth routing tables.
        
        Args:
            sim_results: Output of run_simulation.
            output_dir: Directory where the datasets will be saved.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        topology_file = os.path.join(output_dir, 'topology_dataset.jsonl')
        routing_file = os.path.join(output_dir, 'routing_dataset.jsonl')
        
        with open(topology_file, 'w') as f_top, open(routing_file, 'w') as f_rout:
            for t, (G, paths) in sim_results.items():
                
                # --- Export Topology ---
                nodes_data = {}
                for node, data in G.nodes(data=True):
                    # Convert np.ndarray position to list for JSON serialization
                    pos_list = data['pos'].tolist() if isinstance(data['pos'], np.ndarray) else list(data['pos'])
                    nodes_data[node] = {
                        'type': data['type'],
                        'pos': pos_list,
                        'plane': data.get('plane', None),
                        'sat_idx': data.get('sat_idx', None)
                    }
                    
                edges_data = []
                for u, v, data in G.edges(data=True):
                    edges_data.append({
                        'source': u,
                        'target': v,
                        'type': data['type'],
                        'weight': float(data['weight']),
                        'distance': float(data['distance'])
                    })
                    
                top_record = {
                    'timestep': float(t),
                    'nodes': nodes_data,
                    'edges': edges_data
                }
                f_top.write(json.dumps(top_record) + '\n')
                
                # --- Export Routing Paths & Next-Hops ---
                # Generate next-hop tables for all satellites and ground stations to help train local next-hop classifiers
                routing_tables = {}
                for node in G.nodes():
                    routing_tables[node] = self.routing_solver.get_routing_table(G, node)
                
                # Ground Station pair paths
                gs_paths = []
                for p in paths:
                    gs_paths.append({
                        'src': p['src'],
                        'dst': p['dst'],
                        'path': p['path'],
                        'latency_ms': float(p['latency_ms']) if p['latency_ms'] != float('inf') else None,
                        'hops': int(p['hops']) if p['path'] is not None else 0,
                    })
                    
                rout_record = {
                    'timestep': float(t),
                    'gs_pair_paths': gs_paths,
                    'next_hop_tables': routing_tables
                }
                f_rout.write(json.dumps(rout_record) + '\n')

import numpy as np # import here to satisfy the internal import dependencies
