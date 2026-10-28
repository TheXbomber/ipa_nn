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
                 max_isl_distance: float = 4500000.0, min_elevation_deg: float = 25.0,
                 inter_plane_strategy: str = 'closest', gsl_strategy: str = 'closest_k',
                 max_gsl_links: int = 8, max_node_degree: int = 8, max_inter_isl: int = 2,
                 atmosphere_margin_m: float = 80000.0, k_paths: int = 2, weight_alpha: float = 1.0):
        
        self.constellation = constellation
        self.ground_stations = ground_stations
        
        self.topology_builder = NetworkTopology(
            constellation=constellation,
            ground_stations=ground_stations,
            max_isl_distance=max_isl_distance,
            min_elevation_deg=min_elevation_deg,
            inter_plane_strategy=inter_plane_strategy,
            gsl_strategy=gsl_strategy,
            max_gsl_links=max_gsl_links,
            max_node_degree=max_node_degree,
            max_inter_isl=max_inter_isl,
            atmosphere_margin_m=atmosphere_margin_m,
            k_paths=k_paths,
            weight_alpha=weight_alpha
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
        # Build the network topology graph at time t
        G = self.topology_builder.build_graph(t)
        
        # Compute shortest paths between all pairs of ground stations
        paths = self.routing_solver.solve_all_ground_station_pairs(G, self.ground_stations)
        
        # Compute network performance metrics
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

    def export_dataset(self, sim_results: dict[float, tuple[nx.Graph, list[dict]]], output_dir: str,
                       topology_filename: str = 'topology_dataset.jsonl',
                       routing_filename: str = 'routing_dataset.jsonl',
                       failed_edges_per_step: dict[float, list] = None):
        """
        Exports the simulation results into structured training datasets for AI modeling.
        Includes failure states and hop-by-hop LOCAL rerouting records as specified in the IPA paper.
        
        Args:
            sim_results: Output of run_simulation.
            output_dir: Directory where the datasets will be saved.
            topology_filename: Filename for the topology dataset.
            routing_filename: Filename for the routing dataset.
            failed_edges_per_step: Dict mapping timestep -> list of failed edges.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        topology_file = os.path.join(output_dir, topology_filename)
        routing_file = os.path.join(output_dir, routing_filename)
        
        if failed_edges_per_step is None:
            failed_edges_per_step = {}

        with open(topology_file, 'w') as f_top, open(routing_file, 'w') as f_rout:
            for t, (G, paths) in sim_results.items():
                failed_edges = failed_edges_per_step.get(t, [])
                failed_set = set(frozenset(e) for e in failed_edges)

                # --- Export Topology ---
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
                f_top.write(json.dumps(top_record) + '\n')
                
                # --- Export Hop-by-Hop LOCAL Rerouting Dataset ---
                local_records = []
                nodes_list = list(G.nodes())
                # Sample source-destination pairs for dataset generation
                num_nodes = len(nodes_list)
                if num_nodes > 1:
                    for src in nodes_list:
                        # Select up to 10 random targets per source node
                        targets = np.random.choice([n for n in nodes_list if n != src], size=min(10, num_nodes - 1), replace=False)
                        for dst in targets:
                            hops = self.routing_solver.solve_local_reroute(G, failed_set, src, dst)
                            local_records.extend(hops)
                rout_record = {
                    'timestep': float(t),
                    'local_hop_records': local_records
                }
                f_rout.write(json.dumps(rout_record) + '\n')

import numpy as np # import here to satisfy the internal import dependencies
