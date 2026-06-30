import networkx as nx
import numpy as np

SPEED_OF_LIGHT = 299792458.0  # m/s

class RoutingSolver:
    """
    Solves routing problems on the satellite network graph.
    Assumes link weights correspond to physical distance (propagation latency).
    """
    def __init__(self, speed_of_light: float = SPEED_OF_LIGHT):
        self.c = speed_of_light

    def distance_to_latency_ms(self, distance_m: float) -> float:
        """
        Converts physical distance in meters to propagation delay in milliseconds.
        """
        return (distance_m / self.c) * 1000.0

    def solve_shortest_path(self, G: nx.Graph, source: str, target: str) -> dict:
        """
        Computes the shortest path (minimum propagation delay) between source and target.
        
        Args:
            G: NetworkX Graph.
            source: Node ID of the source.
            target: Node ID of the target.
            
        Returns:
            A dictionary containing:
                - 'path': List of node IDs in the path, or None if no path exists.
                - 'latency_ms': Total propagation latency in ms.
                - 'hops': Number of hops.
                - 'distance_m': Total path distance in meters.
        """
        if source not in G or target not in G:
            return {
                'path': None,
                'latency_ms': float('inf'),
                'hops': 0,
                'distance_m': float('inf')
            }
            
        try:
            # Dijkstra's algorithm using 'weight' (which represents distance)
            path = nx.dijkstra_path(G, source, target, weight='weight')
            
            # Calculate total path distance
            distance = 0.0
            for u, v in zip(path[:-1], path[1:]):
                distance += G[u][v]['weight']
                
            latency = self.distance_to_latency_ms(distance)
            hops = len(path) - 1
            
            return {
                'path': path,
                'latency_ms': latency,
                'hops': hops,
                'distance_m': distance
            }
        except nx.NetworkXNoPath:
            return {
                'path': None,
                'latency_ms': float('inf'),
                'hops': 0,
                'distance_m': float('inf')
            }

    def solve_all_ground_station_pairs(self, G: nx.Graph, ground_stations: list) -> list[dict]:
        """
        Computes shortest paths for all pairs of ground stations.
        
        Args:
            G: NetworkX Graph.
            ground_stations: List of GroundStation objects or station IDs.
            
        Returns:
            A list of dicts, each containing 'src', 'dst', 'path', 'latency_ms', and 'hops'.
        """
        station_ids = [gs.station_id if hasattr(gs, 'station_id') else gs for gs in ground_stations]
        results = []
        
        # Avoid duplicate pairs (bidirectional graph, path A -> B is same as B -> A)
        for i, src in enumerate(station_ids):
            for dst in station_ids[i+1:]:
                res = self.solve_shortest_path(G, src, dst)
                results.append({
                    'src': src,
                    'dst': dst,
                    'path': res['path'],
                    'latency_ms': res['latency_ms'],
                    'hops': res['hops'],
                    'distance_m': res['distance_m']
                })
                
        return results

    def get_routing_table(self, G: nx.Graph, source: str) -> dict[str, str]:
        """
        Computes the routing table for a given source node (satellite or ground station).
        Maps destination nodes to the next-hop node.
        
        Args:
            G: NetworkX Graph.
            source: Source node ID.
            
        Returns:
            Dictionary mapping destination node ID -> next-hop node ID.
        """
        if source not in G:
            return {}
            
        # Compute shortest path trees from source to all other reachable nodes
        try:
            # nx.single_source_dijkstra_path returns a dict: target -> list representing path
            paths = nx.single_source_dijkstra_path(G, source, weight='weight')
            
            routing_table = {}
            for dst, path in paths.items():
                if dst == source:
                    continue
                # The next-hop is the second node in the path list
                routing_table[dst] = path[1]
            return routing_table
        except Exception:
            return {}
            
    def compute_network_metrics(self, G: nx.Graph, ground_stations: list) -> dict:
        """
        Computes general network health and performance metrics based on ground station connections.
        """
        pairs = self.solve_all_ground_station_pairs(G, ground_stations)
        
        connected_pairs = [p for p in pairs if p['path'] is not None]
        total_pairs = len(pairs)
        
        if total_pairs == 0:
            return {
                'connected_fraction': 0.0,
                'avg_latency_ms': 0.0,
                'max_latency_ms': 0.0,
                'avg_hops': 0.0
            }
            
        connected_fraction = len(connected_pairs) / total_pairs
        
        if len(connected_pairs) == 0:
            return {
                'connected_fraction': 0.0,
                'avg_latency_ms': float('inf'),
                'max_latency_ms': float('inf'),
                'avg_hops': 0.0
            }
            
        latencies = [p['latency_ms'] for p in connected_pairs]
        hops = [p['hops'] for p in connected_pairs]
        
        return {
            'connected_fraction': connected_fraction,
            'avg_latency_ms': float(np.mean(latencies)),
            'max_latency_ms': float(np.max(latencies)),
            'avg_hops': float(np.mean(hops))
        }
