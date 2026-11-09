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

    def _get_path(self, G_reduced: nx.Graph, source: str, target: str, cache: dict = None, cache_key=None) -> list[str]:
        """
        Computes or retrieves shortest path from source to target on G_reduced.
        If cache dict is provided, caches single_source_dijkstra_path from target
        so that all nodes querying the same target on the same reduced graph use
        O(1) lookup. cache_key must uniquely identify the reduced graph; do not
        use id(G_reduced), because temporary copies can reuse Python object IDs.
        """
        if cache is not None:
            if cache_key is None:
                cache_key = id(G_reduced)
            key = (cache_key, target)
            if key not in cache:
                try:
                    cache[key] = nx.single_source_dijkstra_path(G_reduced, target, weight='weight')
                except Exception:
                    cache[key] = {}
            paths_map = cache[key]
            if source in paths_map:
                return list(reversed(paths_map[source]))
            else:
                raise nx.NetworkXNoPath(f"No path between {source} and {target}")
        else:
            return nx.dijkstra_path(G_reduced, source, target, weight='weight')

    def solve_local_reroute(self, G: nx.Graph, failed_edges: set, source: str, target: str, max_ttl: int = 100, cache: dict = None) -> list[dict]:
        """
        Implements the LOCAL rerouting reference algorithm from the IPA paper.
        A packet traverses the network hop-by-hop. At each node, if a failure is encountered
        on the ideal shortest path, the node recomputes the shortest path on the reduced graph
        (excluding links known to be failed locally or encountered so far).
        
        Args:
            G: Full baseline network topology (NetworkX Graph).
            failed_edges: Set of frozenset({u, v}) or tuple(u, v) edges that are failed in the network.
            source: Node ID of the source.
            target: Node ID of the target.
            max_ttl: Maximum time to live (max hops).
            cache: Optional dict to cache single-source Dijkstra trees for repeated queries to target.
            
        Returns:
            List of hop records: dict with keys ('curr_node', 'dst_node', 'ingress_port', 'ttl_remaining', 'local_interface_states', 'next_hop', 'action')
        """
        if source not in G or target not in G:
            return []

        # Convert failed_edges to standardized set of undirected pairs
        failed_set = set()
        for e in failed_edges:
            u, v = list(e)[:2]
            failed_set.add(frozenset({u, v}))

        curr = source
        visited_nodes = [curr]
        encountered_failures = set()
        hops_records = []
        ingress_node = None
        ttl_remaining = max_ttl

        while curr != target and ttl_remaining > 0:
            # Determine local neighbors in baseline topology. This lexicographic
            # order is the canonical port order used by dataset conversion and
            # evaluation; keep all three in sync.
            neighbors = sorted(list(G.neighbors(curr)))
            
            # Map ingress node to ingress port index (-1 if source)
            ingress_port = neighbors.index(ingress_node) if (ingress_node is not None and ingress_node in neighbors) else -1
            
            # Build local interface status vector (1 = UP, 0 = DOWN / FAILED)
            interface_states = []
            for nbr in neighbors:
                edge_pair = frozenset({curr, nbr})
                if edge_pair in failed_set:
                    interface_states.append(0)
                    encountered_failures.add(edge_pair)
                else:
                    interface_states.append(1)

            # Reduced topology known to this packet so far
            if encountered_failures:
                G_reduced = G.copy()
                for u, v in [list(e) for e in encountered_failures]:
                    if G_reduced.has_edge(u, v):
                        G_reduced.remove_edge(u, v)
            else:
                G_reduced = G

            # Compute shortest path on G_reduced from curr to target
            next_node = None
            action = "DROP"
            next_port = len(neighbors) # Port index equal to degree means DROP

            try:
                path = self._get_path(
                    G_reduced, curr, target,
                    cache=cache,
                    cache_key=frozenset(encountered_failures)
                )
                if len(path) > 1:
                    candidate_next = path[1]
                    # Check if the candidate link is actually functional
                    if frozenset({curr, candidate_next}) not in failed_set:
                        next_node = candidate_next
                        next_port = neighbors.index(next_node)
                        action = "FORWARD"
                    else:
                        # Mark link as failed and attempt alternative locally reachable neighbor
                        encountered_failures.add(frozenset({curr, candidate_next}))
                        if G_reduced is G:
                            G_reduced = G.copy()
                        if G_reduced.has_edge(curr, candidate_next):
                            G_reduced.remove_edge(curr, candidate_next)
                        path_retry = self._get_path(
                            G_reduced, curr, target,
                            cache=cache,
                            cache_key=frozenset(encountered_failures)
                        )
                        if len(path_retry) > 1 and frozenset({curr, path_retry[1]}) not in failed_set:
                            next_node = path_retry[1]
                            next_port = neighbors.index(next_node)
                            action = "FORWARD"
            except nx.NetworkXNoPath:
                action = "DROP"

            record = {
                'curr_node': curr,
                'dst_node': target,
                'ingress_node': ingress_node,
                'ingress_port': ingress_port,
                'ttl_remaining': ttl_remaining,
                'max_ttl': max_ttl,
                'neighbors': neighbors,
                'interface_states': interface_states,
                'next_hop_node': next_node,
                'next_port': next_port,
                'action': action
            }
            hops_records.append(record)

            if action == "DROP" or next_node is None:
                break

            ingress_node = curr
            curr = next_node
            ttl_remaining -= 1
            if curr in visited_nodes and len(visited_nodes) > max_ttl:
                break
            visited_nodes.append(curr)

        return hops_records

    def solve_reactive_dijkstra_path(
        self,
        G: nx.Graph,
        failed_edges: set,
        source,
        target,
        max_ttl: int = 100,
        allow_gs_relays: bool = False,
        gs_nodes: set = None,
        detect_loops: bool = False,
        loop_mode: str = None
    ) -> list:
        """
        Computes the path taken by an online / reactive Dijkstra agent without prior
        knowledge of network failures (Local Dijkstra Reactive). The agent discovers
        failed incident links locally at visited nodes and re-runs Dijkstra on its
        discovered topology graph to route around obstacles.

        Args:
            G: Full baseline network topology (NetworkX Graph).
            failed_edges: Set of frozenset({u, v}) or tuple(u, v) failed links in the network.
            source: Source node index or ID.
            target: Target node index or ID.
            max_ttl: Maximum hops allowed before dropping.
            allow_gs_relays: Whether ground stations can be used as intermediate transit nodes.
            gs_nodes: Optional set of ground station nodes to prevent transit relaying.
            detect_loops: Legacy boolean; terminate the reactive walk when a loop is detected.
            loop_mode: Loop handling mode ('off', 'observe', 'avoid', 'terminate'). When set,
                it overrides detect_loops; only 'terminate' stops the reactive walk on a loop.

        Returns:
            List of node IDs or indices traversed from source to destination.
        """
        if loop_mode is not None:
            if loop_mode not in {"off", "observe", "avoid", "terminate"}:
                raise ValueError(f"Unknown loop_mode: {loop_mode!r}")
            detect_loops = loop_mode == "terminate"

        if source not in G or target not in G:
            return [source] if source in G else []

        failed_set = set()
        for e in (failed_edges or []):
            pair = list(e)[:2]
            failed_set.add(frozenset({pair[0], pair[1]}))

        blocked_gs = set()
        if not allow_gs_relays and gs_nodes:
            blocked_gs = set(gs_nodes) - {source, target}

        curr = source
        visited = [curr]
        encountered_failures = set()
        ttl_remaining = max_ttl

        while curr != target and ttl_remaining > 0:
            # Discover local incident failed links at current node
            for nbr in G.neighbors(curr):
                if frozenset({curr, nbr}) in failed_set:
                    encountered_failures.add(frozenset({curr, nbr}))

            # Build reduced topology known to this packet so far
            G_known = G.copy()
            for u, v in [list(e) for e in encountered_failures]:
                if G_known.has_edge(u, v):
                    G_known.remove_edge(u, v)
            for g in blocked_gs:
                if G_known.has_node(g):
                    G_known.remove_node(g)

            try:
                path = nx.dijkstra_path(G_known, curr, target, weight='weight')
                if len(path) < 2:
                    break
                next_node = path[1]
                if frozenset({curr, next_node}) in failed_set:
                    encountered_failures.add(frozenset({curr, next_node}))
                    continue
                # Allow one revisit before counting a loop, matching the model
                # walk and the interactive simulator's detection rule.
                if detect_loops and visited.count(next_node) >= 2:
                    visited.append(next_node)  # Loop detected
                    break
                curr = next_node
                visited.append(curr)
                ttl_remaining -= 1
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                break

        return visited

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
                # Set the next hop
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
