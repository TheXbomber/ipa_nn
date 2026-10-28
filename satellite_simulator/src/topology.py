from collections import defaultdict
import numpy as np
import networkx as nx
from src.constellation import EARTH_RADIUS, WalkerDeltaConstellation
from src.ground_station import GroundStation

def line_of_sight_exists(pos1: np.ndarray, pos2: np.ndarray, earth_radius_margin: float = EARTH_RADIUS + 80000.0) -> bool:
    """
    Checks if a line of sight exists between two ECEF positions, 
    accounting for Earth blockage with an atmospheric safety margin.
    
    Args:
        pos1: 3D ECEF position of the first object (meters).
        pos2: 3D ECEF position of the second object (meters).
        earth_radius_margin: Earth radius plus safety margin (meters). Default is Earth radius + 80km atmosphere.
        
    Returns:
        True if line of sight exists (not blocked), False otherwise.
    """
    d = pos2 - pos1
    d_len_sq = np.dot(d, d)
    
    if d_len_sq == 0:
        return True
        
    # Projection parameter lambda of the closest point on the line to the origin
    # lambda = - (pos1 . d) / ||d||^2
    lam = -np.dot(pos1, d) / d_len_sq
    
    # Clamp lambda to [0, 1] to find the closest point on the line segment
    lam_clamped = np.clip(lam, 0.0, 1.0)
    
    # Closest point on the segment
    closest_point = pos1 + lam_clamped * d
    
    # Distance from origin to closest point
    dist_sq = np.dot(closest_point, closest_point)
    
    return dist_sq >= (earth_radius_margin ** 2)

class NetworkTopology:
    """
    Constructs and manages the time-varying network graph of satellites and ground stations.
    """
    def __init__(self, constellation: WalkerDeltaConstellation, ground_stations: list[GroundStation] = None,
                 max_isl_distance: float = 4500000.0,  # 4500 km
                 min_elevation_deg: float = 25.0,
                 inter_plane_strategy: str = 'closest',   # 'grid', 'closest_adj_plane', 'closest', 'furthest', or 'none'
                 gsl_strategy: str = 'closest_k',         # 'closest', 'closest_k', or 'all_visible'
                 max_gsl_links: int = 8,                 # Max GSL links per GS for closest_k strategy
                 max_node_degree: int = 8,               # Hard cap on total links for ANY node (Sat or GS)
                 max_inter_isl: int = 2,                 # Maximum inter-plane ISL links per satellite (default: 2)
                 atmosphere_margin_m: float = 80000.0,  # 80 km atmospheric margin
                 k_paths: int = 2,                      # Number of disjoint shortest paths per GS pair for gs_k_paths
                 weight_alpha: float = 1.0):            # Backbone scaling factor: weight = dist / (1 + alpha * (usage - 1))
        """
        Args:
            constellation: WalkerDeltaConstellation instance.
            ground_stations: List of GroundStation instances.
            max_isl_distance: Maximum distance for an Inter-Satellite Link (meters).
            min_elevation_deg: Minimum elevation angle for Ground-to-Satellite Links (degrees).
            inter_plane_strategy: Strategy for inter-plane ISLs ('closest_adj_plane', 'closest', 'furthest', 'grid', 'gs_k_paths', 'none').
            gsl_strategy: Strategy for GSL connections ('closest', 'closest_k', 'all_visible').
            max_gsl_links: Maximum GSL links per Ground Station when strategy is 'closest_k'. Default is 8.
            max_node_degree: Maximum total degree cap for any node (satellite or ground station). Default is 8.
            max_inter_isl: Maximum inter-plane ISL links allowed per satellite. Default is 2.
            atmosphere_margin_m: Atmospheric safety margin for Earth blockage (meters).
            k_paths: Number of edge-disjoint shortest paths per ground station pair in gs_k_paths strategy (default: 2).
            weight_alpha: Backbone scaling factor in gs_k_paths strategy (default: 1.0).
        """
        self.constellation = constellation
        self.ground_stations = ground_stations if ground_stations is not None else []
        self.max_isl_distance = max_isl_distance
        self.min_elevation_deg = min_elevation_deg
        self.inter_plane_strategy = inter_plane_strategy
        self.gsl_strategy = gsl_strategy
        self.max_gsl_links = max_gsl_links
        self.max_node_degree = max_node_degree
        self.max_inter_isl = max_inter_isl
        self.atmosphere_margin_m = atmosphere_margin_m
        self.k_paths = k_paths
        self.weight_alpha = weight_alpha
        
        self.earth_blockage_radius = EARTH_RADIUS + atmosphere_margin_m

    def build_graph(self, t: float) -> nx.Graph:
        """
        Builds the network topology graph at a specific time t.
        
        Args:
            t: Time in seconds.
            
        Returns:
            A networkx Graph representing the network. Nodes are labeled with satellite IDs
            and ground station IDs. Edges represent communication links with weights representing
            distance (in meters).
        """
        # Get current satellite positions
        sat_positions = self.constellation.get_satellite_positions_ecef(t)
        
        # Demand-driven k-shortest disjoint paths topology strategy
        if self.inter_plane_strategy in ['gs_k_paths', 'gs_paths', 'demand_paths']:
            return self._build_gs_k_paths_graph(t, sat_positions)

        G = nx.Graph()
        
        # Add satellite nodes
        for sat in self.constellation.satellites:
            G.add_node(
                sat.sat_id,
                type='satellite',
                pos=sat_positions[sat.sat_id],
                plane=sat.plane_idx,
                sat_idx=sat.sat_idx
            )
            
        # Add ground station nodes
        for gs in self.ground_stations:
            G.add_node(
                gs.station_id,
                type='ground_station',
                pos=gs.get_position_ecef()
            )
            
        # Establish Intra-plane ISLs (Permanent loops within each plane)
        S = self.constellation.sats_per_plane
        P = self.constellation.P
        for p in range(P):
            for s in range(S):
                sat1_id = f"sat_{p}_{s}"
                sat2_id = f"sat_{p}_{(s + 1) % S}"
                
                pos1 = sat_positions[sat1_id]
                pos2 = sat_positions[sat2_id]
                dist = np.linalg.norm(pos2 - pos1)
                
                # Check for line of sight and max range
                if dist <= self.max_isl_distance and line_of_sight_exists(pos1, pos2, self.earth_blockage_radius):
                    G.add_edge(sat1_id, sat2_id, type='intra_isl', weight=dist, distance=dist)
                    
        # Establish Inter-plane ISLs
        if P > 1 and self.inter_plane_strategy != 'none':
            inter_isl_degree = defaultdict(int)

            if self.inter_plane_strategy == 'grid':
                # Grid topology: satellite s in plane p connects to satellite s in plane p+1
                for p in range(P):
                    p_next = (p + 1) % P
                    for s in range(S):
                        sat1_id = f"sat_{p}_{s}"
                        sat2_id = f"sat_{p_next}_{s}"
                        
                        pos1 = sat_positions[sat1_id]
                        pos2 = sat_positions[sat2_id]
                        dist = np.linalg.norm(pos2 - pos1)
                        
                        if dist <= self.max_isl_distance and line_of_sight_exists(pos1, pos2, self.earth_blockage_radius):
                            if inter_isl_degree[sat1_id] < self.max_inter_isl and inter_isl_degree[sat2_id] < self.max_inter_isl:
                                if G.degree(sat1_id) < self.max_node_degree and G.degree(sat2_id) < self.max_node_degree:
                                    G.add_edge(sat1_id, sat2_id, type='inter_isl', weight=dist, distance=dist)
                                    inter_isl_degree[sat1_id] += 1
                                    inter_isl_degree[sat2_id] += 1
                            
            elif self.inter_plane_strategy in ['closest_adj_plane', 'closest_adjacent']:
                # Connect each satellite in plane p to the closest satellite in adjacent plane p+1
                for p in range(P):
                    p_next = (p + 1) % P
                    for s in range(S):
                        sat1_id = f"sat_{p}_{s}"
                        if inter_isl_degree[sat1_id] >= self.max_inter_isl or G.degree(sat1_id) >= self.max_node_degree:
                            continue
                        pos1 = sat_positions[sat1_id]
                        
                        best_sat2_id = None
                        min_dist = float('inf')
                        
                        for s_other in range(S):
                            sat2_id = f"sat_{p_next}_{s_other}"
                            if inter_isl_degree[sat2_id] >= self.max_inter_isl or G.degree(sat2_id) >= self.max_node_degree:
                                continue
                            if G.has_edge(sat1_id, sat2_id):
                                continue
                            pos2 = sat_positions[sat2_id]
                            dist = np.linalg.norm(pos2 - pos1)
                            
                            if dist < min_dist and dist <= self.max_isl_distance:
                                if line_of_sight_exists(pos1, pos2, self.earth_blockage_radius):
                                    min_dist = dist
                                    best_sat2_id = sat2_id
                                    
                        if best_sat2_id is not None:
                            G.add_edge(sat1_id, best_sat2_id, type='inter_isl', weight=min_dist, distance=min_dist)
                            inter_isl_degree[sat1_id] += 1
                            inter_isl_degree[best_sat2_id] += 1

            elif self.inter_plane_strategy in ['closest', 'furthest', 'plane_agnostic', 'knn']:
                # 'closest' / 'furthest': connects each satellite to up to max_inter_isl
                # line-of-sight satellites across ANY other plane (p_other != p).
                is_furthest = (self.inter_plane_strategy == 'furthest')
                sat_ids = [sat.sat_id for sat in self.constellation.satellites]
                sat_pos_arr = np.array([sat_positions[s_id] for s_id in sat_ids])
                sat_plane_arr = np.array([int(s_id.split('_')[1]) for s_id in sat_ids])

                # Multi-pass matching: each satellite seeks up to max_inter_isl links without exceeding the cap
                for _pass in range(self.max_inter_isl):
                    for i, sat1_id in enumerate(sat_ids):
                        if inter_isl_degree[sat1_id] >= self.max_inter_isl or G.degree(sat1_id) >= self.max_node_degree:
                            continue
                        p1 = sat_plane_arr[i]
                        pos1 = sat_pos_arr[i]

                        # Candidates: all satellites in any other plane (p_other != p1)
                        cand_mask = (sat_plane_arr != p1)
                        cand_indices = np.where(cand_mask)[0]
                        cand_positions = sat_pos_arr[cand_indices]

                        dists = np.linalg.norm(cand_positions - pos1, axis=1)
                        valid_mask = dists <= self.max_isl_distance
                        if not np.any(valid_mask):
                            continue

                        valid_dists = dists[valid_mask]
                        valid_cand_indices = cand_indices[valid_mask]
                        sort_order = np.argsort(-valid_dists) if is_furthest else np.argsort(valid_dists)

                        for sort_idx in sort_order:
                            if inter_isl_degree[sat1_id] >= self.max_inter_isl:
                                break
                            cand_idx = valid_cand_indices[sort_idx]
                            sat2_id = sat_ids[cand_idx]
                            dist = float(valid_dists[sort_idx])

                            if G.has_edge(sat1_id, sat2_id):
                                continue
                            if inter_isl_degree[sat2_id] >= self.max_inter_isl:
                                continue
                            if G.degree(sat1_id) >= self.max_node_degree or G.degree(sat2_id) >= self.max_node_degree:
                                continue

                            pos2 = sat_pos_arr[cand_idx]
                            if line_of_sight_exists(pos1, pos2, self.earth_blockage_radius):
                                G.add_edge(sat1_id, sat2_id, type='inter_isl', weight=dist, distance=dist)
                                inter_isl_degree[sat1_id] += 1
                                inter_isl_degree[sat2_id] += 1
                                break

        # Establish Ground-to-Satellite Links (GSLs)
        sat_ids = [sat.sat_id for sat in self.constellation.satellites]
        if sat_ids:
            sat_pos_matrix = np.array([sat_positions[s_id] for s_id in sat_ids])
            
            for gs in self.ground_stations:
                gs_pos = gs.get_position_ecef()
                gs_norm = np.linalg.norm(gs_pos)
                if gs_norm == 0:
                    continue
                gs_up = gs_pos / gs_norm
                
                d_matrix = sat_pos_matrix - gs_pos
                d_norms = np.linalg.norm(d_matrix, axis=1)
                
                sin_el = np.dot(d_matrix, gs_up) / np.maximum(d_norms, 1e-6)
                sin_el = np.clip(sin_el, -1.0, 1.0)
                el_deg = np.degrees(np.arcsin(sin_el))
                
                candidate_indices = np.where(el_deg >= self.min_elevation_deg)[0]
                
                visible_sats = []
                for idx in candidate_indices:
                    sat_id = sat_ids[idx]
                    sat_pos = sat_pos_matrix[idx]
                    dist = float(d_norms[idx])
                    
                    if line_of_sight_exists(gs_pos, sat_pos, EARTH_RADIUS - 1.0): 
                        visible_sats.append((sat_id, dist))
                        
                if visible_sats:
                    visible_sats.sort(key=lambda x: x[1])
                    if self.gsl_strategy == 'closest':
                        for sat_id, dist in visible_sats:
                            if G.degree(sat_id) < self.max_node_degree and G.degree(gs.station_id) < self.max_node_degree:
                                G.add_edge(gs.station_id, sat_id, type='gsl', weight=dist, distance=dist)
                                break
                    elif self.gsl_strategy in ['closest_k', 'closest_8']:
                        k_limit = self.max_gsl_links if self.gsl_strategy == 'closest_k' else 8
                        added_count = 0
                        for sat_id, dist in visible_sats:
                            if added_count >= k_limit:
                                break
                            if G.degree(sat_id) < self.max_node_degree and G.degree(gs.station_id) < self.max_node_degree:
                                G.add_edge(gs.station_id, sat_id, type='gsl', weight=dist, distance=dist)
                                added_count += 1
                    elif self.gsl_strategy == 'all_visible':
                        for sat_id, dist in visible_sats:
                            if G.degree(sat_id) < self.max_node_degree and G.degree(gs.station_id) < self.max_node_degree:
                                G.add_edge(gs.station_id, sat_id, type='gsl', weight=dist, distance=dist)
                            
        return G

    def _build_gs_k_paths_graph(self, t: float, sat_positions: dict) -> nx.Graph:
        """
        Builds a demand-driven topology graph:
        1. Keeps normal, permanent intra-plane links (exactly 2 per satellite, fore & aft).
        2. Candidate inter-plane links are strictly capped to the closest line-of-sight satellites across other planes (max 2 inter per sat).
        3. Ground station pairs extract k-shortest edge-disjoint paths.
        4. Inter-plane links not traversed by any ground station path are pruned.
        5. Shared edges are weighted by usage count: weight = distance / (1 + weight_alpha * (usage_count - 1)).
        6. Bilateral symmetry is strictly preserved.
        """
        sat_ids = [sat.sat_id for sat in self.constellation.satellites]
        sat_pos_arr = np.array([sat_positions[s_id] for s_id in sat_ids])
        sat_plane_arr = np.array([int(s_id.split('_')[1]) for s_id in sat_ids])
        
        G_base = nx.Graph()
        for sat in self.constellation.satellites:
            G_base.add_node(
                sat.sat_id,
                type='satellite',
                pos=sat_positions[sat.sat_id],
                plane=sat.plane_idx,
                sat_idx=sat.sat_idx
            )
        for gs in self.ground_stations:
            G_base.add_node(
                gs.station_id,
                type='ground_station',
                pos=gs.get_position_ecef()
            )
            
        # 1. Establish permanent Intra-plane ISLs (2 per satellite)
        S = self.constellation.sats_per_plane
        P = self.constellation.P
        for p in range(P):
            for s in range(S):
                sat1_id = f"sat_{p}_{s}"
                sat2_id = f"sat_{p}_{(s + 1) % S}"
                pos1 = sat_positions[sat1_id]
                pos2 = sat_positions[sat2_id]
                dist = float(np.linalg.norm(pos2 - pos1))
                if dist <= self.max_isl_distance and line_of_sight_exists(pos1, pos2, self.earth_blockage_radius):
                    G_base.add_edge(sat1_id, sat2_id, type='intra_isl', weight=dist, distance=dist)
                    
        # 2. Establish candidate Inter-plane ISLs across any other plane within max_isl_distance with LOS
        if P > 1:
            num_sats = len(sat_ids)
            for i in range(num_sats):
                pos1 = sat_pos_arr[i]
                p1 = sat_plane_arr[i]
                dists = np.linalg.norm(sat_pos_arr[i+1:] - pos1, axis=1)
                cand_indices = np.where(dists <= self.max_isl_distance)[0] + (i + 1)
                for c_idx in cand_indices:
                    p2 = sat_plane_arr[c_idx]
                    if p1 == p2:
                        continue
                    pos2 = sat_pos_arr[c_idx]
                    dist = float(dists[c_idx - (i + 1)])
                    if line_of_sight_exists(pos1, pos2, self.earth_blockage_radius):
                        G_base.add_edge(sat_ids[i], sat_ids[c_idx], type='inter_isl', weight=dist, distance=dist)

        # 3. Establish candidate GSLs
        if sat_ids and self.ground_stations:
            for gs in self.ground_stations:
                gs_pos = gs.get_position_ecef()
                gs_norm = np.linalg.norm(gs_pos)
                if gs_norm == 0:
                    continue
                gs_up = gs_pos / gs_norm
                d_matrix = sat_pos_arr - gs_pos
                d_norms = np.linalg.norm(d_matrix, axis=1)
                sin_el = np.dot(d_matrix, gs_up) / np.maximum(d_norms, 1e-6)
                el_deg = np.degrees(np.arcsin(np.clip(sin_el, -1.0, 1.0)))
                cand_indices = np.where(el_deg >= self.min_elevation_deg)[0]
                
                for idx in cand_indices:
                    sat_id = sat_ids[idx]
                    sat_pos = sat_pos_arr[idx]
                    dist = float(d_norms[idx])
                    if line_of_sight_exists(gs_pos, sat_pos, EARTH_RADIUS - 1.0):
                        G_base.add_edge(gs.station_id, sat_id, type='gsl', weight=dist, distance=dist)
                        
        # 4. Extract k-shortest edge-disjoint paths between all unique GS pairs with strict sat inter_degree <= 2 cap
        gs_ids = [gs.station_id for gs in self.ground_stations]
        edge_usage = {}
        active_inter_links = set()
        inter_degree = defaultdict(int)
        G_work = G_base.copy()
        
        for i in range(len(gs_ids)):
            for j in range(i + 1, len(gs_ids)):
                src, dst = gs_ids[i], gs_ids[j]
                pair_removed = []
                for _ in range(max(1, self.k_paths)):
                    while True:
                        try:
                            path = nx.shortest_path(G_work, src, dst, weight='weight')
                        except nx.NetworkXNoPath:
                            break
                        
                        # Verify that this path does not push any satellite over the inter-plane link cap of 2
                        new_inter_counts = defaultdict(int)
                        for k in range(len(path) - 1):
                            u, v = path[k], path[k+1]
                            e = (u, v) if u < v else (v, u)
                            if G_base[u][v]['type'] == 'inter_isl' and e not in active_inter_links:
                                new_inter_counts[u] += 1
                                new_inter_counts[v] += 1
                                
                        violating = [node for node, cnt in new_inter_counts.items() if inter_degree[node] + cnt > 2]
                        if violating:
                            for k in range(len(path) - 1):
                                u, v = path[k], path[k+1]
                                e = (u, v) if u < v else (v, u)
                                if G_base[u][v]['type'] == 'inter_isl' and e not in active_inter_links:
                                    if u in violating or v in violating:
                                        if G_work.has_edge(u, v):
                                            G_work.remove_edge(u, v)
                                            pair_removed.append((u, v, G_base[u][v]))
                            continue
                            
                        # Commit path
                        for k in range(len(path) - 1):
                            u, v = path[k], path[k+1]
                            e = (u, v) if u < v else (v, u)
                            edge_usage[e] = edge_usage.get(e, 1) + 1
                            
                            data = G_base[u][v]
                            if data['type'] == 'inter_isl' and e not in active_inter_links:
                                active_inter_links.add(e)
                                inter_degree[u] += 1
                                inter_degree[v] += 1
                                
                                for sat_node in (u, v):
                                    if inter_degree[sat_node] >= 2:
                                        for nbr in list(G_work.neighbors(sat_node)):
                                            if G_base.has_edge(sat_node, nbr) and G_base[sat_node][nbr]['type'] == 'inter_isl':
                                                cand_e = (sat_node, nbr) if sat_node < nbr else (nbr, sat_node)
                                                if cand_e not in active_inter_links and G_work.has_edge(sat_node, nbr):
                                                    G_work.remove_edge(sat_node, nbr)
                                                    
                            if G_work.has_edge(u, v):
                                pair_removed.append((u, v, G_work[u][v]))
                                G_work.remove_edge(u, v)
                        break
                        
                # Restore temporarily removed edges for next station pair
                for u, v, d_edge in pair_removed:
                    data = G_base[u][v]
                    if data['type'] == 'inter_isl':
                        e = (u, v) if u < v else (v, u)
                        if e in active_inter_links or (inter_degree[u] < 2 and inter_degree[v] < 2):
                            G_work.add_edge(u, v, **d_edge)
                    else:
                        G_work.add_edge(u, v, **d_edge)
                    
        # 5. Build final graph
        G_final = nx.Graph()
        for node, data in G_base.nodes(data=True):
            G_final.add_node(node, **data)
            
        # Permanent Intra-plane ISLs (all 2 per satellite are kept normal)
        for u, v, data in G_base.edges(data=True):
            if data['type'] == 'intra_isl':
                e = (u, v) if u < v else (v, u)
                count = edge_usage.get(e, 1)
                dist = data['distance']
                weight = dist / (1.0 + self.weight_alpha * (count - 1))
                G_final.add_edge(u, v, type='intra_isl', distance=dist, usage_count=count, weight=weight)
                
        # Inter-plane ISLs: prune unused, keep only the ones traversed by GS paths (up to 2 per sat)
        for (u, v) in active_inter_links:
            data = G_base[u][v]
            e = (u, v) if u < v else (v, u)
            count = edge_usage.get(e, 1)
            dist = data['distance']
            weight = dist / (1.0 + self.weight_alpha * (count - 1))
            G_final.add_edge(u, v, type='inter_isl', distance=dist, usage_count=count, weight=weight)
                    
        # GSLs: keep the ones traversed by GS paths
        for u, v, data in G_base.edges(data=True):
            if data['type'] == 'gsl':
                e = (u, v) if u < v else (v, u)
                if e in edge_usage:
                    count = edge_usage[e]
                    dist = data['distance']
                    weight = dist / (1.0 + self.weight_alpha * (count - 1))
                    G_final.add_edge(u, v, type='gsl', distance=dist, usage_count=count, weight=weight)
                    
        return G_final
