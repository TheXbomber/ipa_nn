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
                 atmosphere_margin_m: float = 80000.0): # 80 km atmospheric margin
        """
        Args:
            constellation: WalkerDeltaConstellation instance.
            ground_stations: List of GroundStation instances.
            max_isl_distance: Maximum distance for an Inter-Satellite Link (meters).
            min_elevation_deg: Minimum elevation angle for Ground-to-Satellite Links (degrees).
            inter_plane_strategy: Strategy for inter-plane ISLs ('closest_adj_plane', 'closest', 'furthest', 'grid', 'none').
            gsl_strategy: Strategy for GSL connections ('closest', 'closest_k', 'all_visible').
            max_gsl_links: Maximum GSL links per Ground Station when strategy is 'closest_k'. Default is 8.
            max_node_degree: Maximum total degree cap for any node (satellite or ground station). Default is 8.
            max_inter_isl: Maximum inter-plane ISL links allowed per satellite. Default is 2.
            atmosphere_margin_m: Atmospheric safety margin for Earth blockage (meters).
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
        G = nx.Graph()
        
        # Get current satellite positions
        sat_positions = self.constellation.get_satellite_positions_ecef(t)
        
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
