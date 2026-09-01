import pytest
import numpy as np
import networkx as nx
from src.constellation import WalkerDeltaConstellation, EARTH_RADIUS
from src.ground_station import GroundStation
from src.topology import NetworkTopology, line_of_sight_exists
from src.routing import RoutingSolver

def test_constellation_generation():
    """
    Validates that the WalkerDeltaConstellation sets up the correct number of satellites and planes,
    and orbital altitude parameters.
    """
    T, P, F = 12, 3, 1
    i_deg = 53.0
    h_km = 550.0
    
    constellation = WalkerDeltaConstellation(T, P, F, i_deg, h_km)
    
    assert len(constellation.satellites) == T
    assert constellation.sats_per_plane == 4
    
    # Check that at t=0, all satellites are at the expected altitude (semi-major axis)
    expected_r = EARTH_RADIUS + h_km * 1000.0
    positions = constellation.get_satellite_positions_ecef(0)
    
    for sat_id, pos in positions.items():
        r = np.linalg.norm(pos)
        assert pytest.approx(r, rel=1e-5) == expected_r

def test_ground_station_coords():
    """
    Validates that GroundStation ECEF coordinate conversions are mathematically correct.
    """
    # Equator, prime meridian
    gs = GroundStation("equator_pm", 0.0, 0.0, 0.0)
    pos = gs.get_position_ecef()
    assert pytest.approx(pos[0]) == EARTH_RADIUS
    assert pytest.approx(pos[1]) == 0.0
    assert pytest.approx(pos[2]) == 0.0
    
    # North pole
    gs_north = GroundStation("north_pole", 90.0, 0.0, 0.0)
    pos_north = gs_north.get_position_ecef()
    assert pytest.approx(pos_north[0], abs=1e-7) == 0.0
    assert pytest.approx(pos_north[1], abs=1e-7) == 0.0
    assert pytest.approx(pos_north[2]) == EARTH_RADIUS

def test_ground_station_elevation():
    """
    Validates GroundStation elevation angle calculations.
    """
    gs = GroundStation("gs", 0.0, 0.0, 0.0)
    
    # Satellite directly overhead at altitude 500km
    sat_overhead = np.array([EARTH_RADIUS + 500000.0, 0.0, 0.0])
    el = gs.elevation_angle_deg(sat_overhead)
    assert pytest.approx(el) == 90.0
    assert gs.is_visible(sat_overhead, min_elevation_deg=10.0)
    
    # Satellite below the horizon (on the other side of Earth)
    sat_behind = np.array([-EARTH_RADIUS - 500000.0, 0.0, 0.0])
    el_behind = gs.elevation_angle_deg(sat_behind)
    assert el_behind < 0.0
    assert not gs.is_visible(sat_behind, min_elevation_deg=10.0)

def test_earth_blockage():
    """
    Validates line of sight check for Earth blockage.
    """
    # Two satellites on opposite sides of Earth
    sat1 = np.array([EARTH_RADIUS + 500000.0, 0.0, 0.0])
    sat2 = np.array([-EARTH_RADIUS - 500000.0, 0.0, 0.0])
    
    assert not line_of_sight_exists(sat1, sat2, earth_radius_margin=EARTH_RADIUS)
    
    # Two satellites close to each other (clear line of sight)
    sat3 = np.array([EARTH_RADIUS + 500000.0, 100000.0, 0.0])
    assert line_of_sight_exists(sat1, sat3, earth_radius_margin=EARTH_RADIUS)

def test_routing_solver():
    """
    Validates Dijkstra shortest path solver on a test graph.
    """
    solver = RoutingSolver()
    
    # Setup test graph
    G = nx.Graph()
    G.add_node("A")
    G.add_node("B")
    G.add_node("C")
    
    # Add links with weights (distances in meters)
    G.add_edge("A", "B", weight=300000.0) # 300 km -> ~1 ms
    G.add_edge("B", "C", weight=300000.0) # 300 km -> ~1 ms
    G.add_edge("A", "C", weight=1000000.0) # 1000 km -> ~3.33 ms
    
    res = solver.solve_shortest_path(G, "A", "C")
    
    # Shortest path should go A -> B -> C rather than A -> C directly
    assert res['path'] == ["A", "B", "C"]
    assert res['hops'] == 2
    assert res['distance_m'] == 600000.0
    
    # Compute latency: 600 km / c = 0.002 seconds = 2 milliseconds
    expected_latency = (600000.0 / 299792458.0) * 1000.0
    assert pytest.approx(res['latency_ms']) == expected_latency
