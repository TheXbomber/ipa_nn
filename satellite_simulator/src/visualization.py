import numpy as np
import networkx as nx
import plotly.graph_objects as go
from src.constellation import EARTH_RADIUS

def generate_earth_sphere(width=1024, height=512):
    """
    Generates coordinates for rendering Earth as a 3D sphere, along with
    its texture mapping coordinates and colorscale if texture exists.
    """
    import os
    from PIL import Image
    
    lats = np.linspace(0, np.pi, height)
    lons = np.linspace(-np.pi, np.pi, width)
    
    x = EARTH_RADIUS * np.outer(np.cos(lons), np.sin(lats))
    y = EARTH_RADIUS * np.outer(np.sin(lons), np.sin(lats))
    z = EARTH_RADIUS * np.outer(np.ones(np.size(lons)), np.cos(lats))
    
    # Try to load local earth texture
    cache_dir = os.path.dirname(os.path.abspath(__file__))
    img_path = os.path.join(cache_dir, "earth_texture.jpg")
    
    if os.path.exists(img_path):
        try:
            img = Image.open(img_path).resize((width, height))
            img_indexed = img.convert('P', palette=Image.Palette.ADAPTIVE, colors=256)
            img_array = np.array(img_indexed)
            
            palette = img_indexed.getpalette()
            colorscale = []
            for val in range(256):
                r = palette[3 * val]
                g = palette[3 * val + 1]
                b = palette[3 * val + 2]
                colorscale.append([val / 255.0, f"rgb({r},{g},{b})"])
            
            return x, y, z, img_array.T, colorscale
        except Exception as e:
            print(f"Warning: Failed to process Earth texture ({e}). Using default sphere color.")
            
    return x, y, z, None, None

def generate_3d_spheres(positions: list[np.ndarray], radius: float = 80000.0, is_satellite: bool = False, lats_num: int = 6, lons_num: int = 8):
    """
    Generates combined Mesh3d coordinates for 3D spheres centered/aligned at positions.
    For ground stations (not is_satellite), the sphere is shifted so its bottom point touches P.
    For satellites, the sphere is centered at S.
    """
    x_all, y_all, z_all = [], [], []
    i_all, j_all, k_all = [], [], []
    
    # Generate template sphere coordinates centered at 0
    phi = np.linspace(0, np.pi, lats_num)
    theta = np.linspace(0, 2 * np.pi, lons_num, endpoint=False)
    
    sphere_verts = []
    sphere_verts.append(np.array([0.0, 0.0, 1.0])) # North pole
    for p in phi[1:-1]:
        sin_p = np.sin(p)
        cos_p = np.cos(p)
        for t in theta:
            sphere_verts.append(np.array([sin_p * np.cos(t), sin_p * np.sin(t), cos_p]))
    sphere_verts.append(np.array([0.0, 0.0, -1.0])) # South pole
    
    sphere_verts = np.array(sphere_verts)
    num_verts_per_sphere = len(sphere_verts)
    
    triangles = []
    # North pole triangles
    for idx in range(lons_num):
        next_idx = 1 + (idx + 1) % lons_num
        triangles.append([0, 1 + idx, next_idx])
        
    # Middle bands
    for band in range(lats_num - 3):
        start_ring1 = 1 + band * lons_num
        start_ring2 = 1 + (band + 1) * lons_num
        for idx in range(lons_num):
            next_idx = (idx + 1) % lons_num
            triangles.append([start_ring1 + idx, start_ring2 + idx, start_ring2 + next_idx])
            triangles.append([start_ring1 + idx, start_ring2 + next_idx, start_ring1 + next_idx])
            
    # South pole triangles
    south_pole_idx = num_verts_per_sphere - 1
    start_last_ring = south_pole_idx - lons_num
    for idx in range(lons_num):
        next_idx = start_last_ring + (idx + 1) % lons_num
        triangles.append([south_pole_idx, next_idx, start_last_ring + idx])
        
    triangles = np.array(triangles)
    
    for p_idx, P in enumerate(positions):
        norm_P = np.linalg.norm(P)
        if norm_P == 0:
            continue
        n = P / norm_P
        
        if is_satellite:
            center = P
        else:
            center = P + radius * n
            
        start_vert_idx = p_idx * num_verts_per_sphere
        
        for v in sphere_verts:
            vert_pos = center + radius * v
            x_all.append(vert_pos[0])
            y_all.append(vert_pos[1])
            z_all.append(vert_pos[2])
            
        for tri in triangles:
            i_all.append(start_vert_idx + tri[0])
            j_all.append(start_vert_idx + tri[1])
            k_all.append(start_vert_idx + tri[2])
            
    return x_all, y_all, z_all, i_all, j_all, k_all, num_verts_per_sphere

def build_3d_arrowheads_for_path(G: nx.Graph, path: list[str], color: str = '#00ffcc', name_prefix: str = 'Active Route'):
    """Builds small, solid, filled 3D pyramid arrowheads pointing along hop direction vectors."""
    if not path or len(path) < 2:
        return go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[])
        
    mesh_x, mesh_y, mesh_z = [], [], []
    mesh_i, mesh_j, mesh_k = [], [], []
    hover_texts = []
    
    vert_count = 0
    positions = [G.nodes[node]['pos'] for node in path]
    
    for hop_idx in range(len(path) - 1):
        u_id, v_id = path[hop_idx], path[hop_idx+1]
        p1, p2 = np.array(positions[hop_idx]), np.array(positions[hop_idx+1])
        vec = p2 - p1
        L = float(np.linalg.norm(vec))
        if L < 1e-3:
            continue
        
        e1 = vec / L
        r = (p1 + p2) / max(1e-6, float(np.linalg.norm(p1 + p2)))
        e2 = np.cross(e1, r)
        e2_norm = float(np.linalg.norm(e2))
        if e2_norm < 1e-6:
            e2 = np.array([0.0, 0.0, 1.0])
        else:
            e2 = e2 / e2_norm
        e3 = np.cross(e1, e2)
        e3 = e3 / max(1e-6, float(np.linalg.norm(e3)))
            
        # Solid 3D pyramid arrowhead (fixed size in 3D space, 65& along segment)
        tip = p1 + 0.65 * vec
        w_len = 120000.0   # fixed length (120 km)
        w_width = 50000.0  # fixed width (50 km)
        if w_len > 0.4 * L:
            w_len = 0.4 * L
            w_width = 0.16 * L
        base = tip - w_len * e1
        
        v0 = tip
        v1 = base + w_width * e2
        v2 = base - w_width * e2
        v3 = base + 0.6 * w_width * e3
        
        mesh_x.extend([v0[0], v1[0], v2[0], v3[0]])
        mesh_y.extend([v0[1], v1[1], v2[1], v3[1]])
        mesh_z.extend([v0[2], v1[2], v2[2], v3[2]])
        
        mesh_i.extend([vert_count,     vert_count,     vert_count,     vert_count + 1])
        mesh_j.extend([vert_count + 1, vert_count + 2, vert_count + 3, vert_count + 3])
        mesh_k.extend([vert_count + 2, vert_count + 3, vert_count + 1, vert_count + 2])
        
        lbl = f"{name_prefix} Hop {hop_idx}: {u_id} → Hop {hop_idx+1}: {v_id}"
        hover_texts.extend([lbl, lbl, lbl, lbl])
        
        vert_count += 4

    if not mesh_x:
        return go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[])

    return go.Mesh3d(
        x=mesh_x, y=mesh_y, z=mesh_z,
        i=mesh_i, j=mesh_j, k=mesh_k,
        color=color,
        opacity=1.0,
        flatshading=True,
        name=f'{name_prefix} Direction Arrows',
        text=hover_texts,
        hoverinfo='text'
    )

def create_3d_visualization(G: nx.Graph, highlight_path: list[str] = None, title: str = "Satellite Constellation Network") -> go.Figure:
    """
    Generates a 3D interactive Plotly visualization of the satellite constellation network.
    
    Args:
        G: NetworkX Graph containing satellites, ground stations, and links.
        highlight_path: Optional list of node IDs forming a path to highlight.
        title: Title of the visualization.
        
    Returns:
        A plotly.graph_objects.Figure instance.
    """
    fig = go.Figure()
    
    # --- Add Earth surface ---
    ex, ey, ez, tex, colorscale = generate_earth_sphere()
    # Deep blue/gray ocean color scale for a premium dark mode look if texture is not found
    if tex is not None:
        fig.add_trace(go.Surface(
            x=ex, y=ey, z=ez,
            surfacecolor=tex,
            colorscale=colorscale,
            showscale=False,
            opacity=1.0,
            name='Earth',
            hoverinfo='skip',
            lighting=dict(ambient=0.6, diffuse=0.8, roughness=0.9, specular=0.2)
        ))
    else:
        fig.add_trace(go.Surface(
            x=ex, y=ey, z=ez,
            colorscale=[[0, '#101f30'], [1, '#1a365d']],
            showscale=False,
            opacity=0.7,
            name='Earth',
            hoverinfo='skip',
            lighting=dict(ambient=0.6, diffuse=0.8, roughness=0.9, specular=0.2)
        ))
    
    # --- Plot orbits ---
    # We can reconstruct orbits from the satellite locations grouped by plane. We trace a circle for each plane.
    planes = {}
    for node, data in G.nodes(data=True):
        if data.get('type') == 'satellite':
            plane = data['plane']
            pos = data['pos']
            if plane not in planes:
                planes[plane] = []
            planes[plane].append(pos)
            
    # For each plane, draw the orbit ring
    # We can sort by phase angle
    for plane_idx, sat_positions in planes.items():
        if len(sat_positions) >= 2:
            # Reconstruct the plane's normal vector to draw a smooth circle
            positions_arr = np.array(sat_positions)
            center = np.mean(positions_arr, axis=0) # should be close to 0
            
            # Project onto the orbit plane
            v0 = positions_arr[0] / np.linalg.norm(positions_arr[0])
            normal = np.cross(positions_arr[0], positions_arr[1])
            normal = normal / np.linalg.norm(normal)
            v1 = np.cross(normal, v0)
            
            # Compute angles
            angles = []
            for pos in positions_arr:
                x_proj = np.dot(pos, v0)
                y_proj = np.dot(pos, v1)
                angles.append(np.arctan2(y_proj, x_proj))
                
            sorted_indices = np.argsort(angles)
            sorted_positions = positions_arr[sorted_indices]
            
            # Close the circle
            sorted_positions = np.vstack([sorted_positions, sorted_positions[0]])
            
            # Add orbit line trace
            fig.add_trace(go.Scatter3d(
                x=sorted_positions[:, 0],
                y=sorted_positions[:, 1],
                z=sorted_positions[:, 2],
                mode='lines',
                line=dict(color='rgba(100, 150, 250, 0.25)', width=2),
                name=f'Orbit Plane {plane_idx}',
                hoverinfo='skip'
            ))

    # --- Plot Links (Edges) ---
    edge_traces = {
        'intra_isl': {'x': [], 'y': [], 'z': []},
        'inter_isl': {'x': [], 'y': [], 'z': []},
        'gsl': {'x': [], 'y': [], 'z': []}
    }
    
    # Store highlighted path segments separately
    highlight_trace = {'x': [], 'y': [], 'z': []}
    highlight_edges = set()
    
    if highlight_path and len(highlight_path) >= 2:
        for u, v in zip(highlight_path[:-1], highlight_path[1:]):
            highlight_edges.add(frozenset([u, v]))
            
    for u, v, data in G.edges(data=True):
        pos_u = G.nodes[u]['pos']
        pos_v = G.nodes[v]['pos']
        
        edge_key = frozenset([u, v])
        if edge_key in highlight_edges:
            # Highlighted path
            highlight_trace['x'].extend([pos_u[0], pos_v[0], None])
            highlight_trace['y'].extend([pos_u[1], pos_v[1], None])
            highlight_trace['z'].extend([pos_u[2], pos_v[2], None])
        else:
            edge_type = data.get('type', 'intra_isl')
            if edge_type in edge_traces:
                edge_traces[edge_type]['x'].extend([pos_u[0], pos_v[0], None])
                edge_traces[edge_type]['y'].extend([pos_u[1], pos_v[1], None])
                edge_traces[edge_type]['z'].extend([pos_u[2], pos_v[2], None])

    # Add GSL edges
    fig.add_trace(go.Scatter3d(
        x=edge_traces['gsl']['x'],
        y=edge_traces['gsl']['y'],
        z=edge_traces['gsl']['z'],
        mode='lines',
        line=dict(color='rgba(255, 215, 0, 0.5)', width=1.5),
        name='Ground-Sat Link (GSL)',
        hoverinfo='skip'
    ))
    
    # Add Intra-plane ISL edges
    fig.add_trace(go.Scatter3d(
        x=edge_traces['intra_isl']['x'],
        y=edge_traces['intra_isl']['y'],
        z=edge_traces['intra_isl']['z'],
        mode='lines',
        line=dict(color='rgba(135, 206, 250, 0.5)', width=1.5),
        name='Intra-Plane ISL',
        hoverinfo='skip'
    ))
    
    # Add Inter-plane ISL edges
    fig.add_trace(go.Scatter3d(
        x=edge_traces['inter_isl']['x'],
        y=edge_traces['inter_isl']['y'],
        z=edge_traces['inter_isl']['z'],
        mode='lines',
        line=dict(color='rgba(240, 128, 128, 0.4)', width=1.5),
        name='Inter-Plane ISL',
        hoverinfo='skip'
    ))

    # Add highlighted path trace
    if highlight_trace['x'] and highlight_path and len(highlight_path) >= 2:
        hops = len(highlight_path) - 1
        dist_m = sum(np.linalg.norm(G.nodes[u]['pos'] - G.nodes[v]['pos']) for u, v in zip(highlight_path[:-1], highlight_path[1:]))
        dist_km = dist_m / 1000.0
        lat_ms = (dist_m / 299792458.0) * 1000.0
        
        hover_list = []
        for idx_h, node in enumerate(highlight_path):
            hover_list.extend([f"Hop {idx_h}: {node}", f"Hop {idx_h+1}: {highlight_path[min(idx_h+1, hops)]}", None])
            
        fig.add_trace(go.Scatter3d(
            x=highlight_trace['x'],
            y=highlight_trace['y'],
            z=highlight_trace['z'],
            mode='lines+markers',
            line=dict(color='#00ffcc', width=6),
            marker=dict(size=6, color='#00ffcc'),
            name=f'Active Route ({hops} hops, {dist_km:.1f} km, {lat_ms:.2f} ms)',
            hovertext=hover_list[:len(highlight_trace['x'])],
            hoverinfo='text'
        ))
        
        arrow_trace = build_3d_arrowheads_for_path(G, highlight_path, color='#00ffcc', name_prefix='Active Route')
        if arrow_trace is not None:
            fig.add_trace(arrow_trace)

    # --- Plot nodes (Satellites & Ground Stations) ---
    sat_positions = []
    sat_node_ids = []
    sat_text = []
    gs_positions = []
    gs_node_ids = []
    gs_text = []
    
    highlight_nodes_info = [] # list of (pos, is_sat, text)
    highlight_nodes_set = set(highlight_path) if highlight_path else set()
    
    for node, data in G.nodes(data=True):
        pos = data['pos']
        node_type = data['type']
        
        if node in highlight_nodes_set:
            is_sat = (node_type == 'satellite')
            if is_sat:
                info_text = f"<b>{node}</b> (On Route)<br>Satellite<br>Plane: {data.get('plane', '')}<br>Index: {data.get('sat_idx', '')}"
            else:
                info_text = f"<b>{node}</b> (On Route)<br>Ground Station"
            highlight_nodes_info.append((pos, is_sat, info_text))
            continue
            
        if node_type == 'satellite':
            sat_positions.append(pos)
            sat_node_ids.append(node)
            sat_text.append(f"Satellite: {node}<br>Plane: {data.get('plane', '')}<br>Index: {data.get('sat_idx', '')}")
        elif node_type == 'ground_station':
            gs_positions.append(pos)
            gs_node_ids.append(node)
            gs_text.append(f"Ground Station: {node}")
            
    # Add Satellites (3D Mesh spheres with per-vertex customdata for instant 3D sphere hover highlighting)
    if sat_positions:
        sx, sy, sz, si, sj, sk, num_verts = generate_3d_spheres(sat_positions, radius=55000.0, is_satellite=True)
        sat_text_repeated = []
        sat_customdata_repeated = []
        for txt, nid in zip(sat_text, sat_node_ids):
            sat_text_repeated.extend([txt] * num_verts)
            sat_customdata_repeated.extend([[nid]] * num_verts)
        fig.add_trace(go.Mesh3d(
            x=sx, y=sy, z=sz, i=si, j=sj, k=sk,
            color='#64b5f6', opacity=0.95, flatshading=True,
            text=sat_text_repeated, customdata=sat_customdata_repeated,
            hoverinfo='text',
            name='Satellites',
            showlegend=True
        ))
        
    # Add Ground Stations (3D Mesh spheres with per-vertex customdata for instant 3D sphere hover highlighting)
    if gs_positions:
        mx, my, mz, mi, mj, mk, num_verts = generate_3d_spheres(gs_positions, radius=75000.0, is_satellite=False)
        gs_text_repeated = []
        gs_customdata_repeated = []
        for txt, nid in zip(gs_text, gs_node_ids):
            gs_text_repeated.extend([txt] * num_verts)
            gs_customdata_repeated.extend([[nid]] * num_verts)
        fig.add_trace(go.Mesh3d(
            x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
            color='#ff7043', opacity=0.95, flatshading=True,
            text=gs_text_repeated, customdata=gs_customdata_repeated,
            hoverinfo='text',
            name='Ground Stations',
            showlegend=True
        ))

    # Add Highlighted Nodes Scatter3d
    if highlight_nodes_x:
        fig.add_trace(go.Scatter3d(
            x=highlight_nodes_x, y=highlight_nodes_y, z=highlight_nodes_z,
            mode='markers',
            marker=dict(size=8, color='#00ffcc', opacity=1.0, symbol='circle',
                        line=dict(color='white', width=1.5)),
            text=highlight_nodes_text,
            hoverinfo='text',
            name='Route Node'
        ))

    # --- Set Layout ---
    # Set scene range slightly larger than orbit altitude
    max_range = EARTH_RADIUS * 1.5
    
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            y=0.95,
            font=dict(color='white', size=20)
        ),
        paper_bgcolor='#0b0f19', # Premium dark background
        plot_bgcolor='#0b0f19',
        showlegend=True,
        legend=dict(
            font=dict(color='white'),
            bgcolor='rgba(11, 15, 25, 0.6)',
            x=0.05,
            y=0.9
        ),
        scene=dict(
            xaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='', range=[-max_range, max_range]),
            yaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='', range=[-max_range, max_range]),
            zaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='', range=[-max_range, max_range]),
            camera=dict(
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0),
                eye=dict(x=1.2, y=1.2, z=0.8) # Beautiful angle view
            )
        ),
        margin=dict(r=0, l=0, b=0, t=40)
    )
    
    fig._network_graph = G
    return fig

def create_animated_3d_visualization(sim_results: dict[float, tuple[nx.Graph, list[dict]]],
                                     highlight_pair: tuple[str, str] = None,
                                     title: str = "Satellite Constellation Network Simulation") -> go.Figure:
    """
    Generates a 3D interactive Plotly visualization with a slider to switch between timesteps.
    
    Args:
        sim_results: Dictionary mapping timestamp (float) -> (Graph, list of GS path details).
        highlight_pair: Optional tuple of (source_gs_id, target_gs_id) to highlight.
        title: Base title of the visualization.
        
    Returns:
        A plotly.graph_objects.Figure instance.
    """
    fig = go.Figure()
    sorted_t = sorted(sim_results.keys())
    
    if not sorted_t:
        raise ValueError("sim_results must contain at least one timestep.")
        
    # Get first graph to identify ground stations and basic layout
    t_first = sorted_t[0]
    G_first, _ = sim_results[t_first]
    
    # Add Earth surface (Static Trace index 0)
    ex, ey, ez, tex, colorscale = generate_earth_sphere(width=1024, height=512)
    if tex is not None:
        fig.add_trace(go.Surface(
            x=ex, y=ey, z=ez,
            surfacecolor=tex,
            colorscale=colorscale,
            showscale=False,
            opacity=1.0,
            name='Earth',
            hoverinfo='skip',
            lighting=dict(ambient=0.6, diffuse=0.8, roughness=0.9, specular=0.2)
        ))
    else:
        fig.add_trace(go.Surface(
            x=ex, y=ey, z=ez,
            colorscale=[[0, '#101f30'], [1, '#1a365d']],
            showscale=False,
            opacity=0.7,
            name='Earth',
            hoverinfo='skip',
            lighting=dict(ambient=0.6, diffuse=0.8, roughness=0.9, specular=0.2)
        ))
    
    # Add static Ground Stations (Static Trace index 1)
    gs_positions = []
    gs_node_ids = []
    gs_text = []
    for node, data in G_first.nodes(data=True):
        if data.get('type') == 'ground_station':
            pos = data['pos']
            gs_positions.append(pos)
            gs_node_ids.append(node)
            gs_text.append(f"Ground Station: {node}")
            
    if gs_positions:
        mx, my, mz, mi, mj, mk, num_verts = generate_3d_spheres(gs_positions, radius=75000.0, is_satellite=False)
        gs_text_repeated = []
        gs_customdata_repeated = []
        for txt, nid in zip(gs_text, gs_node_ids):
            gs_text_repeated.extend([txt] * num_verts)
            gs_customdata_repeated.extend([[nid]] * num_verts)
        fig.add_trace(go.Mesh3d(
            x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
            color='#ff7043', opacity=0.95, flatshading=True,
            text=gs_text_repeated, customdata=gs_customdata_repeated,
            hoverinfo='text',
            name='Ground Stations',
            showlegend=True
        ))
    
    # Add static dummy traces for Legend (Static Traces indices 2-8)
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='lines',
        line=dict(color='rgba(135, 206, 250, 0.6)', width=1.5),
        name='Intra-Plane ISL',
        legendgroup='intra_isl',
        showlegend=True,
        visible=True
    ))
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='lines',
        line=dict(color='rgba(240, 128, 128, 0.5)', width=1.5),
        name='Inter-Plane ISL',
        legendgroup='inter_isl',
        showlegend=True,
        visible=True
    ))
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='lines',
        line=dict(color='rgba(255, 215, 0, 0.5)', width=1.5),
        name='Ground-Sat Link (GSL)',
        legendgroup='gsl',
        showlegend=True,
        visible=True
    ))
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='lines',
        line=dict(color='#ff1744', width=3.5),
        name='Failed Links',
        legendgroup='failed_links',
        showlegend=True,
        visible=True
    ))
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(size=4, color='#64b5f6', opacity=0.9),
        name='Satellite',
        legendgroup='satellite',
        showlegend=True,
        visible=True
    ))
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='lines+markers',
        line=dict(color='#00ffcc', width=6.0),
        marker=dict(size=6, color='#00ffcc'),
        name='Active Route Path',
        legendgroup='active_route',
        showlegend=True,
        visible=True
    ))
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(size=7.5, color='#00ffcc', opacity=1.0, line=dict(color='white', width=1.2)),
        name='Route Node',
        legendgroup='route_node',
        showlegend=True,
        visible=True
    ))
    
    num_static_traces = 9
    K = 9  # Dynamic traces per timestep: Orbits, Intra, Inter, GSL, FailedLinks, Satellites, RoutePath, RouteNodes, RouteArrows
    
    try:
        from tqdm import tqdm
        timestep_iter = tqdm(sorted_t, desc="Generating 3D Visualization Frames", unit="frame")
    except ImportError:
        timestep_iter = sorted_t

    # Generate all traces for all timesteps
    for idx, t in enumerate(timestep_iter):
        G, paths = sim_results[t]
        is_visible = (idx == 0)
        
        # Determine current highlighted path
        current_path = None
        if highlight_pair:
            src, dst = highlight_pair
            for p in paths:
                if (p['src'] == src and p['dst'] == dst) or (p['src'] == dst and p['dst'] == src):
                    if p['path'] is not None:
                        current_path = p['path']
                    break
        else:
            connected_paths = [p for p in paths if p['path'] is not None]
            if connected_paths:
                current_path = connected_paths[0]['path']
                
        # Orbits
        planes = {}
        for node, data in G.nodes(data=True):
            if data.get('type') == 'satellite':
                plane = data['plane']
                pos = data['pos']
                if plane not in planes:
                    planes[plane] = []
                planes[plane].append(pos)
                
        orbit_x, orbit_y, orbit_z = [], [], []
        for plane_idx, sat_positions in planes.items():
            if len(sat_positions) >= 2:
                positions_arr = np.array(sat_positions)
                center = np.mean(positions_arr, axis=0)
                
                v0 = positions_arr[0] / np.linalg.norm(positions_arr[0])
                normal = np.cross(positions_arr[0], positions_arr[1])
                normal = normal / np.linalg.norm(normal)
                v1 = np.cross(normal, v0)
                
                angles = []
                for pos in positions_arr:
                    x_proj = np.dot(pos, v0)
                    y_proj = np.dot(pos, v1)
                    angles.append(np.arctan2(y_proj, x_proj))
                    
                sorted_indices = np.argsort(angles)
                sorted_positions = positions_arr[sorted_indices]
                sorted_positions = np.vstack([sorted_positions, sorted_positions[0]])
                
                orbit_x.extend(sorted_positions[:, 0].tolist() + [None])
                orbit_y.extend(sorted_positions[:, 1].tolist() + [None])
                orbit_z.extend(sorted_positions[:, 2].tolist() + [None])
                
        fig.add_trace(go.Scatter3d(
            x=orbit_x, y=orbit_y, z=orbit_z,
            mode='lines',
            line=dict(color='rgba(100, 150, 250, 0.15)', width=1.5),
            name='Orbits',
            showlegend=False,
            hoverinfo='skip',
            visible=is_visible
        ))
        
        # Edges (Links)
        edge_traces = {
            'intra_isl': {'x': [], 'y': [], 'z': []},
            'inter_isl': {'x': [], 'y': [], 'z': []},
            'gsl': {'x': [], 'y': [], 'z': []}
        }
        failed_trace = {'x': [], 'y': [], 'z': [], 'hover': []}
        
        highlight_trace = {'x': [], 'y': [], 'z': []}
        highlight_edges = set()
        if current_path and len(current_path) >= 2:
            for u, v in zip(current_path[:-1], current_path[1:]):
                highlight_edges.add(frozenset([u, v]))
                
        for u, v, data in G.edges(data=True):
            pos_u = G.nodes[u]['pos']
            pos_v = G.nodes[v]['pos']
            
            if data.get('failed', False):
                lbl = f"BROKEN LINK: {u} <-> {v}"
                num_dashes = 20
                for k in range(num_dashes):
                    t0 = k / num_dashes
                    t1 = (k + 0.55) / num_dashes
                    sub1 = pos_u + t0 * (pos_v - pos_u)
                    sub2 = pos_u + t1 * (pos_v - pos_u)
                    failed_trace['x'].extend([sub1[0], sub2[0], None])
                    failed_trace['y'].extend([sub1[1], sub2[1], None])
                    failed_trace['z'].extend([sub1[2], sub2[2], None])
                    failed_trace['hover'].extend([lbl, lbl, None])
                continue

            edge_key = frozenset([u, v])
            if edge_key in highlight_edges:
                highlight_trace['x'].extend([pos_u[0], pos_v[0], None])
                highlight_trace['y'].extend([pos_u[1], pos_v[1], None])
                highlight_trace['z'].extend([pos_u[2], pos_v[2], None])
            else:
                edge_type = data.get('type', 'intra_isl')
                if edge_type in edge_traces:
                    edge_traces[edge_type]['x'].extend([pos_u[0], pos_v[0], None])
                    edge_traces[edge_type]['y'].extend([pos_u[1], pos_v[1], None])
                    edge_traces[edge_type]['z'].extend([pos_u[2], pos_v[2], None])
                    
        # Intra-Plane ISLs
        fig.add_trace(go.Scatter3d(
            x=edge_traces['intra_isl']['x'], y=edge_traces['intra_isl']['y'], z=edge_traces['intra_isl']['z'],
            mode='lines',
            line=dict(color='rgba(135, 206, 250, 0.4)', width=1.2),
            name='Intra-Plane ISL',
            legendgroup='intra_isl',
            showlegend=False,
            hoverinfo='skip',
            visible=is_visible
        ))
        
        # Inter-Plane ISLs
        fig.add_trace(go.Scatter3d(
            x=edge_traces['inter_isl']['x'], y=edge_traces['inter_isl']['y'], z=edge_traces['inter_isl']['z'],
            mode='lines',
            line=dict(color='rgba(240, 128, 128, 0.3)', width=1.2),
            name='Inter-Plane ISL',
            legendgroup='inter_isl',
            showlegend=False,
            hoverinfo='skip',
            visible=is_visible
        ))
        
        # GSLs
        fig.add_trace(go.Scatter3d(
            x=edge_traces['gsl']['x'], y=edge_traces['gsl']['y'], z=edge_traces['gsl']['z'],
            mode='lines',
            line=dict(color='rgba(255, 215, 0, 0.45)', width=1.5),
            name='Ground-Sat Link (GSL)',
            legendgroup='gsl',
            showlegend=False,
            hoverinfo='skip',
            visible=is_visible
        ))
        
        # Failed Links
        fig.add_trace(go.Scatter3d(
            x=failed_trace['x'], y=failed_trace['y'], z=failed_trace['z'],
            mode='lines',
            line=dict(color='#ff1744', width=3.5),
            name='Failed Links',
            legendgroup='failed_links',
            showlegend=False,
            hovertext=failed_trace['hover'],
            hoverinfo='text',
            visible=is_visible
        ))

        # Satellites (Mesh3d)
        sat_positions = []
        sat_node_ids = []
        sat_text = []
        
        highlight_nodes_info = []
        highlight_nodes_set = set(current_path) if current_path else set()
        
        for node, data in G.nodes(data=True):
            pos = data['pos']
            node_type = data['type']
            
            if node in highlight_nodes_set:
                is_sat = (node_type == 'satellite')
                if is_sat:
                    info_text = f"<b>{node}</b> (On Route)<br>Satellite<br>Plane: {data['plane']}<br>Index: {data['sat_idx']}"
                else:
                    info_text = f"<b>{node}</b> (On Route)<br>Ground Station"
                highlight_nodes_info.append((pos, is_sat, info_text))
                continue
                
            if node_type == 'satellite':
                sat_positions.append(pos)
                sat_node_ids.append(node)
                sat_text.append(f"Satellite: {node}<br>Plane: {data['plane']}<br>Index: {data['sat_idx']}")
                
        if sat_positions:
            sx, sy, sz, si, sj, sk, num_verts = generate_3d_spheres(sat_positions, radius=55000.0, is_satellite=True)
            sat_text_repeated = []
            sat_customdata_repeated = []
            for txt, nid in zip(sat_text, sat_node_ids):
                sat_text_repeated.extend([txt] * num_verts)
                sat_customdata_repeated.extend([[nid]] * num_verts)
            fig.add_trace(go.Mesh3d(
                x=sx, y=sy, z=sz, i=si, j=sj, k=sk,
                color='#64b5f6', opacity=0.95, flatshading=True,
                text=sat_text_repeated, customdata=sat_customdata_repeated,
                hoverinfo='text',
                name='Satellite',
                visible=is_visible
            ))
        else:
            fig.add_trace(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_visible))
            
        # Route Path (Highlighted links)
        if highlight_trace['x'] and current_path and len(current_path) >= 2:
            hops = len(current_path) - 1
            hover_list = []
            for idx_h, node in enumerate(current_path):
                hover_list.extend([f"Hop {idx_h}: {node}", f"Hop {idx_h+1}: {current_path[min(idx_h+1, hops)]}", None])
            fig.add_trace(go.Scatter3d(
                x=highlight_trace['x'], y=highlight_trace['y'], z=highlight_trace['z'],
                mode='lines+markers',
                line=dict(color='#00ffcc', width=6.0),
                marker=dict(size=6, color='#00ffcc'),
                name='Active Route Path',
                legendgroup='active_route',
                showlegend=False,
                hovertext=hover_list[:len(highlight_trace['x'])],
                hoverinfo='text',
                visible=is_visible
            ))
        else:
            fig.add_trace(go.Scatter3d(x=[], y=[], z=[], visible=is_visible))
        
        # Route Nodes (Mesh3d)
        if highlight_nodes_info:
            hx, hy, hz, hi, hj, hk = [], [], [], [], [], []
            highlight_text_repeated = []
            for h_idx, (pos, is_sat, txt) in enumerate(highlight_nodes_info):
                cur_x, cur_y, cur_z, cur_i, cur_j, cur_k, num_verts = generate_3d_spheres([pos], radius=75000.0 if is_sat else 90000.0, is_satellite=is_sat)
                shift = h_idx * num_verts
                hx.extend(cur_x)
                hy.extend(cur_y)
                hz.extend(cur_z)
                hi.extend([val + shift for val in cur_i])
                hj.extend([val + shift for val in cur_j])
                hk.extend([val + shift for val in cur_k])
                highlight_text_repeated.extend([txt] * num_verts)
                
            fig.add_trace(go.Mesh3d(
                x=hx, y=hy, z=hz, i=hi, j=hj, k=hk,
                color='#00ffcc', opacity=1.0, flatshading=True,
                text=highlight_text_repeated, hoverinfo='text',
                name='Route Node',
                visible=is_visible
            ))
        else:
            fig.add_trace(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_visible))
            
        # Route Arrows (Mesh3d 3D Arrowheads)
        if current_path and len(current_path) >= 2:
            arrow_trace = build_3d_arrowheads_for_path(G, current_path, color='#00ffcc', name_prefix='Active Route')
            if arrow_trace is not None:
                arrow_trace.visible = is_visible
                fig.add_trace(arrow_trace)
            else:
                fig.add_trace(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_visible))
        else:
            fig.add_trace(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_visible))
        
    # Create slider steps
    sliders_steps = []
    for j, t in enumerate(sorted_t):
        _, paths_t = sim_results[t]
        
        path_desc = "All Disconnected"
        if highlight_pair:
            src, dst = highlight_pair
            for p in paths_t:
                if (p['src'] == src and p['dst'] == dst) or (p['src'] == dst and p['dst'] == src):
                    if p['path'] is not None:
                        dist_km = p.get('distance_km', p.get('distance_m', 0.0) / 1000.0)
                        path_desc = f"{src} → {dst} | <b>{p['hops']} hops, {dist_km:.1f} km, {p['latency_ms']:.2f} ms</b>"
                    else:
                        path_desc = f"{src} → {dst} | <b style='color:#ff5252;'>Disconnected</b>"
                    break
        else:
            connected_paths = [p for p in paths_t if p['path'] is not None]
            if connected_paths:
                p = connected_paths[0]
                dist_km = p.get('distance_km', p.get('distance_m', 0.0) / 1000.0)
                path_desc = f"{p['src']} → {p['dst']} | <b>{p['hops']} hops, {dist_km:.1f} km, {p['latency_ms']:.2f} ms</b>"
                
        visibility = [True] * num_static_traces
        for step_idx in range(len(sorted_t)):
            is_current = (step_idx == j)
            visibility.extend([is_current] * K)
            
        step_title = (
            f"<b>{title}</b><br>"
            f"<span style='font-size: 13px; color: #cbd5e1; font-weight: normal;'>"
            f"Time: <b>{t:.0f}s</b> | Active Route: {path_desc}"
            f"</span>"
        )
        
        step_item = dict(
            method="update",
            args=[
                {"visible": visibility},
                {"title.text": step_title}
            ],
            label=f"{t:.0f}s"
        )
        sliders_steps.append(step_item)
        
    first_paths = sim_results[sorted_t[0]][1]
    initial_desc = "All Disconnected"
    if highlight_pair:
        src, dst = highlight_pair
        for p in first_paths:
            if (p['src'] == src and p['dst'] == dst) or (p['src'] == dst and p['dst'] == src):
                if p['path'] is not None:
                    dist_km = p.get('distance_km', p.get('distance_m', 0.0) / 1000.0)
                    initial_desc = f"{src} → {dst} | <b>{p['hops']} hops, {dist_km:.1f} km, {p['latency_ms']:.2f} ms</b>"
                else:
                    initial_desc = f"{src} → {dst} | <b style='color:#ff5252;'>Disconnected</b>"
                break
    else:
        connected_first = [p for p in first_paths if p['path'] is not None]
        if connected_first:
            p = connected_first[0]
            dist_km = p.get('distance_km', p.get('distance_m', 0.0) / 1000.0)
            initial_desc = f"{p['src']} → {p['dst']} | <b>{p['hops']} hops, {dist_km:.1f} km, {p['latency_ms']:.2f} ms</b>"
            
    initial_title = (
        f"<b>{title}</b><br>"
        f"<span style='font-size: 13px; color: #cbd5e1; font-weight: normal;'>"
        f"Time: <b>{sorted_t[0]:.0f}s</b> | Active Route: {initial_desc}"
        f"</span>"
    )
        
    max_range = EARTH_RADIUS * 1.5
    fig.update_layout(
        title=dict(
            text=initial_title,
            x=0.5, y=0.96, font=dict(color='white', size=18), xanchor='center'
        ),
        paper_bgcolor='#0b0f19',
        plot_bgcolor='#0b0f19',
        showlegend=True,
        legend=dict(
            font=dict(color='white'),
            bgcolor='rgba(11, 15, 25, 0.7)',
            x=0.02, y=0.95
        ),
        scene=dict(
            xaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='', range=[-max_range, max_range]),
            yaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='', range=[-max_range, max_range]),
            zaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title='', range=[-max_range, max_range]),
            camera=dict(
                up=dict(x=0, y=0, z=1),
                center=dict(x=0, y=0, z=0),
                eye=dict(x=1.2, y=1.2, z=0.8)
            )
        ),
        sliders=[dict(
            active=0,
            yanchor="top",
            xanchor="left",
            currentvalue={"font": {"size": 15, "color": "white"}, "prefix": "Timestep: ", "visible": True, "xanchor": "right"},
            transition={"duration": 300, "easing": "cubic-in-out"},
            pad={"b": 10, "t": 50},
            len=0.9,
            x=0.05,
            y=0.05,
            steps=sliders_steps,
            font={"color": "white"}
        )],
        margin=dict(r=0, l=0, b=0, t=50)
    )
    
    fig._network_graph = G_first
    return fig

def inject_hover_highlight_script(html_content: str, G: nx.Graph) -> str:
    """
    Injects custom high-performance client-side JavaScript and CSS into a Plotly HTML string.
    When a user hovers over any satellite or ground station node, all connected links
    (ISLs and GSLs) are dynamically highlighted in bright glowing yellow, and a floating
    dark-mode HUD overlay displays node metadata.
    """
    if G is None or not isinstance(G, nx.Graph):
        return html_content

    import json
    import math

    node_adjacency = {}
    node_info = {}

    for u in G.nodes():
        data = G.nodes[u]
        pos_u = data.get('pos')
        if pos_u is None:
            continue
        pos_u_list = pos_u.tolist() if isinstance(pos_u, np.ndarray) else list(pos_u)

        x, y, z = pos_u_list[0], pos_u_list[1], pos_u_list[2]
        r = math.sqrt(x**2 + y**2 + z**2)
        lat = math.degrees(math.asin(max(-1.0, min(1.0, z / max(r, 1e-6)))))
        lon = math.degrees(math.atan2(y, x))

        n_type = data.get('type', 'node')
        plane = data.get('plane', None)
        sat_idx = data.get('sat_idx', None)

        node_info[str(u)] = {
            'type': 'Satellite' if n_type == 'satellite' else 'Ground Station',
            'lat_lon': f"{lat:.2f}°, {lon:.2f}°",
            'plane': plane,
            'sat_idx': sat_idx,
            'pos': pos_u_list
        }

        links = []
        for v in G.neighbors(u):
            pos_v = G.nodes[v].get('pos')
            if pos_v is not None:
                pos_v_list = pos_v.tolist() if isinstance(pos_v, np.ndarray) else list(pos_v)
                links.append([pos_u_list, pos_v_list, str(v)])

        node_adjacency[str(u)] = links

    adj_json = json.dumps(node_adjacency)
    info_json = json.dumps(node_info)

    js_code = r"""
    <!-- NODE LINK CLICK HIGHLIGHTING & HUD INJECTION -->
    <script>
    window.NODE_ADJACENCY = __NODE_ADJACENCY__;
    window.NODE_INFO = __NODE_INFO__;

    document.addEventListener("DOMContentLoaded", function() {
        function initClickHighlighting() {
            var plotDivs = document.getElementsByClassName("plotly-graph-div");
            if (!plotDivs || plotDivs.length === 0) {
                setTimeout(initClickHighlighting, 150);
                return;
            }
            var gd = plotDivs[0];
            var nodeAdjacency = window.NODE_ADJACENCY || {};
            var nodeInfo = window.NODE_INFO || {};

            // Inject HUD Container Panel
            var hud = document.createElement("div");
            hud.id = "hover-node-hud";
            hud.style.cssText = "position: absolute; top: 16px; right: 16px; background: rgba(11, 15, 25, 0.92); backdrop-filter: blur(12px); color: #f8fafc; border: 1px solid rgba(56, 189, 248, 0.6); border-radius: 10px; padding: 12px 18px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 13px; z-index: 9999; pointer-events: none; display: none; box-shadow: 0 8px 32px rgba(0,0,0,0.7); line-height: 1.5; min-width: 240px;";
            if (gd.parentNode) gd.parentNode.style.position = "relative";
            (gd.parentNode || document.body).appendChild(hud);

            var highlightTraceIdx = -1;
            for (var k = 0; k < gd.data.length; k++) {
                if (gd.data[k].name === 'Hovered Links') {
                    highlightTraceIdx = k;
                    break;
                }
            }

            var selectedNodeId = null;
            var lastClickTime = 0;
            var lastClickedNodeId = null;

            function extractNodeId(pt) {
                if (!pt) return null;
                if (Array.isArray(pt.customdata) && pt.customdata.length > 0) {
                    return pt.customdata[0];
                } else if (typeof pt.customdata === "string") {
                    return pt.customdata;
                } else if (pt.text) {
                    var rawText = pt.text;
                    var m = rawText.match(/(?:Satellite|Ground Station):\s*([\w_-]+)/i) || rawText.match(/<b>([\w_-]+)<\/b>/i) || rawText.match(/^([\w_-]+)/);
                    if (m) return m[1];
                }
                return null;
            }

            function renderHud(nodeId, isClicked) {
                if (!nodeId || !nodeInfo[nodeId]) {
                    hud.style.display = "none";
                    return;
                }
                var info = nodeInfo[nodeId] || {};
                var links = nodeAdjacency[nodeId] || [];
                var typeIcon = (info.type === 'Satellite') ? '🛰️' : '📡';
                var planeStr = (info.plane !== null && info.plane !== undefined) ? (" | Plane " + info.plane + " #" + info.sat_idx) : "";
                var statusBadge = isClicked ? "<span style='background:rgba(255,0,255,0.25); color:#ff77ff; border:1px solid #ff00ff; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:8px;'>SELECTED</span>" : "";

                hud.style.display = "block";
                hud.innerHTML = "<div style='color:#38bdf8; font-weight:bold; font-size:14px; border-bottom:1px solid rgba(255,255,255,0.12); padding-bottom:5px; margin-bottom:6px;'>" + typeIcon + " " + nodeId + statusBadge + "</div>" +
                                "<div><span style='color:#94a3b8;'>Type:</span> <span style='color:#facc15; font-weight:bold;'>" + (info.type || 'Node') + planeStr + "</span></div>" +
                                "<div><span style='color:#94a3b8;'>Position:</span> <span style='color:#e2e8f0;'>" + (info.lat_lon || 'N/A') + "</span></div>" +
                                "<div><span style='color:#94a3b8;'>Connected Links:</span> <span style='color:#4ade80; font-weight:bold;'>" + links.length + " links</span></div>" +
                                (isClicked ? "<div style='margin-top:6px; font-size:11px; color:#94a3b8; font-style:italic;'>Click node again to unselect</div>" : "<div style='margin-top:6px; font-size:11px; color:#64748b; font-style:italic;'>Click node to highlight connected links</div>");
            }

            function applyLinkHighlight(nodeId) {
                var hx = [null], hy = [null], hz = [null];
                if (nodeId && nodeAdjacency[nodeId]) {
                    var links = nodeAdjacency[nodeId];
                    if (links.length > 0) {
                        hx = []; hy = []; hz = [];
                        for (var i = 0; i < links.length; i++) {
                            var p1 = links[i][0];
                            var p2 = links[i][1];
                            hx.push(p1[0], p2[0], null);
                            hy.push(p1[1], p2[1], null);
                            hz.push(p1[2], p2[2], null);
                        }
                    }
                }
                if (highlightTraceIdx >= 0 && highlightTraceIdx < gd.data.length) {
                    gd.data[highlightTraceIdx].x = hx;
                    gd.data[highlightTraceIdx].y = hy;
                    gd.data[highlightTraceIdx].z = hz;

                    // Plotly.react recalculates internal calcdata so gl3d camera passes never overwrite the line buffer
                    if (window.Plotly && typeof Plotly.react === "function") {
                        Plotly.react(gd, gd.data, gd.layout).catch(function(){});
                    } else {
                        Plotly.restyle(gd, { x: [hx], y: [hy], z: [hz] }, [highlightTraceIdx]).catch(function(){});
                    }
                }
            }

            // 1. Hover: Show HUD info when no node is selected; if a node is selected, keep selection locked
            gd.on('plotly_hover', function(data) {
                if (selectedNodeId) return; // Keep locked on selected node
                if (!data || !data.points || data.points.length === 0) return;
                var nodeId = extractNodeId(data.points[0]);
                if (nodeId && nodeInfo[nodeId]) {
                    renderHud(nodeId, false);
                }
            });

            gd.on('plotly_unhover', function(data) {
                if (selectedNodeId) return; // Keep locked on selected node
                hud.style.display = "none";
            });

            // 2. Click: Toggle selection on click (with 2000ms debounce for same node to prevent double-fire unselect)
            gd.on('plotly_click', function(data) {
                if (!data || !data.points || data.points.length === 0) return;
                var clickedNodeId = extractNodeId(data.points[0]);
                if (!clickedNodeId || !nodeInfo[clickedNodeId]) return;

                var now = Date.now();
                if (clickedNodeId === lastClickedNodeId && (now - lastClickTime) < 2000) {
                    return; // Ignore rapid double-fire from mouseup event
                }
                lastClickTime = now;
                lastClickedNodeId = clickedNodeId;

                var targetNodeId = (selectedNodeId === clickedNodeId) ? null : clickedNodeId;
                selectedNodeId = targetNodeId;

                renderHud(selectedNodeId, selectedNodeId !== null);

                setTimeout(function() {
                    applyLinkHighlight(selectedNodeId);
                }, 0);
            });
            // Clear initial bounding box placeholder line on startup
            setTimeout(function() {
                if (highlightTraceIdx >= 0 && highlightTraceIdx < gd.data.length && !selectedNodeId) {
                    applyLinkHighlight(null);
                }
            }, 100);
        }

        initClickHighlighting();
    });
    </script>
    """.replace("__NODE_ADJACENCY__", adj_json).replace("__NODE_INFO__", info_json)

    if "</body>" in html_content:
        return html_content.replace("</body>", js_code + "\n</body>")
    else:
        return html_content + js_code

def export_visualization_html(fig: go.Figure, output_path: str, G: nx.Graph = None):
    """
    Exports the Plotly figure to a standalone HTML file with interactive node hover link highlighting.
    """
    if G is None:
        G = getattr(fig, '_network_graph', None)

    if G is not None:
        has_hover_trace = any(getattr(tr, 'name', '') == 'Hovered Links' for tr in fig.data)
        if not has_hover_trace:
            r_bound = EARTH_RADIUS * 1.5
            fig.add_trace(go.Scatter3d(
                x=[-r_bound, r_bound, None],
                y=[-r_bound, r_bound, None],
                z=[-r_bound, r_bound, None],
                mode='lines',
                line=dict(color='#ff00ff', width=9),
                name='Hovered Links',
                hoverinfo='skip',
                visible=True,
                showlegend=False
            ))

    html_content = fig.to_html(
        include_plotlyjs='cdn',
        full_html=True,
        config={'responsive': True}
    )

    if G is not None:
        html_content = inject_hover_highlight_script(html_content, G)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
