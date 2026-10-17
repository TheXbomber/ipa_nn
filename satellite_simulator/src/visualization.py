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
            
    return x_all, y_all, z_all, i_all, j_all, k_all, num_verts_per_sphere, len(triangles)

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
            
    # Add Satellites (3D Mesh spheres with per-face customdata for accurate 3D click/hover raycasting)
    if sat_positions:
        sx, sy, sz, si, sj, sk, num_verts, num_faces = generate_3d_spheres(sat_positions, radius=55000.0, is_satellite=True)
        sat_text_repeated = []
        sat_customdata_repeated = []
        for txt, nid in zip(sat_text, sat_node_ids):
            sat_text_repeated.extend([txt] * num_faces)
            sat_customdata_repeated.extend([[nid]] * num_faces)
        fig.add_trace(go.Mesh3d(
            x=sx, y=sy, z=sz, i=si, j=sj, k=sk,
            color='#64b5f6', opacity=0.95, flatshading=True,
            text=sat_text_repeated, customdata=sat_customdata_repeated,
            hoverinfo='text',
            name='Satellites',
            showlegend=True
        ))
        
    # Add Ground Stations (3D Mesh spheres with per-face customdata for accurate 3D click/hover raycasting)
    if gs_positions:
        mx, my, mz, mi, mj, mk, num_verts, num_faces = generate_3d_spheres(gs_positions, radius=75000.0, is_satellite=False)
        gs_text_repeated = []
        gs_customdata_repeated = []
        for txt, nid in zip(gs_text, gs_node_ids):
            gs_text_repeated.extend([txt] * num_faces)
            gs_customdata_repeated.extend([[nid]] * num_faces)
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
    
    # Add Hovered Links trace
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='lines',
        line=dict(color='#ff00ff', width=9),
        name='Hovered Links',
        hoverinfo='skip',
        visible=True,
        showlegend=False
    ))
    
    fig._network_graph = G
    fig._sim_results = {0.0: (G, [])}
    fig._sorted_t = [0.0]
    return fig

def create_animated_3d_visualization(sim_results: dict[float, tuple[nx.Graph, list[dict]]],
                                     highlight_pair: tuple[str, str] = None,
                                     title: str = "Satellite Constellation Network Simulation",
                                     initial_time: float = None) -> go.Figure:
    """
    Generates a 3D interactive Plotly visualization with a slider to switch between timesteps.
    
    Args:
        sim_results: Dictionary mapping timestamp (float) -> (Graph, list of GS path details).
        highlight_pair: Optional tuple of (source_gs_id, target_gs_id) to highlight.
        title: Base title of the visualization.
        initial_time: Optional timestep in seconds to set as the initially active frame.
        
    Returns:
        A plotly.graph_objects.Figure instance.
    """
    fig = go.Figure()
    sorted_t = sorted(sim_results.keys())
    
    if not sorted_t:
        raise ValueError("sim_results must contain at least one timestep.")

    active_idx = 0
    if initial_time is not None and sorted_t:
        active_idx = min(range(len(sorted_t)), key=lambda i: abs(sorted_t[i] - initial_time))
        
    # Get first graph to identify ground stations and basic layout
    t_first = sorted_t[active_idx]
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
        mx, my, mz, mi, mj, mk, num_verts, num_faces = generate_3d_spheres(gs_positions, radius=75000.0, is_satellite=False)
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
            legendgroup='ground_stations',
            showlegend=False
        ))
    
    # Add static dummy traces for Legend (Static Traces indices 2-9)
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(size=8, color='#ff7043', symbol='circle'),
        name='Ground Stations',
        legendgroup='ground_stations',
        showlegend=bool(gs_positions),
        visible=True
    ))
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
        marker=dict(size=8, color='#64b5f6', symbol='circle'),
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
        marker=dict(size=8, color='#00ffcc', symbol='circle', line=dict(color='white', width=1.2)),
        name='Route Node',
        legendgroup='route_node',
        showlegend=True,
        visible=True
    ))
    
    # Add static Hovered Links trace (Static Trace index 10)
    fig.add_trace(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='lines',
        line=dict(color='#ff00ff', width=9),
        name='Hovered Links',
        hoverinfo='skip',
        visible=True,
        showlegend=False
    ))
    
    num_static_traces = 11
    K = 9  # Dynamic traces per timestep: Orbits, Intra, Inter, GSL, FailedLinks, Satellites, RoutePath, RouteNodes, RouteArrows
    
    pbar = None
    if len(sorted_t) > 1:
        try:
            from tqdm import tqdm
            pbar = tqdm(total=len(sorted_t) + 1, desc="Generating 3D Visualization", unit="step")
        except ImportError:
            pbar = None

    # Generate all traces for all timesteps
    for idx, t in enumerate(sorted_t):
        if pbar is not None:
            pbar.set_postfix_str(f"Frame {idx+1}/{len(sorted_t)}")
        G, paths = sim_results[t]
        is_visible = (idx == active_idx)
        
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
                highlight_nodes_info.append((pos, is_sat, info_text, node))
                continue
                
            if node_type == 'satellite':
                sat_positions.append(pos)
                sat_node_ids.append(node)
                sat_text.append(f"Satellite: {node}<br>Plane: {data['plane']}<br>Index: {data['sat_idx']}")
                
        if sat_positions:
            sx, sy, sz, si, sj, sk, num_verts, num_faces = generate_3d_spheres(sat_positions, radius=55000.0, is_satellite=True)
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
                legendgroup='satellite',
                showlegend=False,
                visible=is_visible
            ))
        else:
            fig.add_trace(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_visible, legendgroup='satellite', showlegend=False))
            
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
            highlight_customdata_repeated = []
            for h_idx, (pos, is_sat, txt, nid) in enumerate(highlight_nodes_info):
                cur_x, cur_y, cur_z, cur_i, cur_j, cur_k, num_verts, num_faces = generate_3d_spheres([pos], radius=75000.0 if is_sat else 90000.0, is_satellite=is_sat)
                shift = h_idx * num_verts
                hx.extend(cur_x)
                hy.extend(cur_y)
                hz.extend(cur_z)
                hi.extend([val + shift for val in cur_i])
                hj.extend([val + shift for val in cur_j])
                hk.extend([val + shift for val in cur_k])
                highlight_text_repeated.extend([txt] * num_verts)
                highlight_customdata_repeated.extend([[nid]] * num_verts)
                
            fig.add_trace(go.Mesh3d(
                x=hx, y=hy, z=hz, i=hi, j=hj, k=hk,
                color='#00ffcc', opacity=1.0, flatshading=True,
                text=highlight_text_repeated, customdata=highlight_customdata_repeated, hoverinfo='text',
                name='Route Node',
                legendgroup='route_node',
                showlegend=False,
                visible=is_visible
            ))
        else:
            fig.add_trace(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_visible, legendgroup='route_node', showlegend=False))
            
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
        
        if pbar is not None:
            pbar.update(1)
        
    # Create slider steps
    if pbar is not None:
        pbar.set_postfix_str("Building slider controls")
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
        
    first_paths = sim_results[sorted_t[active_idx]][1]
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
        f"Time: <b>{sorted_t[active_idx]:.0f}s</b> | Active Route: {initial_desc}"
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
            active=active_idx,
            yanchor="top",
            xanchor="left",
            currentvalue={"visible": False},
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
    
    if pbar is not None:
        pbar.update(1)
        pbar.close()

    fig._network_graph = G_first
    return fig

def inject_hover_highlight_script(html_content: str, G: nx.Graph = None, frames: list = None) -> str:
    """
    Injects custom high-performance client-side JavaScript and CSS into a Plotly HTML string.
    When a user hovers over any satellite or ground station node, all connected links
    (ISLs and GSLs) are dynamically highlighted in bright glowing yellow, and a floating
    dark-mode HUD overlay displays node metadata.
    """
    import json
    import math

    def extract_graph_adjacency_and_info(graph: nx.Graph):
        adj = {}
        info = {}
        if graph is None or not isinstance(graph, nx.Graph):
            return adj, info

        for u in graph.nodes():
            data = graph.nodes[u]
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

            info[str(u)] = {
                'type': 'Satellite' if n_type == 'satellite' else 'Ground Station',
                'lat_lon': f"{lat:.2f}°, {lon:.2f}°",
                'plane': plane,
                'sat_idx': sat_idx,
                'pos': pos_u_list
            }

            links = []
            for v in graph.neighbors(u):
                pos_v = graph.nodes[v].get('pos')
                if pos_v is not None:
                    pos_v_list = pos_v.tolist() if isinstance(pos_v, np.ndarray) else list(pos_v)
                    links.append([pos_u_list, pos_v_list, str(v)])

            adj[str(u)] = links
        return adj, info

    frames_adjacency = []
    frames_info = []

    if frames and len(frames) > 0:
        for f in frames:
            g = f.get('topo_graph') if isinstance(f, dict) else f
            f_adj, f_inf = extract_graph_adjacency_and_info(g)
            f_decisions = f.get('hop_decisions', {}) if isinstance(f, dict) else {}
            if f_decisions:
                for nid_str, dec in f_decisions.items():
                    if str(nid_str) in f_inf:
                        f_inf[str(nid_str)]['hop_decision'] = dec
                    else:
                        f_inf[str(nid_str)] = {'type': 'Satellite', 'hop_decision': dec}
            f_loop = f.get('loop_info') if isinstance(f, dict) else None
            if f_loop:
                det_nid = str(f_loop.get('detected_at_id', ''))
                tgt_nid = str(f_loop.get('target_id', ''))
                if det_nid:
                    if det_nid in f_inf:
                        f_inf[det_nid]['loop_info'] = f_loop
                        f_inf[det_nid]['is_loop_detector'] = True
                    else:
                        f_inf[det_nid] = {'type': 'Satellite', 'loop_info': f_loop, 'is_loop_detector': True}
                if tgt_nid:
                    if tgt_nid in f_inf:
                        f_inf[tgt_nid]['loop_info'] = f_loop
                        f_inf[tgt_nid]['is_loop_target'] = True
                    else:
                        f_inf[tgt_nid] = {'type': 'Satellite', 'loop_info': f_loop, 'is_loop_target': True}
            frames_adjacency.append(f_adj)
            frames_info.append(f_inf)
        node_adjacency = frames_adjacency[0]
        node_info = frames_info[0]
    elif G is not None and isinstance(G, nx.Graph):
        node_adjacency, node_info = extract_graph_adjacency_and_info(G)
        frames_adjacency = [node_adjacency]
        frames_info = [node_info]
    else:
        node_adjacency, node_info = {}, {}
        frames_adjacency, frames_info = [{}], [{}]

    adj_json = json.dumps(node_adjacency)
    info_json = json.dumps(node_info)
    frames_adj_json = json.dumps(frames_adjacency)
    frames_info_json = json.dumps(frames_info)

    js_code = r"""
    <!-- NODE LINK CLICK HIGHLIGHTING & HUD INJECTION -->
    <script>
    window.NODE_ADJACENCY = __NODE_ADJACENCY__;
    window.NODE_INFO = __NODE_INFO__;
    window.FRAMES_ADJACENCY = __FRAMES_ADJACENCY__;
    window.FRAMES_INFO = __FRAMES_INFO__;

    document.addEventListener("DOMContentLoaded", function() {
        function initClickHighlighting() {
            var plotDivs = document.getElementsByClassName("plotly-graph-div");
            if (!plotDivs || plotDivs.length === 0) {
                setTimeout(initClickHighlighting, 150);
                return;
            }
            var gd = plotDivs[0];

            function detectCurrentFrameIndex() {
                if (!window.FRAMES_ADJACENCY || window.FRAMES_ADJACENCY.length <= 1) return 0;
                if (gd.layout && gd.layout.sliders && gd.layout.sliders.length > 0 && typeof gd.layout.sliders[0].active === 'number') {
                    return gd.layout.sliders[0].active;
                }
                var K_dynamic = 10;
                var num_static = 5;
                for (var j = 0; j < window.FRAMES_ADJACENCY.length; j++) {
                    var trIdx = num_static + j * K_dynamic;
                    if (trIdx < gd.data.length && gd.data[trIdx].visible === true) {
                        return j;
                    }
                }
                return 0;
            }

            function getActiveAdjacency() {
                var idx = detectCurrentFrameIndex();
                if (window.FRAMES_ADJACENCY && window.FRAMES_ADJACENCY[idx]) {
                    return window.FRAMES_ADJACENCY[idx];
                }
                return window.NODE_ADJACENCY || {};
            }

            function getActiveNodeInfo() {
                var idx = detectCurrentFrameIndex();
                if (window.FRAMES_INFO && window.FRAMES_INFO[idx]) {
                    return window.FRAMES_INFO[idx];
                }
                return window.NODE_INFO || {};
            }

            // Inject HUD Container Panel
            var hud = document.createElement("div");
            hud.id = "hover-node-hud";
            hud.style.cssText = "position: absolute; top: 16px; right: 16px; background: rgba(11, 15, 25, 0.94); backdrop-filter: blur(12px); color: #f8fafc; border: 1px solid rgba(56, 189, 248, 0.6); border-radius: 10px; padding: 12px 18px; font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 13px; z-index: 9999; pointer-events: none; display: none; box-shadow: 0 8px 32px rgba(0,0,0,0.7); line-height: 1.5; min-width: 240px; scrollbar-width: thin; scrollbar-color: rgba(56,189,248,0.5) rgba(11,15,25,0.5);";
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

            function closeHighlight() {
                selectedNodeId = null;
                lastClickedNodeId = null;
                hud.style.display = "none";
                hud.style.pointerEvents = "none";
                applyLinkHighlight(null);
            }

            function renderHud(nodeId, isClicked) {
                var nodeInfo = getActiveNodeInfo();
                var nodeAdjacency = getActiveAdjacency();
                if (!nodeId || !nodeInfo[nodeId]) {
                    hud.style.display = "none";
                    hud.style.pointerEvents = "none";
                    return;
                }
                var info = nodeInfo[nodeId] || {};
                var links = nodeAdjacency[nodeId] || [];
                var typeIcon = (info.type === 'Satellite') ? '🛰️' : '📡';
                var planeStr = (info.plane !== null && info.plane !== undefined) ? (" | Plane " + info.plane + " #" + info.sat_idx) : "";
                var statusBadge = isClicked ? "<span style='background:rgba(255,0,255,0.25); color:#ff77ff; border:1px solid #ff00ff; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:8px;'>SELECTED</span>" : "";
                if (info.is_loop_detector) {
                    statusBadge += "<span style='background:rgba(239,68,68,0.25); color:#ff1744; border:1px solid #ef4444; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:6px; font-weight:bold;'>LOOP DETECTED</span>";
                } else if (info.is_loop_target) {
                    statusBadge += "<span style='background:rgba(239,68,68,0.25); color:#ff5252; border:1px solid #ef4444; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:6px; font-weight:bold;'>LOOP TARGET</span>";
                }
                var closeBtn = isClicked ? "<button id='hud-close-btn' title='Close highlight' style='position:absolute; top:10px; right:10px; background:rgba(255,255,255,0.08); border:1px solid rgba(255,255,255,0.2); border-radius:5px; color:#cbd5e1; font-size:15px; font-weight:bold; line-height:1; width:22px; height:22px; cursor:pointer; display:flex; align-items:center; justify-content:center; transition:all 0.15s ease;' onmouseover='this.style.color=\"#ffffff\";this.style.background=\"rgba(239,68,68,0.5)\";this.style.borderColor=\"#ef4444\";' onmouseout='this.style.color=\"#cbd5e1\";this.style.background=\"rgba(255,255,255,0.08)\";this.style.borderColor=\"rgba(255,255,255,0.2)\";'>&times;</button>" : "";
                var titlePad = isClicked ? "padding-right:26px;" : "";

                var loopBanner = "";
                if (info.loop_info) {
                    var l = info.loop_info;
                    var priorText = (l.prior_hops && l.prior_hops.length > 0) ? ("prior: " + l.prior_hops.map(function(h){ return "H" + h; }).join(", ")) : "re-visited";
                    if (info.is_loop_detector) {
                        loopBanner = "<div style='background:rgba(239,68,68,0.22); border:1.5px solid #ef4444; border-radius:6px; padding:8px 12px; margin-bottom:10px; color:#fee2e2; font-size:12px; line-height:1.45;'>" +
                            "<div style='color:#ff1744; font-weight:bold; font-size:12.5px; margin-bottom:3px;'>⚠️ ROUTING LOOP DETECTED HERE</div>" +
                            "<div>Forwarded packet to <b style='color:#fca5a5;'>" + (l.target_id || ("node_" + l.target_idx)) + "</b> (Hop " + l.hop_count + "), but this node was already visited at <b>" + priorText + "</b>. Forwarding aborted to prevent endless cycling.</div>" +
                            "</div>";
                    } else if (info.is_loop_target) {
                        loopBanner = "<div style='background:rgba(239,68,68,0.22); border:1.5px solid #ef4444; border-radius:6px; padding:8px 12px; margin-bottom:10px; color:#fee2e2; font-size:12px; line-height:1.45;'>" +
                            "<div style='color:#ff1744; font-weight:bold; font-size:12.5px; margin-bottom:3px;'>🔄 RE-VISITED NODE (LOOP TARGET)</div>" +
                            "<div>Incoming loop edge from <b style='color:#fca5a5;'>" + (l.detected_at_id || ("node_" + l.detected_at_idx)) + "</b> at Hop " + l.hop_count + ". This node was previously visited at <b>" + priorText + "</b>.</div>" +
                            "</div>";
                    }
                }

                var decHtml = "";
                var hasHopDecision = false;
                if (info.hop_decision) {
                    var decList = Array.isArray(info.hop_decision) ? info.hop_decision : [info.hop_decision];
                    if (decList.length > 0) {
                        hasHopDecision = true;
                        for (var dIdx = 0; dIdx < decList.length; dIdx++) {
                            var dec = decList[dIdx];
                            var tblTargetStr = dec.table_info || "N/A";
                            var optInfoStr = dec.oracle_info || dec.optimal_info;
                            var optChoiceHtml = optInfoStr ? (" | <span style='color:#94a3b8;'>Oracle Choice:</span> <span style='color:#facc15; font-weight:bold;'>" + optInfoStr + "</span>") : "";
                            var reactInfoStr = dec.local_dijkstra_info || dec.reactive_info;
                            var reactChoiceHtml = reactInfoStr ? (" | <span style='color:#94a3b8;'>Local Dijkstra:</span> <span style='color:#ff9100; font-weight:bold;'>" + reactInfoStr + "</span>") : "";
                            var infStr = (typeof dec.hop_inf_us === 'number') ? (dec.hop_inf_us.toFixed(2) + " μs") : (dec.hop_inf_us || "0.00 μs");
                            var hopNumStr = (typeof dec.hop_count === 'number') ? (dec.hop_count < 10 ? "0" + dec.hop_count : "" + dec.hop_count) : ("" + dec.hop_count);

                            decHtml += "<div style='border-top:1px solid rgba(255,255,255,0.12); margin-top:10px; padding-top:8px;'>";
                            decHtml += "<div style='display:flex; justify-content:space-between; align-items:center; margin-bottom:5px;'>";
                            decHtml += "<span style='color:#38bdf8; font-weight:bold; font-size:13px;'>⚡ Hop " + hopNumStr + " Forwarding</span>";
                            decHtml += "<span style='color:#c084fc; font-size:10.5px; background:rgba(192,132,252,0.15); border:1px solid rgba(192,132,252,0.3); border-radius:4px; padding:1px 6px;'>Target: " + (dec.dst || "N/A") + "</span>";
                            decHtml += "</div>";

                            decHtml += "<div style='font-size:11.5px; line-height:1.45; margin-bottom:6px;'>";
                            decHtml += "<div><span style='color:#94a3b8;'>Next Hop:</span> <b style='color:#facc15;'>Port " + dec.port_selected + " &rarr; " + (dec.selected_neighbor || "N/A") + "</b> <span style='color:#4ade80; font-size:10.5px;'>[" + (dec.selection_type || "") + "]</span></div>";
                            decHtml += "<div><span style='color:#94a3b8;'>Mode:</span> <span style='color:#38bdf8;'>" + (dec.mode || "N/A") + "</span> | <span style='color:#94a3b8;'>Table Route:</span> <span style='color:#60a5fa;'>" + tblTargetStr + "</span>" + optChoiceHtml + reactChoiceHtml + "</div>";
                            decHtml += "<div><span style='color:#94a3b8;'>Inference Latency:</span> <span style='color:#c084fc;'>" + infStr + "</span>" + (typeof dec.avg_inf_us === 'number' ? (" <span style='color:#94a3b8;'>(Route Avg: <b style='color:#c084fc;'>" + dec.avg_inf_us.toFixed(2) + " μs</b>)</span>") : "") + "</div>";
                            decHtml += "</div>";

                            if (dec.ports && dec.ports.length > 0) {
                                decHtml += "<table style='width:100%; border-collapse:collapse; font-size:11px; text-align:left; background:rgba(0,0,0,0.35); border-radius:6px; overflow:hidden;'>";
                                decHtml += "<thead><tr style='background:rgba(255,255,255,0.06); color:#94a3b8; border-bottom:1px solid rgba(255,255,255,0.12);'>";
                                decHtml += "<th style='padding:3px 5px; font-weight:600;'>Port</th>";
                                decHtml += "<th style='padding:3px 5px; font-weight:600;'>Neighbor</th>";
                                decHtml += "<th style='padding:3px 5px; font-weight:600; text-align:center;'>Link</th>";
                                decHtml += "<th style='padding:3px 5px; font-weight:600; text-align:right;'>Logit</th>";
                                decHtml += "<th style='padding:3px 5px; font-weight:600; text-align:right;'>Prob</th>";
                                decHtml += "<th style='padding:3px 5px; font-weight:600;'>Action Status</th>";
                                decHtml += "</tr></thead><tbody>";

                                for (var pI = 0; pI < dec.ports.length; pI++) {
                                    var pt = dec.ports[pI];
                                    var isSel = pt.is_selected;
                                    var isOpt = Boolean(pt.is_oracle || pt.is_optimal);
                                    var isLocal = Boolean(pt.is_local_dijkstra || pt.is_reactive);
                                    var isLoopTrigger = Boolean(info.is_loop_detector && isSel && (dIdx === decList.length - 1));
                                    var rowBg = isLoopTrigger ? "background:rgba(239,68,68,0.28); border-left:3px solid #ff1744;" : 
                                                (isSel ? "background:rgba(56,189,248,0.18); border-left:3px solid #38bdf8;" : 
                                                (isOpt && isLocal ? "background:rgba(250,204,21,0.08); border-left:3px solid #facc15;" :
                                                (isOpt ? "background:rgba(250,204,21,0.08); border-left:3px solid #facc15;" : 
                                                (isLocal ? "background:rgba(255,145,0,0.08); border-left:3px solid #ff9100;" : 
                                                "border-bottom:1px solid rgba(255,255,255,0.03);"))));
                                    var linkColor = (pt.status === 'UP') ? "#4ade80" : ((pt.status === 'DOWN') ? "#f87171" : "#64748b");
                                    var linkText = (pt.status === 'UP') ? "UP" : ((pt.status === 'DOWN') ? "DOWN" : "-");
                                    var nbrColor = isLoopTrigger ? "#fca5a5; font-weight:bold" : 
                                                  (isSel ? "#38bdf8; font-weight:bold" : 
                                                  (isOpt ? "#facc15; font-weight:bold" : 
                                                  (isLocal ? "#ff9100; font-weight:bold" : "#cbd5e1")));
                                    var actColor = isLoopTrigger ? "#ff1744; font-weight:bold" : 
                                                  (isSel ? "#38bdf8; font-weight:bold" : 
                                                  (isOpt ? "#facc15; font-weight:bold" : 
                                                  (isLocal ? "#ff9100; font-weight:bold" : 
                                                  (pt.is_table ? "#60a5fa" : ((pt.status === 'DOWN') ? "#f87171" : "#94a3b8")))));
                                    var actText = pt.action;
                                    if (actText.indexOf("[ORACLE CHOICE]") !== -1) {
                                        actText = actText.replace("[ORACLE CHOICE]", "<span style='color:#facc15; font-weight:bold;'>[ORACLE CHOICE]</span>");
                                    }
                                    if (actText.indexOf("[OPTIMAL CHOICE]") !== -1) {
                                        actText = actText.replace("[OPTIMAL CHOICE]", "<span style='color:#facc15; font-weight:bold;'>[ORACLE CHOICE]</span>");
                                    }
                                    if (actText.indexOf("[LOCAL DIJKSTRA CHOICE]") !== -1) {
                                        actText = actText.replace("[LOCAL DIJKSTRA CHOICE]", "<span style='color:#ff9100; font-weight:bold;'>[LOCAL DIJKSTRA CHOICE]</span>");
                                    }
                                    if (actText.indexOf("[REACTIVE CHOICE]") !== -1) {
                                        actText = actText.replace("[REACTIVE CHOICE]", "<span style='color:#ff9100; font-weight:bold;'>[LOCAL DIJKSTRA CHOICE]</span>");
                                    }
                                    if (actText.indexOf("[TABLE TARGET]") !== -1) {
                                        actText = actText.replace("[TABLE TARGET]", "<span style='color:#60a5fa; font-weight:bold;'>[TABLE TARGET]</span>");
                                    }
                                    if (isLoopTrigger) {
                                        actText += " <span style='background:#ef4444; color:#ffffff; border-radius:3px; padding:1px 4px; font-size:9.5px; font-weight:bold; margin-left:3px;'>LOOP TRIGGER</span>";
                                    }

                                    decHtml += "<tr style='" + rowBg + "'>";
                                    decHtml += "<td style='padding:2px 5px; color:#e2e8f0; font-family:monospace;'>Port " + pt.port + "</td>";
                                    decHtml += "<td style='padding:2px 5px; color:" + nbrColor + ";'>" + pt.neighbor + "</td>";
                                    decHtml += "<td style='padding:2px 5px; text-align:center; color:" + linkColor + "; font-weight:bold; font-size:10px;'>" + linkText + "</td>";
                                    decHtml += "<td style='padding:2px 5px; text-align:right; color:#94a3b8; font-family:monospace;'>" + pt.raw_logit + "</td>";
                                    decHtml += "<td style='padding:2px 5px; text-align:right; color:" + (isSel ? "#4ade80; font-weight:bold" : "#e2e8f0") + "; font-family:monospace;'>" + pt.prob + "</td>";
                                    decHtml += "<td style='padding:2px 5px; color:" + actColor + "; font-size:10px;'>" + actText + "</td>";
                                    decHtml += "</tr>";
                                }
                                decHtml += "</tbody></table>";
                            }
                            decHtml += "</div>";
                        }
                    }
                }

                if (hasHopDecision || info.loop_info) {
                    hud.style.minWidth = "420px";
                    hud.style.maxWidth = "540px";
                    hud.style.maxHeight = "85vh";
                    hud.style.overflowY = "auto";
                } else {
                    hud.style.minWidth = "240px";
                    hud.style.maxWidth = "320px";
                    hud.style.maxHeight = "";
                    hud.style.overflowY = "";
                }

                hud.style.display = "block";
                hud.style.pointerEvents = isClicked ? "auto" : "none";
                hud.innerHTML = closeBtn +
                                "<div style='color:#38bdf8; font-weight:bold; font-size:14px; border-bottom:1px solid rgba(255,255,255,0.12); padding-bottom:5px; margin-bottom:6px; " + titlePad + "'>" + typeIcon + " " + nodeId + statusBadge + "</div>" +
                                loopBanner +
                                "<div><span style='color:#94a3b8;'>Type:</span> <span style='color:#facc15; font-weight:bold;'>" + (info.type || 'Node') + planeStr + "</span></div>" +
                                "<div><span style='color:#94a3b8;'>Position:</span> <span style='color:#e2e8f0;'>" + (info.lat_lon || 'N/A') + "</span></div>" +
                                "<div><span style='color:#94a3b8;'>Connected Links:</span> <span style='color:#4ade80; font-weight:bold;'>" + links.length + " links</span></div>" +
                                decHtml +
                                (isClicked ? "<div style='margin-top:8px; font-size:11px; color:#94a3b8; font-style:italic;'>Press &times; to close highlight view</div>" : "<div style='margin-top:8px; font-size:11px; color:#64748b; font-style:italic;'>Click node to inspect & lock view</div>");

                if (isClicked) {
                    var btn = document.getElementById("hud-close-btn");
                    if (btn) {
                        btn.onmousedown = function(e) { if (e) e.stopPropagation(); };
                        btn.onclick = function(e) {
                            if (e) {
                                e.stopPropagation();
                                e.preventDefault();
                            }
                            closeHighlight();
                        };
                    }
                }
            }

            function elevateCoords(p, offsetMeters) {
                if (!p || p.length < 3) return p;
                var r = Math.sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
                if (r === 0) return p;
                var s = (r + offsetMeters) / r;
                return [p[0] * s, p[1] * s, p[2] * s];
            }

            function applyLinkHighlight(nodeId) {
                var hx = [null], hy = [null], hz = [null];
                var nodeAdjacency = getActiveAdjacency();
                if (nodeId && nodeAdjacency[nodeId]) {
                    var links = nodeAdjacency[nodeId];
                    if (links.length > 0) {
                        hx = []; hy = []; hz = [];
                        var radialOffset = 35000.0; // 35 km outward radial elevation to cleanly overlay active routes and 3D arrowheads
                        for (var i = 0; i < links.length; i++) {
                            var p1 = elevateCoords(links[i][0], radialOffset);
                            var p2 = elevateCoords(links[i][1], radialOffset);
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

                    if (window.Plotly && typeof Plotly.restyle === "function") {
                        Plotly.restyle(gd, { x: [hx], y: [hy], z: [hz] }, [highlightTraceIdx]).catch(function(){});
                    } else if (window.Plotly && typeof Plotly.react === "function") {
                        Plotly.react(gd, gd.data, gd.layout).catch(function(){});
                    }
                }
            }

            // 1. Hover: Show HUD info when no node is selected; if a node is selected, keep selection locked
            gd.on('plotly_hover', function(data) {
                if (selectedNodeId) return; // Keep locked on selected node
                if (!data || !data.points || data.points.length === 0) return;
                var nodeId = extractNodeId(data.points[0]);
                var nodeInfo = getActiveNodeInfo();
                if (nodeId && nodeInfo[nodeId]) {
                    renderHud(nodeId, false);
                }
            });

            gd.on('plotly_unhover', function(data) {
                if (selectedNodeId) return; // Keep locked on selected node
                hud.style.display = "none";
                hud.style.pointerEvents = "none";
            });

            // 2. Click: Set selection on click (only closed by pressing the 'x' button in the HUD)
            gd.on('plotly_click', function(data) {
                if (!data || !data.points || data.points.length === 0) return;
                var clickedNodeId = extractNodeId(data.points[0]);
                var nodeInfo = getActiveNodeInfo();
                if (!clickedNodeId || !nodeInfo[clickedNodeId]) return;

                var now = Date.now();
                if (clickedNodeId === lastClickedNodeId && (now - lastClickTime) < 500) {
                    return; // Ignore rapid double-fire from mouseup event
                }
                lastClickTime = now;
                lastClickedNodeId = clickedNodeId;

                // Always select the clicked node (do not toggle off by clicking again)
                selectedNodeId = clickedNodeId;

                renderHud(selectedNodeId, true);

                setTimeout(function() {
                    applyLinkHighlight(selectedNodeId);
                }, 0);
            });

            // 3. Slider Change: When scrubbing through snapshots, update highlight and HUD for the newly active frame
            gd.on('plotly_sliderchange', function(e) {
                if (selectedNodeId) {
                    renderHud(selectedNodeId, true);
                    applyLinkHighlight(selectedNodeId);
                }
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
    """.replace("__NODE_ADJACENCY__", adj_json).replace("__NODE_INFO__", info_json).replace("__FRAMES_ADJACENCY__", frames_adj_json).replace("__FRAMES_INFO__", frames_info_json)

    if "</body>" in html_content:
        return html_content.replace("</body>", js_code + "\n</body>")
    else:
        return html_content + js_code

def export_visualization_html(fig: go.Figure, output_path: str, G: nx.Graph = None, frames: list = None, pbar=None):
    """
    Exports the Plotly figure to a standalone HTML file with interactive node hover link highlighting.
    """
    if G is None and not frames:
        G = getattr(fig, '_network_graph', None)

    if G is not None or (frames and len(frames) > 0):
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

    if pbar is not None:
        pbar.set_postfix_str("Compiling 3D HTML")
    html_content = fig.to_html(
        include_plotlyjs='cdn',
        full_html=True,
        config={'responsive': True}
    )
    if pbar is not None:
        pbar.update(1)

    if G is not None or (frames and len(frames) > 0):
        if pbar is not None:
            pbar.set_postfix_str("Injecting telemetry & HUD")
        html_content = inject_hover_highlight_script(html_content, G=G, frames=frames)
    if pbar is not None:
        pbar.update(1)

    if pbar is not None:
        pbar.set_postfix_str("Saving to disk")
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    if pbar is not None:
        pbar.update(1)
        pbar.set_postfix_str("Done")


def build_3d_arrowheads(positions, indices, color='#00ffcc', name_prefix='Active Route', idx_to_id=None, pos_frac=0.65):
    """
    Builds solid 3D pyramid arrowheads along a 3D path segment sequence.
    Can accept:
      - positions: array of 3D vectors or dict of int->3D vector, indices: list of index ints, idx_to_id: dict of int->name
      OR
      - G: nx.Graph, path: list of str
    """
    if isinstance(positions, nx.Graph):
        G = positions
        path = indices
        if not path or len(path) < 2:
            return None
        pos_list = [G.nodes[n]['pos'] for n in path]
        indices = list(range(len(path)))
        positions = np.array(pos_list)
        idx_to_id = {i: n for i, n in enumerate(path)}

    if positions is None or indices is None or len(indices) < 2:
        return None

    mesh_x, mesh_y, mesh_z = [], [], []
    mesh_i, mesh_j, mesh_k = [], [], []
    hover_texts = []
    vert_count = 0

    for hop_idx in range(len(indices) - 1):
        u_n, v_n = indices[hop_idx], indices[hop_idx + 1]
        p1, p2 = np.array(positions[u_n]), np.array(positions[v_n])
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

        # Solid 3D pyramid arrowhead (compact size, just slightly wider than the path lines)
        tip = p1 + pos_frac * vec
        w_len = 35000.0    # length: 35 km (down from 120 km)
        w_width = 12000.0  # width: 12 km (down from 50 km)
        if w_len > 0.25 * L:
            w_len = 0.25 * L
            w_width = 0.08 * L
        base = tip - w_len * e1

        v0 = tip
        v1 = base + w_width * e2
        v2 = base - w_width * e2
        v3 = base + 0.5 * w_width * e3

        # Add 4 vertices for this 3D pyramid
        mesh_x.extend([v0[0], v1[0], v2[0], v3[0]])
        mesh_y.extend([v0[1], v1[1], v2[1], v3[1]])
        mesh_z.extend([v0[2], v1[2], v2[2], v3[2]])

        # 4 Triangular faces forming solid 3D pyramid
        mesh_i.extend([vert_count,     vert_count,     vert_count,     vert_count + 1])
        mesh_j.extend([vert_count + 1, vert_count + 2, vert_count + 3, vert_count + 3])
        mesh_k.extend([vert_count + 2, vert_count + 3, vert_count + 1, vert_count + 2])

        u_lbl = idx_to_id.get(u_n, str(u_n)) if idx_to_id else str(u_n)
        v_lbl = idx_to_id.get(v_n, str(v_n)) if idx_to_id else str(v_n)
        lbl = f"{name_prefix} Direction: Hop {hop_idx} ({u_lbl}) → Hop {hop_idx+1} ({v_lbl})"
        hover_texts.extend([lbl, lbl, lbl, lbl])

        vert_count += 4

    if not mesh_x:
        return None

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


def format_path_metrics_desc(node_positions, visited_indices, opt_indices=None, is_delivered=None, loop_info=None, avg_inf_us=None, reactive_indices=None):
    """
    Computes hops, length (km), and latency (ms) for active, Global Oracle, and Local Reactive paths,
    as well as distance stretch, hop stretch, and average inference speed. Returns a formatted HTML string.
    """
    if hasattr(node_positions, 'cpu'):
        node_positions = node_positions.cpu().numpy()
    elif hasattr(node_positions, 'numpy'):
        node_positions = node_positions.numpy()

    has_vis = bool(visited_indices and len(visited_indices) > 1)
    has_opt = bool(opt_indices and len(opt_indices) > 1)
    has_react = bool(reactive_indices and len(reactive_indices) > 1)

    inf_str = ""
    if avg_inf_us is not None:
        inf_str = f" | Avg Inf: <b>{avg_inf_us:.2f} μs</b>" if avg_inf_us > 0 else " | Avg Inf: <b>0.00 μs</b>"

    def _get_path_dist_m(path):
        d = 0.0
        for u, v in zip(path[:-1], path[1:]):
            p_u = node_positions[u]
            p_v = node_positions[v]
            d += float(np.linalg.norm(p_u - p_v))
        return d

    if loop_info:
        det_name = loop_info.get('detected_at_id', f"node_{loop_info.get('detected_at_idx')}")
        tgt_name = loop_info.get('target_id', f"node_{loop_info.get('target_idx')}")
        h_count = loop_info.get('hop_count', (len(visited_indices) - 1) if has_vis else '')
        prior = loop_info.get('prior_hops', [])
        prior_str = f" (prior: {', '.join(f'H{p}' for p in prior)})" if prior else ""
        loop_str = f"<b style='color:#ff1744;'>🔄 Loop at Hop {h_count}: {det_name} → {tgt_name}{prior_str}</b>"
        extra = ""
        if has_opt:
            opt_hops = len(opt_indices) - 1
            opt_dist_km = _get_path_dist_m(opt_indices) / 1000.0
            extra += f" | Oracle: <b>{opt_hops}h ({opt_dist_km:.1f} km)</b>"
        if has_react:
            react_hops = len(reactive_indices) - 1
            react_dist_km = _get_path_dist_m(reactive_indices) / 1000.0
            extra += f" | Reactive: <b>{react_hops}h ({react_dist_km:.1f} km)</b>"
        return f"{loop_str}{extra}{inf_str}"

    if not has_vis:
        extra = ""
        if has_opt:
            opt_hops = len(opt_indices) - 1
            opt_dist_km = _get_path_dist_m(opt_indices) / 1000.0
            extra += f" | Oracle: <b>{opt_hops}h ({opt_dist_km:.1f} km)</b>"
        if has_react:
            react_hops = len(reactive_indices) - 1
            react_dist_km = _get_path_dist_m(reactive_indices) / 1000.0
            extra += f" | Reactive: <b>{react_hops}h ({react_dist_km:.1f} km)</b>"
        return f"<b style='color:#ff5252;'>Active: Disconnected</b>{extra}{inf_str}"

    sim_hops = len(visited_indices) - 1
    sim_dist_m = _get_path_dist_m(visited_indices)
    sim_dist_km = sim_dist_m / 1000.0
    sim_lat_ms = (sim_dist_m / 299792458.0) * 1000.0

    target_idx = opt_indices[-1] if has_opt else (reactive_indices[-1] if has_react else visited_indices[-1])
    if is_delivered is None:
        is_delivered = (visited_indices[-1] == target_idx)

    status_prefix = f"Active: <b>{sim_hops} hops ({sim_dist_km:.1f} km, {sim_lat_ms:.2f} ms)</b>" if is_delivered else f"<b style='color:#ff5252;'>Active: Undelivered ({sim_hops} hops, {sim_dist_km:.1f} km)</b>"

    comparisons = []
    if has_opt:
        opt_hops = len(opt_indices) - 1
        opt_dist_m = _get_path_dist_m(opt_indices)
        opt_dist_km = opt_dist_m / 1000.0
        comparisons.append(f"Oracle: <b>{opt_hops}h ({opt_dist_km:.1f} km)</b>")
        if is_delivered and opt_dist_m > 0:
            dist_stretch = sim_dist_m / opt_dist_m
            comparisons.append(f"Str vs Oracle: <b>{dist_stretch:.2f}x</b>")

    if has_react:
        react_hops = len(reactive_indices) - 1
        react_dist_m = _get_path_dist_m(reactive_indices)
        react_dist_km = react_dist_m / 1000.0
        comparisons.append(f"Reactive: <b>{react_hops}h ({react_dist_km:.1f} km)</b>")
        if is_delivered and react_dist_m > 0:
            react_stretch = sim_dist_m / react_dist_m
            comparisons.append(f"Str vs React: <b>{react_stretch:.2f}x</b>")

    comp_str = (" | " + " | ".join(comparisons)) if comparisons else ""
    return f"{status_prefix}{comp_str}{inf_str}"


def export_route_html(
    snap_data=None,
    visited_indices=None,
    opt_indices=None,
    idx_to_id=None,
    output_path="interactive_route.html",
    model_name=None,
    dataset_name=None,
    snap_idx=0,
    failed_edges=None,
    routing_mode=None,
    model_used_nodes=None,
    *,
    G: nx.Graph = None,
    route_path: list[str] = None,
    opt_path: list[str] = None,
    reactive_path: list[str] = None,
    reactive_indices: list[int] = None,
    title: str = None,
    sim_results: dict[float, tuple[nx.Graph, list[dict]]] = None,
    highlight_pair: tuple[str, str] = None,
    frames: list[dict] = None,
    hop_decisions: dict = None,
    loop_info: dict = None,
    show_progress: bool = True,
    avg_inf_us: float = None
):
    """
    Exports interactive Plotly 3D HTML visualization comparing simulated / active path
    vs optional optimal path with textured Earth, 3D mesh nodes, HUD, and click link highlighting.
    Supports both PyG snapshot data (interactive_simulator.py) and NetworkX Graph (demo.py).
    """
    import os
    import numpy as np
    import networkx as nx
    import plotly.graph_objects as go

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # 1. Earth sphere & texture
    try:
        x_e, y_e, z_e, texture, colorscale = generate_earth_sphere(width=1024, height=512)
    except Exception as e:
        print(f"Warning: Could not load 3D Earth texture ({e}). Using default sphere.")
        x_e, y_e, z_e, texture, colorscale = None, None, None, None, None

    # 2. Build normalized frames_list
    frames_list = []
    base_title = title

    if sim_results is not None:
        sorted_t = sorted(sim_results.keys())
        if not base_title:
            if highlight_pair:
                base_title = f"Satellite Network Simulation: {highlight_pair[0]} ↔ {highlight_pair[1]}"
            else:
                base_title = "Satellite Network Simulation"

        for t in sorted_t:
            G_t, paths_t = sim_results[t]
            node_ids = list(G_t.nodes())
            f_idx_to_id = {i: nid for i, nid in enumerate(node_ids)}
            f_id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
            node_positions = np.array([G_t.nodes[n]['pos'] for n in node_ids], dtype=float)
            is_gs = np.array([G_t.nodes[n].get('type') == 'ground_station' for n in node_ids], dtype=bool)
            edges = [[f_id_to_idx[u], f_id_to_idx[v]] for u, v in G_t.edges() if u in f_id_to_idx and v in f_id_to_idx]

            f_failed = set()
            for u, v, d in G_t.edges(data=True):
                if d.get('failed', False) and u in f_id_to_idx and v in f_id_to_idx:
                    f_failed.add(frozenset({f_id_to_idx[u], f_id_to_idx[v]}))

            cur_p = None
            p_desc = "All Disconnected"
            if highlight_pair:
                src_gs, dst_gs = highlight_pair
                for p in paths_t:
                    if (p['src'] == src_gs and p['dst'] == dst_gs) or (p['src'] == dst_gs and p['dst'] == src_gs):
                        if p['path'] is not None:
                            cur_p = p['path']
                            dist_km = p.get('distance_km', p.get('distance_m', 0.0) / 1000.0)
                            p_desc = f"Route: <b>{p['hops']} hops, {dist_km:.1f} km, {p['latency_ms']:.2f} ms</b>"
                        else:
                            p_desc = f"<b style='color:#ff5252;'>Disconnected</b>"
                        break
            else:
                cur_p = None
                p_desc = f"Constellation Network Topology (<b>{len(node_ids)} nodes, {len(edges)} active links</b>)"

            vis = [f_id_to_idx[n] for n in cur_p if n in f_id_to_idx] if cur_p else []
            frames_list.append({
                'node_positions': node_positions,
                'idx_to_id': f_idx_to_id,
                'is_gs': is_gs,
                'edges': edges,
                'failed_idx_pairs': f_failed,
                'visited_indices': vis,
                'opt_indices': [],
                'model_used_nodes': set(),
                'topo_graph': G_t,
                'label': f"{t:.0f}s",
                'desc': p_desc,
                'slider_prefix': "Timestep: "
            })

    elif frames is not None:
        if not base_title:
            src_str = "Source"
            dst_str = "Destination"
            if frames and frames[0].get('idx_to_id'):
                f_map = frames[0]['idx_to_id']
                if frames[0].get('visited_indices'):
                    src_str = f_map.get(frames[0]['visited_indices'][0], "Source")
                if frames[0].get('opt_indices') and len(frames[0]['opt_indices']) > 0:
                    dst_str = f_map.get(frames[0]['opt_indices'][-1], "Destination")
                elif frames[0].get('visited_indices'):
                    dst_str = f_map.get(frames[0]['visited_indices'][-1], "Destination")
            dataset_sub = f"Dataset: <b>{dataset_name}</b> | " if dataset_name else ""
            model_sub = f"Model: <b>{model_name}</b> | " if model_name else ""
            mode_sub = f"Routing Mode: <b>{routing_mode}</b>" if routing_mode else ""
            base_title = f"Satellite Network Route: {src_str} → {dst_str}<br><span style='font-size: 13px; color: #cbd5e1; font-weight: normal;'>{dataset_sub}{model_sub}{mode_sub}</span>"

        for f in frames:
            s_data = f.get('snap_data')
            f_idx_to_id = f.get('idx_to_id')
            if s_data is not None:
                node_positions = (s_data.x[:, :3] * 7e6).numpy() if hasattr(s_data.x, 'numpy') else np.array(s_data.x[:, :3] * 7e6)
                if s_data.x.size(1) > 3:
                    is_gs = (s_data.x[:, 3] == 0.0).numpy() if hasattr(s_data.x, 'numpy') else np.array(s_data.x[:, 3] == 0.0)
                else:
                    is_gs = np.array([f_idx_to_id[i].startswith("gs_") for i in range(len(s_data.x))])
                id_to_idx = {nid: i for i, nid in f_idx_to_id.items()}
                f_failed = set()
                for item in f.get('failed_edges', []):
                    if isinstance(item, (set, frozenset, list, tuple)) and len(item) == 2:
                        u, v = list(item)
                        u_i = id_to_idx.get(u, u) if isinstance(u, str) else u
                        v_i = id_to_idx.get(v, v) if isinstance(v, str) else v
                        if isinstance(u_i, int) and isinstance(v_i, int):
                            f_failed.add(frozenset({u_i, v_i}))
                edges = s_data.edge_index.t().tolist() if hasattr(s_data, 'edge_index') else []
                topo_graph = nx.Graph()
                for idx, pos in enumerate(node_positions):
                    nid = f_idx_to_id[idx]
                    if not is_gs[idx]:
                        parts = nid.split("_")
                        plane = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None
                        sat_idx = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None
                        topo_graph.add_node(nid, type="satellite", pos=pos, plane=plane, sat_idx=sat_idx)
                    else:
                        topo_graph.add_node(nid, type="ground_station", pos=pos)
                for u_n, v_n in edges:
                    if frozenset({u_n, v_n}) not in f_failed:
                        topo_graph.add_edge(f_idx_to_id[u_n], f_idx_to_id[v_n])
            else:
                node_positions = f['node_positions']
                is_gs = f['is_gs']
                edges = f['edges']
                f_failed = f.get('failed_idx_pairs', set())
                topo_graph = f.get('topo_graph')

            s_idx = f.get('snap_idx', 0)
            vis = f.get('visited_indices', [])
            opt_p = f.get('opt_indices', [])
            react_i = f.get('reactive_indices', [])
            
            p_desc = f.get('desc', "")
            if not p_desc:
                p_desc = format_path_metrics_desc(node_positions, vis, opt_p, loop_info=f.get('loop_info'), avg_inf_us=f.get('avg_inf_us', avg_inf_us), reactive_indices=react_i)

            frames_list.append({
                'node_positions': node_positions,
                'idx_to_id': f_idx_to_id,
                'is_gs': is_gs,
                'edges': edges,
                'failed_idx_pairs': f_failed,
                'visited_indices': vis,
                'opt_indices': opt_p,
                'reactive_indices': react_i,
                'model_used_nodes': f.get('model_used_nodes', set()),
                'topo_graph': topo_graph,
                'label': f.get('label', f"Snapshot {s_idx}"),
                'desc': p_desc,
                'slider_prefix': "Snapshot: ",
                'snap_idx': s_idx,
                'hop_decisions': f.get('hop_decisions', {}),
                'loop_info': f.get('loop_info')
            })
    else:
        # Single snapshot
        if G is not None:
            topo_graph = G
            node_ids = list(G.nodes())
            idx_to_id = {i: nid for i, nid in enumerate(node_ids)}
            id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
            node_positions = np.array([G.nodes[n]['pos'] for n in node_ids], dtype=float)
            is_gs = np.array([G.nodes[n].get('type') == 'ground_station' for n in node_ids], dtype=bool)
            edges = [[id_to_idx[u], id_to_idx[v]] for u, v in G.edges() if u in id_to_idx and v in id_to_idx]
            failed_idx_pairs = set()
            if failed_edges:
                for item in failed_edges:
                    if isinstance(item, (set, frozenset, list, tuple)) and len(item) == 2:
                        u, v = list(item)
                        if u in id_to_idx and v in id_to_idx:
                            failed_idx_pairs.add(frozenset({id_to_idx[u], id_to_idx[v]}))
            for u, v, d in G.edges(data=True):
                if d.get('failed', False) and u in id_to_idx and v in id_to_idx:
                    failed_idx_pairs.add(frozenset({id_to_idx[u], id_to_idx[v]}))
            vis = [id_to_idx[n] for n in route_path if n in id_to_idx] if route_path else (visited_indices or [])
            opt_i = [id_to_idx[n] for n in opt_path if n in id_to_idx] if opt_path else (opt_indices or [])
            react_i = [id_to_idx[n] for n in reactive_path if n in id_to_idx] if reactive_path else (reactive_indices or [])
        else:
            node_positions = (snap_data.x[:, :3] * 7e6).numpy() if hasattr(snap_data.x, 'numpy') else np.array(snap_data.x[:, :3] * 7e6)
            if snap_data.x.size(1) > 3:
                is_gs = (snap_data.x[:, 3] == 0.0).numpy() if hasattr(snap_data.x, 'numpy') else np.array(snap_data.x[:, 3] == 0.0)
            else:
                is_gs = np.array([idx_to_id[i].startswith("gs_") for i in range(len(snap_data.x))])
            id_to_idx = {nid: i for i, nid in idx_to_id.items()}
            failed_idx_pairs = set()
            if failed_edges is None:
                failed_edges = getattr(snap_data, 'failed_edges', [])
            if failed_edges:
                for item in failed_edges:
                    if isinstance(item, (set, frozenset, list, tuple)) and len(item) == 2:
                        u, v = list(item)
                        u_idx = id_to_idx.get(u, u) if isinstance(u, str) else u
                        v_idx = id_to_idx.get(v, v) if isinstance(v, str) else v
                        if isinstance(u_idx, int) and isinstance(v_idx, int):
                            failed_idx_pairs.add(frozenset({u_idx, v_idx}))
            edges = snap_data.edge_index.t().tolist() if hasattr(snap_data, 'edge_index') else []
            topo_graph = nx.Graph()
            for idx, pos in enumerate(node_positions):
                nid = idx_to_id[idx]
                if not is_gs[idx]:
                    parts = nid.split("_")
                    plane = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None
                    sat_idx = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None
                    topo_graph.add_node(nid, type="satellite", pos=pos, plane=plane, sat_idx=sat_idx)
                else:
                    topo_graph.add_node(nid, type="ground_station", pos=pos)
            for u_n, v_n in edges:
                if frozenset({u_n, v_n}) not in failed_idx_pairs:
                    topo_graph.add_edge(idx_to_id[u_n], idx_to_id[v_n])
            vis = visited_indices or []
            opt_i = opt_indices or []
            react_i = reactive_indices or []

        src_name = idx_to_id[vis[0]] if vis else "Source"
        dst_name = idx_to_id[opt_i[-1]] if (opt_i and len(opt_i) > 0) else (idx_to_id[vis[-1]] if vis else "Destination")
        if base_title is None:
            dataset_sub = f"Dataset: <b>{dataset_name}</b> | " if dataset_name else ""
            model_sub = f"Model: <b>{model_name}</b> | " if model_name else ""
            mode_sub = f"Routing Mode: <b>{routing_mode}</b> | " if routing_mode else ""
            base_title = f"Satellite Network Route Visualization: {src_name} → {dst_name}<br><span style='font-size: 13px; color: #cbd5e1; font-weight: normal;'>{dataset_sub}{model_sub}{mode_sub}Snapshot Index: <b>{snap_idx}</b></span>"

        p_desc = format_path_metrics_desc(node_positions, vis, opt_i, loop_info=loop_info, avg_inf_us=avg_inf_us, reactive_indices=react_i)

        frames_list.append({
            'node_positions': node_positions,
            'idx_to_id': idx_to_id,
            'is_gs': is_gs,
            'edges': edges,
            'failed_idx_pairs': failed_idx_pairs,
            'visited_indices': vis,
            'opt_indices': opt_i,
            'reactive_indices': react_i,
            'model_used_nodes': model_used_nodes or set(),
            'topo_graph': topo_graph,
            'label': f"Snapshot {snap_idx}",
            'desc': p_desc,
            'slider_prefix': "Snapshot: ",
            'hop_decisions': hop_decisions or {},
            'loop_info': loop_info
        })

    traces = []

    # Static Trace 0: Earth 3D Surface
    if x_e is not None and texture is not None:
        traces.append(go.Surface(
            x=x_e, y=y_e, z=z_e,
            surfacecolor=texture,
            colorscale=colorscale,
            showscale=False,
            opacity=1.0,
            name='Earth',
            hoverinfo='skip',
            lighting=dict(ambient=0.6, diffuse=0.8, roughness=0.9, specular=0.2)
        ))
    else:
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        r_earth = 6371000.0
        x_earth = r_earth * np.outer(np.cos(u), np.sin(v))
        y_earth = r_earth * np.outer(np.sin(u), np.sin(v))
        z_earth = r_earth * np.outer(np.ones(np.size(u)), np.cos(v))
        traces.append(go.Surface(
            x=x_earth, y=y_earth, z=z_earth,
            colorscale=[[0, '#0d1b2a'], [0.5, '#1b263b'], [1.0, '#415a77']],
            showscale=False, hoverinfo='none', opacity=0.85
        ))

    # Static Trace 1: Ground Stations (Orange 3D Mesh spheres)
    f0 = frames_list[0]
    gs_positions = f0['node_positions'][f0['is_gs']]
    gs_node_ids = [f0['idx_to_id'][i] for i in range(len(f0['node_positions'])) if f0['is_gs'][i]]
    if len(gs_positions) > 0:
        res = generate_3d_spheres(gs_positions, radius=75000.0, is_satellite=False)
        gx, gy, gz, gi, gj, gk = res[0], res[1], res[2], res[3], res[4], res[5]
        num_verts = res[6]
        gs_text_repeated = []
        gs_customdata_repeated = []
        for txt in gs_node_ids:
            gs_text_repeated.extend([f"Ground Station: {txt}"] * num_verts)
            gs_customdata_repeated.extend([[txt]] * num_verts)
        traces.append(go.Mesh3d(
            x=gx, y=gy, z=gz, i=gi, j=gj, k=gk,
            color='#ff7043', opacity=0.95, flatshading=True,
            text=gs_text_repeated, customdata=gs_customdata_repeated,
            hoverinfo='text',
            name='Ground Stations',
            legendgroup='ground_stations',
            showlegend=False
        ))
    else:
        traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], showlegend=False, legendgroup='ground_stations'))

    # Active index resolution for initial legend display
    num_frames = len(frames_list)
    active_idx = 0
    if snap_idx is not None and num_frames > 1:
        matching_indices = [i for i, fr in enumerate(frames_list) if fr.get('snap_idx') == snap_idx]
        if matching_indices:
            active_idx = matching_indices[0]
        elif 0 <= snap_idx < num_frames:
            active_idx = snap_idx

    f_init = frames_list[active_idx]
    has_gs = len(gs_positions) > 0
    has_sats = any(not f_init['is_gs'][i] and i not in f_init['model_used_nodes'] for i in range(len(f_init['node_positions'])))
    has_model_sats = any(not f_init['is_gs'][i] and i in f_init['model_used_nodes'] for i in range(len(f_init['node_positions'])))

    # Static Trace 2: Ground Stations Legend Marker (Circle)
    traces.append(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(size=8, color='#ff7043', symbol='circle'),
        name='Ground Stations',
        legendgroup='ground_stations',
        showlegend=has_gs
    ))

    # Static Trace 3: Satellites Legend Marker (Circle)
    traces.append(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(size=8, color='#64b5f6', symbol='circle'),
        name='Satellites',
        legendgroup='satellites',
        showlegend=has_sats
    ))

    # Static Trace 4: Satellites (Model Forwarded) Legend Marker (Circle)
    traces.append(go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(size=8, color='#00ff66', symbol='circle'),
        name='Satellites (Model Forwarded)',
        legendgroup='model_satellites',
        showlegend=has_model_sats
    ))

    # Dynamic Traces: Exactly 10 traces per frame
    pbar = None
    if show_progress and len(frames_list) > 1:
        try:
            from tqdm import tqdm
            pbar = tqdm(total=num_frames + 4, desc="Generating 3D Visualization", unit="step")
        except ImportError:
            pbar = None

    for k, f in enumerate(frames_list):
        if pbar is not None:
            pbar.set_postfix_str(f"Frame {k+1}/{num_frames}")
        is_cur = (k == active_idx)
        pos = f['node_positions']
        f_idx_to_id = f['idx_to_id']
        f_is_gs = f['is_gs']
        f_edges = f['edges']
        f_failed = f['failed_idx_pairs']
        f_vis = f['visited_indices']
        f_opt = f['opt_indices']
        f_model_nodes = f['model_used_nodes']

        # D1. Active Links (Clean subtle blue)
        edge_x, edge_y, edge_z = [], [], []
        for u_n, v_n in f_edges:
            if frozenset({u_n, v_n}) not in f_failed:
                p1, p2 = pos[u_n], pos[v_n]
                edge_x.extend([p1[0], p2[0], None])
                edge_y.extend([p1[1], p2[1], None])
                edge_z.extend([p1[2], p2[2], None])
        traces.append(go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z,
            mode='lines',
            line=dict(color='rgba(135, 206, 250, 0.25)', width=1),
            name='Active Links',
            legendgroup='active_links',
            showlegend=(k == active_idx),
            hoverinfo='none',
            visible=is_cur
        ))

        # D2. Failed Links (Red dashes)
        if f_failed:
            fx, fy, fz, f_hover = [], [], [], []
            num_dashes = 25
            for pair in f_failed:
                u_n, v_n = list(pair)
                if 0 <= u_n < len(pos) and 0 <= v_n < len(pos):
                    p1, p2 = pos[u_n], pos[v_n]
                    lbl = f"BROKEN LINK: {f_idx_to_id[u_n]} <-> {f_idx_to_id[v_n]}"
                    for step_d in range(num_dashes):
                        t0 = step_d / num_dashes
                        t1 = (step_d + 0.55) / num_dashes
                        sub1 = p1 + t0 * (p2 - p1)
                        sub2 = p1 + t1 * (p2 - p1)
                        fx.extend([sub1[0], sub2[0], None])
                        fy.extend([sub1[1], sub2[1], None])
                        fz.extend([sub1[2], sub2[2], None])
                        f_hover.extend([lbl, lbl, None])
            traces.append(go.Scatter3d(
                x=fx, y=fy, z=fz,
                mode='lines',
                line=dict(color='#ff1744', width=4),
                name='Failed Links',
                legendgroup='failed_links',
                showlegend=(k == active_idx),
                hovertext=f_hover,
                hoverinfo='text',
                visible=is_cur
            ))
        else:
            traces.append(go.Scatter3d(x=[], y=[], z=[], mode='lines', name='Failed Links', legendgroup='failed_links', showlegend=False, visible=is_cur))

        # D3. Standard Satellites (Blue 3D Mesh spheres)
        std_sat_idx = [i for i in range(len(pos)) if not f_is_gs[i] and i not in f_model_nodes]
        if std_sat_idx:
            sat_p = pos[std_sat_idx]
            sat_ids = [f_idx_to_id[i] for i in std_sat_idx]
            res = generate_3d_spheres(sat_p, radius=55000.0, is_satellite=True)
            sx, sy, sz, si, sj, sk = res[0], res[1], res[2], res[3], res[4], res[5]
            num_verts = res[6]
            sat_txt_rep, sat_cust_rep = [], []
            for txt in sat_ids:
                sat_txt_rep.extend([f"Satellite: {txt}"] * num_verts)
                sat_cust_rep.extend([[txt]] * num_verts)
            traces.append(go.Mesh3d(
                x=sx, y=sy, z=sz, i=si, j=sj, k=sk,
                color='#64b5f6', opacity=0.95, flatshading=True,
                text=sat_txt_rep, customdata=sat_cust_rep,
                hoverinfo='text',
                name='Satellites',
                legendgroup='satellites',
                showlegend=False,
                visible=is_cur
            ))
        else:
            traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False, legendgroup='satellites'))

        # D4. Model Forwarded Satellites (Green 3D Mesh spheres)
        model_sat_idx = [i for i in range(len(pos)) if not f_is_gs[i] and i in f_model_nodes]
        if model_sat_idx:
            m_pos = pos[model_sat_idx]
            m_ids = [f_idx_to_id[i] for i in model_sat_idx]
            res = generate_3d_spheres(m_pos, radius=55000.0, is_satellite=True)
            mx, my, mz, mi, mj, mk = res[0], res[1], res[2], res[3], res[4], res[5]
            num_verts = res[6]
            m_txt_rep, m_cust_rep = [], []
            for txt in m_ids:
                m_txt_rep.extend([f"Satellite (Model Forwarded): {txt}"] * num_verts)
                m_cust_rep.extend([[txt]] * num_verts)
            traces.append(go.Mesh3d(
                x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
                color='#00ff66', opacity=0.95, flatshading=True,
                text=m_txt_rep, customdata=m_cust_rep,
                hoverinfo='text',
                name='Satellites (Model Forwarded)',
                legendgroup='model_satellites',
                showlegend=False,
                visible=is_cur
            ))
        else:
            traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False, legendgroup='model_satellites'))

        # Helper to compute lateral multi-lane track offsets for co-located paths
        def compute_track_positions(indices_list, lateral_offset_m=0.0, altitude_offset_m=0.0):
            if not indices_list:
                return []
            pts = [np.array(pos[idx], dtype=float) for idx in indices_list]
            if len(pts) == 1:
                p = pts[0]
                norm_p = float(np.linalg.norm(p))
                r = (p / norm_p) if norm_p > 1e-6 else np.array([0.0, 0.0, 1.0])
                return [p + altitude_offset_m * r]

            lat_vecs = []
            for i in range(len(pts) - 1):
                p1, p2 = pts[i], pts[i+1]
                v = p2 - p1
                len_v = float(np.linalg.norm(v))
                e1 = (v / len_v) if len_v > 1e-6 else np.array([1.0, 0.0, 0.0])
                mid = 0.5 * (p1 + p2)
                norm_mid = float(np.linalg.norm(mid))
                r_mid = (mid / norm_mid) if norm_mid > 1e-6 else np.array([0.0, 0.0, 1.0])
                e2 = np.cross(e1, r_mid)
                norm_e2 = float(np.linalg.norm(e2))
                e2 = (e2 / norm_e2) if norm_e2 >= 1e-6 else np.array([0.0, 0.0, 1.0])
                lat_vecs.append(e2)

            node_lat = []
            for i in range(len(pts)):
                if i == 0:
                    n_vec = lat_vecs[0]
                elif i == len(pts) - 1:
                    n_vec = lat_vecs[-1]
                else:
                    n_vec = lat_vecs[i-1] + lat_vecs[i]
                    norm_n = float(np.linalg.norm(n_vec))
                    n_vec = (n_vec / norm_n) if norm_n >= 1e-6 else lat_vecs[i]
                node_lat.append(n_vec)

            out_pts = []
            for i, p in enumerate(pts):
                norm_p = float(np.linalg.norm(p))
                r_p = (p / norm_p) if norm_p > 1e-6 else np.array([0.0, 0.0, 1.0])
                shifted = p + lateral_offset_m * node_lat[i] + altitude_offset_m * r_p
                out_pts.append(shifted)
            return out_pts

        # D5. Global Dijkstra (Oracle) Path (Yellow line + markers, Left Lane -10 km)
        if f_opt and len(f_opt) > 1:
            track_opt = compute_track_positions(f_opt, lateral_offset_m=-10000.0, altitude_offset_m=4000.0)
            ox = [p[0] for p in track_opt]
            oy = [p[1] for p in track_opt]
            oz = [p[2] for p in track_opt]
            traces.append(go.Scatter3d(
                x=ox, y=oy, z=oz,
                mode='lines+markers',
                line=dict(color='#ffd600', width=5),
                marker=dict(size=6, color='#ffd600'),
                name='Global Dijkstra (Oracle)',
                legendgroup='opt_path',
                showlegend=(k == active_idx),
                hovertext=[f"Oracle Hop {i}: {f_idx_to_id[n]}" for i, n in enumerate(f_opt)],
                hoverinfo='text',
                visible=is_cur
            ))
        else:
            traces.append(go.Scatter3d(x=[], y=[], z=[], mode='lines', name='Global Dijkstra (Oracle)', legendgroup='opt_path', showlegend=False, visible=is_cur))

        # D6. Optimal Direction Arrows (Left Lane, pos_frac=0.35)
        if f_opt and len(f_opt) > 1:
            opt_dict = {n: track_opt[i] for i, n in enumerate(f_opt)}
            opt_arrow = build_3d_arrowheads(opt_dict, f_opt, '#ffd600', 'Global Dijkstra (Oracle)', f_idx_to_id, pos_frac=0.35)
            if opt_arrow:
                opt_arrow.visible = is_cur
                opt_arrow.showlegend = False
                opt_arrow.legendgroup = 'opt_path'
                traces.append(opt_arrow)
            else:
                traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False))
        else:
            traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False))

        # D6b. Local Dijkstra (Reactive) Path (Orange line + markers, Right Lane +10 km)
        f_react = f.get('reactive_indices', [])
        if f_react and len(f_react) > 1:
            track_react = compute_track_positions(f_react, lateral_offset_m=10000.0, altitude_offset_m=4000.0)
            rx = [p[0] for p in track_react]
            ry = [p[1] for p in track_react]
            rz = [p[2] for p in track_react]
            traces.append(go.Scatter3d(
                x=rx, y=ry, z=rz,
                mode='lines+markers',
                line=dict(color='#ff9100', width=5),
                marker=dict(size=6, color='#ff9100'),
                name='Local Dijkstra (Reactive)',
                legendgroup='reactive_path',
                showlegend=(k == active_idx),
                hovertext=[f"Reactive Hop {i}: {f_idx_to_id[n]}" for i, n in enumerate(f_react)],
                hoverinfo='text',
                visible=is_cur
            ))
        else:
            traces.append(go.Scatter3d(x=[], y=[], z=[], mode='lines', name='Local Dijkstra (Reactive)', legendgroup='reactive_path', showlegend=False, visible=is_cur))

        # D6c. Reactive Direction Arrows (Right Lane, pos_frac=0.68)
        if f_react and len(f_react) > 1:
            react_dict = {n: track_react[i] for i, n in enumerate(f_react)}
            react_arrow = build_3d_arrowheads(react_dict, f_react, '#ff9100', 'Local Dijkstra (Reactive)', f_idx_to_id, pos_frac=0.68)
            if react_arrow:
                react_arrow.visible = is_cur
                react_arrow.showlegend = False
                react_arrow.legendgroup = 'reactive_path'
                traces.append(react_arrow)
            else:
                traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False))
        else:
            traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False))

        # D7. Active / Simulated Path (Cyan line + markers, Center Lane 0 km)
        if f_vis and len(f_vis) > 1:
            rx = [pos[n][0] for n in f_vis]
            ry = [pos[n][1] for n in f_vis]
            rz = [pos[n][2] for n in f_vis]
            r_colors = ['#00e676' if n in f_model_nodes else '#00ffcc' for n in f_vis]
            r_notes = [f"Hop {i:02d}: {f_idx_to_id[n]} [FORWARDED BY MODEL]" if n in f_model_nodes else f"Hop {i:02d}: {f_idx_to_id[n]}" for i, n in enumerate(f_vis)]
            sim_dist_m = sum(np.linalg.norm(pos[u] - pos[v]) for u, v in zip(f_vis[:-1], f_vis[1:]))
            sim_dist_km = sim_dist_m / 1000.0
            sim_lat_ms = (sim_dist_m / 299792458.0) * 1000.0
            sim_hops = len(f_vis) - 1
            sim_label = f"Simulated Path ({routing_mode})" if routing_mode else "Active Route"

            stretch_tag = ""
            if f_opt and len(f_opt) > 1 and f_vis[-1] == f_opt[-1]:
                opt_dist_m_cur = sum(np.linalg.norm(pos[u] - pos[v]) for u, v in zip(f_opt[:-1], f_opt[1:]))
                opt_hops_cur = len(f_opt) - 1
                h_str = (float(sim_hops) / float(opt_hops_cur)) if opt_hops_cur > 0 else 1.0
                d_str = (sim_dist_m / opt_dist_m_cur) if opt_dist_m_cur > 0 else 1.0
                stretch_tag = f" | Stretch: {d_str:.2f}x dist, {h_str:.2f}x hops"

            traces.append(go.Scatter3d(
                x=rx, y=ry, z=rz,
                mode='lines+markers',
                line=dict(color='#00ffcc', width=6),
                marker=dict(size=7, color=r_colors),
                name=f'{sim_label}',
                legendgroup='active_route',
                showlegend=(k == active_idx),
                hovertext=r_notes,
                hoverinfo='text',
                visible=is_cur
            ))
        else:
            traces.append(go.Scatter3d(x=[], y=[], z=[], mode='lines', name='Active Route', legendgroup='active_route', showlegend=False, visible=is_cur))

        # D8. Active Route Direction Arrows (Center Lane, pos_frac=0.50)
        if f_vis and len(f_vis) > 1:
            r_arrow = build_3d_arrowheads(pos, f_vis, '#00ffcc', 'Active Route', f_idx_to_id, pos_frac=0.50)
            if r_arrow:
                r_arrow.visible = is_cur
                r_arrow.showlegend = False
                r_arrow.legendgroup = 'active_route'
                traces.append(r_arrow)
            else:
                traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False))
        else:
            traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False))

        # D9. Routing Loop Closing Edge & Markers (Red line + diamond markers)
        f_loop = f.get('loop_info')
        if f_loop:
            det_idx = f_loop['detected_at_idx']
            tgt_idx = f_loop['target_idx']
            det_id = f_loop.get('detected_at_id', f_idx_to_id.get(det_idx, f"node_{det_idx}"))
            tgt_id = f_loop.get('target_id', f_idx_to_id.get(tgt_idx, f"node_{tgt_idx}"))
            h_count = f_loop.get('hop_count', '')
            prior = f_loop.get('prior_hops', [])
            prior_str = f"prior: {', '.join(f'H{p}' for p in prior)}" if prior else "prior visit"

            lx = [pos[det_idx][0], pos[tgt_idx][0]]
            ly = [pos[det_idx][1], pos[tgt_idx][1]]
            lz = [pos[det_idx][2], pos[tgt_idx][2]]
            l_notes = [
                f"🔄 LOOP DETECTOR: {det_id} (Hop {h_count})",
                f"🔄 LOOP TARGET: {tgt_id} (Re-visited! {prior_str})"
            ]
            traces.append(go.Scatter3d(
                x=lx, y=ly, z=lz,
                mode='lines+markers',
                line=dict(color='#ff1744', width=8),
                marker=dict(size=12, color=['#ff1744', '#ff5252'], symbol='diamond', line=dict(color='#ffffff', width=2)),
                name='Routing Loop',
                legendgroup='routing_loop',
                showlegend=(k == active_idx),
                hovertext=l_notes,
                hoverinfo='text',
                visible=is_cur
            ))

            # D10. Routing Loop Direction Arrowhead
            loop_arrow = build_3d_arrowheads(pos, [det_idx, tgt_idx], '#ff1744', 'Routing Loop', f_idx_to_id)
            if loop_arrow:
                loop_arrow.visible = is_cur
                loop_arrow.showlegend = False
                loop_arrow.legendgroup = 'routing_loop'
                traces.append(loop_arrow)
            else:
                traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False))
        else:
            traces.append(go.Scatter3d(x=[], y=[], z=[], mode='lines+markers', name='Routing Loop', legendgroup='routing_loop', showlegend=False, visible=is_cur))
            traces.append(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_cur, showlegend=False))

        if pbar is not None:
            pbar.update(1)

    # Final Trace: Hovered Links trace (Hot magenta beam, drawn last to always render on top of paths and arrowheads)
    traces.append(go.Scatter3d(
        x=[None],
        y=[None],
        z=[None],
        mode='lines',
        line=dict(color='#ff00ff', width=12),
        name='Hovered Links',
        hoverinfo='skip',
        visible=True,
        showlegend=False
    ))

    # 4. Create Layout & Multi-Snapshot Slider
    if pbar is not None:
        pbar.set_postfix_str("Building slider controls")
    fig = go.Figure(data=traces)
    max_range = 7e6 * 1.5

    sliders_layout = []
    if num_frames > 1:
        sliders_steps = []
        K_dynamic = 12
        num_static = 5
        total_dynamic = num_frames * K_dynamic

        for j, f in enumerate(frames_list):
            visibility = [True] * num_static + [False] * total_dynamic + [True]
            for offset in range(K_dynamic):
                visibility[num_static + j * K_dynamic + offset] = True

            f_has_sats = any(not f['is_gs'][i] and i not in f['model_used_nodes'] for i in range(len(f['node_positions'])))
            f_has_model = any(not f['is_gs'][i] and i in f['model_used_nodes'] for i in range(len(f['node_positions'])))

            # Static traces showlegend:
            # 0: Earth (False)
            # 1: GS Mesh (False)
            # 2: GS Circle Marker (has_gs)
            # 3: Satellites Circle Marker (f_has_sats)
            # 4: Model Satellites Circle Marker (f_has_model)
            # Dynamic traces showlegend:
            # 12 per frame
            # Plus 1 final entry for Hovered Links (False)
            showlegend_mask = [False, False, has_gs, f_has_sats, f_has_model] + [False] * total_dynamic + [False]
            base_idx = num_static + j * K_dynamic
            showlegend_mask[base_idx + 0] = True  # Active Links
            showlegend_mask[base_idx + 1] = bool(f['failed_idx_pairs'])  # Failed Links
            showlegend_mask[base_idx + 2] = False  # Satellites Mesh (handled by static marker trace 3)
            showlegend_mask[base_idx + 3] = False  # Model Satellites Mesh (handled by static marker trace 4)
            showlegend_mask[base_idx + 4] = bool(f['opt_indices'] and len(f['opt_indices']) > 1)  # Global Dijkstra (Oracle) Path
            showlegend_mask[base_idx + 5] = False  # Optimal Arrows
            showlegend_mask[base_idx + 6] = bool(f.get('reactive_indices') and len(f.get('reactive_indices')) > 1)  # Local Dijkstra (Reactive) Path
            showlegend_mask[base_idx + 7] = False  # Reactive Arrows
            showlegend_mask[base_idx + 8] = bool(f['visited_indices'] and len(f['visited_indices']) > 1)  # Active Route
            showlegend_mask[base_idx + 9] = False  # Active Arrows
            showlegend_mask[base_idx + 10] = bool(f.get('loop_info'))  # Routing Loop
            showlegend_mask[base_idx + 11] = False  # Routing Loop Arrows

            step_title = (
                f"<b>{base_title}</b><br>"
                f"<span style='font-size: 13px; color: #cbd5e1; font-weight: normal;'>"
                f"{f['slider_prefix']}<b>{f['label']}</b> | {f['desc']}"
                f"</span>"
            )
            step_item = dict(
                method="update",
                args=[
                    {"visible": visibility, "showlegend": showlegend_mask},
                    {"title.text": step_title}
                ],
                label=f['label']
            )
            sliders_steps.append(step_item)

        sliders_layout = [dict(
            active=active_idx,
            yanchor="top",
            xanchor="left",
            currentvalue={"visible": False},
            transition={"duration": 300, "easing": "cubic-in-out"},
            pad={"b": 10, "t": 50},
            len=0.9,
            x=0.05,
            y=0.05,
            steps=sliders_steps,
            font={"color": "white"}
        )]

    initial_title = (
        f"<b>{base_title}</b><br>"
        f"<span style='font-size: 13px; color: #cbd5e1; font-weight: normal;'>"
        f"{frames_list[active_idx]['slider_prefix']}<b>{frames_list[active_idx]['label']}</b> | {frames_list[active_idx]['desc']}"
        f"</span>"
    ) if num_frames > 1 else (
        f"<b>{base_title}</b><br>"
        f"<span style='font-size: 13px; color: #cbd5e1; font-weight: normal;'>"
        f"{frames_list[0]['desc']}"
        f"</span>"
    )

    fig.update_layout(
        title=dict(
            text=initial_title,
            x=0.5, y=0.96, font=dict(color='white', size=18), xanchor='center'
        ),
        paper_bgcolor='#0b0f19',
        plot_bgcolor='#0b0f19',
        showlegend=True,
        legend=dict(font=dict(color='white'), bgcolor='rgba(11, 15, 25, 0.7)', x=0.02, y=0.95),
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
        sliders=sliders_layout,
        margin=dict(r=0, l=0, b=0, t=50)
    )

    if pbar is not None:
        pbar.update(1)

    export_visualization_html(fig, output_path, G=frames_list[0]['topo_graph'], frames=frames_list, pbar=pbar)
    if pbar is not None:
        pbar.close()
    print(f"📊 Exported 3D HTML Visualization ({num_frames} frame(s)) to: '{os.path.abspath(output_path)}'")
    return fig

