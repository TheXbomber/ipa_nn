import numpy as np
import networkx as nx
import plotly.graph_objects as go
from src.constellation import EARTH_RADIUS

def generate_earth_sphere(width=512, height=256):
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
    
    # 1. Add Earth surface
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
    
    # 2. Plot orbits
    # We can reconstruct orbits from the satellite locations grouped by plane.
    # To keep it clean, we can trace a circle for each plane.
    planes = {}
    for node, data in G.nodes(data=True):
        if data.get('type') == 'satellite':
            plane = data['plane']
            pos = data['pos']
            if plane not in planes:
                planes[plane] = []
            planes[plane].append(pos)
            
    # For each plane, draw the orbit ring
    # Rather than just joining points (which might not be ordered), we can use the average radius
    # and fit a circle, or simply sort satellites in the plane by their angular positions.
    # Sorting by phase angle (angle in the orbital plane) is standard.
    for plane_idx, sat_positions in planes.items():
        if len(sat_positions) >= 2:
            # Reconstruct the plane's normal vector to draw a smooth circle
            # For circular orbits, the positions lie on a plane. We can use the mean position
            # of the satellites to get the center (which is 0) and the normal vector.
            # An easy way is: sort satellites in the plane by their angle relative to the first satellite.
            positions_arr = np.array(sat_positions)
            center = np.mean(positions_arr, axis=0) # should be close to 0
            
            # Project onto the orbit plane using SVD or just sorting by angle in the plane
            # Let's project satellites onto a local 2D coordinate system in the orbit plane.
            # Two orthogonal vectors in the plane:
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

    # 3. Plot Links (Edges)
    # We will plot intra-plane ISLs, inter-plane ISLs, and GSLs as lines.
    # Group edges by type to draw them in batches (for performance)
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
        line=dict(color='rgba(255, 215, 0, 0.4)', width=1.5, dash='dash'),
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
    if highlight_trace['x']:
        fig.add_trace(go.Scatter3d(
            x=highlight_trace['x'],
            y=highlight_trace['y'],
            z=highlight_trace['z'],
            mode='lines',
            line=dict(color='#00ffcc', width=5), # Glowing neon green
            name='Active Route Path',
            hoverinfo='skip'
        ))

    # 4. Plot nodes (Satellites & Ground Stations)
    sat_positions = []
    sat_text = []
    gs_positions = []
    gs_text = []
    
    highlight_nodes_info = [] # list of (pos, is_sat, text)
    highlight_nodes_set = set(highlight_path) if highlight_path else set()
    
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
            sat_text.append(f"Satellite: {node}<br>Plane: {data['plane']}<br>Index: {data['sat_idx']}")
        elif node_type == 'ground_station':
            gs_positions.append(pos)
            gs_text.append(f"Ground Station: {node}")
            
    # Add Satellites Mesh3d
    if sat_positions:
        sx, sy, sz, si, sj, sk, num_verts = generate_3d_spheres(sat_positions, radius=120000.0, is_satellite=True)
        sat_text_repeated = []
        for txt in sat_text:
            sat_text_repeated.extend([txt] * num_verts)
        fig.add_trace(go.Mesh3d(
            x=sx, y=sy, z=sz, i=si, j=sj, k=sk,
            color='#64b5f6', opacity=0.9, flatshading=True,
            text=sat_text_repeated, hoverinfo='text',
            name='Satellite',
            showlegend=True
        ))
        
    # Add Ground Stations Mesh3d
    if gs_positions:
        mx, my, mz, mi, mj, mk, num_verts = generate_3d_spheres(gs_positions, radius=150000.0, is_satellite=False)
        gs_text_repeated = []
        for txt in gs_text:
            gs_text_repeated.extend([txt] * num_verts)
        fig.add_trace(go.Mesh3d(
            x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
            color='#ff7043', opacity=0.95, flatshading=True,
            text=gs_text_repeated, hoverinfo='text',
            name='Ground Station',
            showlegend=True
        ))
        
    # Add Highlighted Nodes Mesh3d
    if highlight_nodes_info:
        hx, hy, hz, hi, hj, hk = [], [], [], [], [], []
        highlight_text_repeated = []
        for idx, (pos, is_sat, txt) in enumerate(highlight_nodes_info):
            cur_x, cur_y, cur_z, cur_i, cur_j, cur_k, num_verts = generate_3d_spheres([pos], radius=150000.0 if is_sat else 180000.0, is_satellite=is_sat)
            shift = idx * num_verts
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

    # 5. Set Layout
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
    
    return fig
def create_animated_3d_visualization(sim_results: dict[float, tuple[nx.Graph, list[dict]]],
                                     highlight_pair: tuple[str, str] = None,
                                     title: str = "Satellite Constellation Network") -> go.Figure:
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
    
    # 1. Add Earth surface (Static Trace index 0)
    ex, ey, ez, tex, colorscale = generate_earth_sphere()
    if tex is not None:
        fig.add_trace(go.Surface(
            x=ex, y=ey, z=ez,
            surfacecolor=tex,
            colorscale=colorscale,
            showscale=False,
            opacity=1.0,  # Fully opaque so we don't see the back side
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
    
    # 2. Add static Ground Stations (Static Trace index 1)
    gs_positions = []
    gs_text = []
    for node, data in G_first.nodes(data=True):
        if data.get('type') == 'ground_station':
            pos = data['pos']
            gs_positions.append(pos)
            gs_text.append(f"Ground Station: {node}")
            
    if gs_positions:
        mx, my, mz, mi, mj, mk, num_verts = generate_3d_spheres(gs_positions, radius=150000.0, is_satellite=False)
        gs_text_repeated = []
        for txt in gs_text:
            gs_text_repeated.extend([txt] * num_verts)
        fig.add_trace(go.Mesh3d(
            x=mx, y=my, z=mz, i=mi, j=mj, k=mk,
            color='#ff7043', opacity=0.95, flatshading=True,
            text=gs_text_repeated, hoverinfo='text',
            name='Ground Station',
            showlegend=True
        ))
    
    # 3. Add static dummy traces for Legend to remain visible across all timesteps (Static Traces indices 2-7)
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
        line=dict(color='rgba(255, 215, 0, 0.5)', width=1.5, dash='dash'),
        name='Ground-Sat Link (GSL)',
        legendgroup='gsl',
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
        mode='lines',
        line=dict(color='#00ffcc', width=4.5),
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
    
    num_static_traces = 8
    K = 7  # Number of dynamic traces per timestep
    
    # Generate all traces for all timesteps
    for idx, t in enumerate(sorted_t):
        G, paths = sim_results[t]
        is_visible = (idx == 0) # Only first step is visible initially
        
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
                
        # A. Orbits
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
        
        # B. Edges (Links)
        edge_traces = {
            'intra_isl': {'x': [], 'y': [], 'z': []},
            'inter_isl': {'x': [], 'y': [], 'z': []},
            'gsl': {'x': [], 'y': [], 'z': []}
        }
        
        highlight_trace = {'x': [], 'y': [], 'z': []}
        highlight_edges = set()
        if current_path and len(current_path) >= 2:
            for u, v in zip(current_path[:-1], current_path[1:]):
                highlight_edges.add(frozenset([u, v]))
                
        for u, v, data in G.edges(data=True):
            pos_u = G.nodes[u]['pos']
            pos_v = G.nodes[v]['pos']
            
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
            line=dict(color='rgba(255, 215, 0, 0.35)', width=1.2, dash='dash'),
            name='Ground-Sat Link (GSL)',
            legendgroup='gsl',
            showlegend=False,
            hoverinfo='skip',
            visible=is_visible
        ))
        
        # C. Satellites (Scatter3d)
        # C. Satellites (Mesh3d)
        sat_positions = []
        sat_text = []
        
        highlight_nodes_info = [] # list of (pos, is_sat, text)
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
                sat_text.append(f"Satellite: {node}<br>Plane: {data['plane']}<br>Index: {data['sat_idx']}")
                
        if sat_positions:
            sx, sy, sz, si, sj, sk, num_verts = generate_3d_spheres(sat_positions, radius=120000.0, is_satellite=True)
            sat_text_repeated = []
            for txt in sat_text:
                sat_text_repeated.extend([txt] * num_verts)
            fig.add_trace(go.Mesh3d(
                x=sx, y=sy, z=sz, i=si, j=sj, k=sk,
                color='#64b5f6', opacity=0.9, flatshading=True,
                text=sat_text_repeated, hoverinfo='text',
                name='Satellite',
                visible=is_visible
            ))
        else:
            fig.add_trace(go.Mesh3d(x=[], y=[], z=[], i=[], j=[], k=[], visible=is_visible))
            
        # D. Route Path (Highlighted links)
        fig.add_trace(go.Scatter3d(
            x=highlight_trace['x'], y=highlight_trace['y'], z=highlight_trace['z'],
            mode='lines',
            line=dict(color='#00ffcc', width=4.5),
            name='Active Route Path',
            legendgroup='active_route',
            showlegend=False,
            hoverinfo='skip',
            visible=is_visible
        ))
        
        # E. Route Nodes (Mesh3d)
        if highlight_nodes_info:
            hx, hy, hz, hi, hj, hk = [], [], [], [], [], []
            highlight_text_repeated = []
            for h_idx, (pos, is_sat, txt) in enumerate(highlight_nodes_info):
                cur_x, cur_y, cur_z, cur_i, cur_j, cur_k, num_verts = generate_3d_spheres([pos], radius=150000.0 if is_sat else 180000.0, is_satellite=is_sat)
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
        
    # Create slider steps
    sliders_steps = []
    for j, t in enumerate(sorted_t):
        _, paths_t = sim_results[t]
        
        # Compute description for path highlighted at this step
        path_desc = "All Disconnected"
        if highlight_pair:
            src, dst = highlight_pair
            for p in paths_t:
                if (p['src'] == src and p['dst'] == dst) or (p['src'] == dst and p['dst'] == src):
                    if p['path'] is not None:
                        path_desc = f"{src} <-> {dst} ({p['latency_ms']:.2f} ms, {p['hops']} hops)"
                    else:
                        path_desc = f"{src} <-> {dst} (Disconnected)"
                    break
        else:
            connected_paths = [p for p in paths_t if p['path'] is not None]
            if connected_paths:
                p = connected_paths[0]
                path_desc = f"{p['src']} <-> {p['dst']} ({p['latency_ms']:.2f} ms, {p['hops']} hops)"
                
        # Restyle visibility list
        visibility = [True] * num_static_traces
        for step_idx in range(len(sorted_t)):
            is_current = (step_idx == j)
            visibility.extend([is_current] * K)
            
        step_title = f"{title} | Time: {t:.0f}s ({path_desc})"
        
        step_item = dict(
            method="update",
            args=[
                {"visible": visibility},
                {"title.text": step_title}
            ],
            label=f"{t:.0f}s"
        )
        sliders_steps.append(step_item)
        
    # Get initial title path description
    first_paths = sim_results[sorted_t[0]][1]
    initial_desc = "All Disconnected"
    if highlight_pair:
        src, dst = highlight_pair
        for p in first_paths:
            if (p['src'] == src and p['dst'] == dst) or (p['src'] == dst and p['dst'] == src):
                if p['path'] is not None:
                    initial_desc = f"{src} <-> {dst} ({p['latency_ms']:.2f} ms, {p['hops']} hops)"
                else:
                    initial_desc = f"{src} <-> {dst} (Disconnected)"
                break
    else:
        connected_first = [p for p in first_paths if p['path'] is not None]
        if connected_first:
            p = connected_first[0]
            initial_desc = f"{p['src']} <-> {p['dst']} ({p['latency_ms']:.2f} ms, {p['hops']} hops)"
            
    initial_title = f"{title} | Time: {sorted_t[0]:.0f}s ({initial_desc})"
        
    # Set scene and layout properties
    max_range = EARTH_RADIUS * 1.5
    fig.update_layout(
        title=dict(
            text=initial_title,
            x=0.5,
            y=0.95,
            font=dict(color='white', size=16)
        ),
        paper_bgcolor='#0b0f19',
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
                eye=dict(x=1.2, y=1.2, z=0.8)
            )
        ),
        sliders=[dict(
            active=0,
            currentvalue={"prefix": "Simulation Time: ", "suffix": "s", "font": {"color": "white"}},
            pad={"t": 30, "b": 10},
            steps=sliders_steps,
            tickcolor='white',
            font=dict(color='white')
        )],
        margin=dict(r=0, l=0, b=0, t=50)
    )
    
    return fig

def export_visualization_html(fig: go.Figure, output_path: str):
    """
    Exports the Plotly figure to a standalone HTML file.
    """
    fig.write_html(
        output_path,
        include_plotlyjs='cdn',
        full_html=True,
        config={'responsive': True}
    )
