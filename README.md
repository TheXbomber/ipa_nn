# Implemented Architecture #

- **Constellation Engine** (src/constellation.py): Models Walker Delta configurations, propagating orbits in the ECEF (Earth-Centered Earth-Fixed) frame to account for Earth's rotation.

- **Ground Station visibility** (src/ground_station.py): Manages ground terminal parameters and computes line-of-sight elevation angles.

- **Topology Builder** (src/topology.py): Configures static intra-plane links (loops inside planes), dynamic or grid-based inter-plane ISLs, and ground GSL links. It checks for Earth blockage utilizing a line-of-sight segment intersection algorithm with an atmospheric buffer (default 80 km).

- **Routing Engine** (src/routing.py): Computes shortest-path queries and exports hop metrics and next-hop lookup tables using NetworkX.

- **Simulation Core** (src/simulator.py): Manages time-step execution, logs global connectivity health, and exports dataset logs.

- **3D Visualizer** (src/visualization.py): Renders Earth, orbit rings, active links, and highlighted routing paths using Plotly.

# Verification and Demo Run #

- **Tests:** A suite of unit tests has been written in tests/test_simulator.py checking visibility, coordinate conversions, and Dijkstra calculations. All tests passed.

- **Simulation Result:** Running demo.py simulates a Walker Delta $53^{\circ}: 100/5/2$ constellation at $550\text{ km}$ altitude over 30 steps.

- **3D Visuals:** An interactive 3D HTML model was exported to
satellite_network_t0.html
. If New York and London are disconnected at $t=0$, the script automatically highlights an alternative active path (e.g., London to Tokyo) on the globe.

# AI Training Dataset #

The demo script exports two dataset files under dataset/:
- dataset/topology_dataset.jsonl – Graph adjacency matrices, edge properties, and node coordinates.
- dataset/routing_dataset.jsonl – Optimal routes and ground-truth routing tables (next-hop maps) for every node.

# TODO for AI model training #
To train the AI model I would have to:
- generate a diverse training set by running simulations across multiple constellations (various parameters)
- feed the model the topology dataset as the input features and the routing dataset as the ground-truth labels

# NN model
For each timestep of each constellation, build a graph representing the input features:
- adjacency matrix representing the connections between satellits and ground stations
- in each node store ECEF coordinates, node type and orbital index parameters
- different types of edges for the different types of links

The target lables are taken from the routing dataset. The model should predict:
- the next hop for each node
    f(topology, current_node, destination) -> next_hop_port
- the number of hops or latency


Base scheme:
```
import glob
import json

# 1. Run simulations for a list of configurations and save to different directories
constellations = [
    {"T": 100, "P": 5, "F": 2, "inc": 53, "alt": 550, "dir": "dataset_100_5"},
    {"T": 120, "P": 6, "F": 3, "inc": 70, "alt": 600, "dir": "dataset_120_6"},
    {"T": 150, "P": 10, "F": 5, "inc": 98, "alt": 800, "dir": "dataset_150_10"} # Polar orbits
]

for config in constellations:
    # Run simulation loop and export to config["dir"]
    ...

# 2. Parse and build PyTorch Geometric (or TensorFlow) Graph datasets
def load_training_samples(output_dir):
    samples = []
    # Open topology and routing files side by side
    with open(f"{output_dir}/topology_dataset.jsonl") as f_top, \
         open(f"{output_dir}/routing_dataset.jsonl") as f_rout:
        for line_t, line_r in zip(f_top, f_rout):
            top_state = json.loads(line_t)
            rout_state = json.loads(line_r)
            
            # Construct GNN data object:
            # - x = node features [pos_x, pos_y, pos_z, type]
            # - edge_index = adjacency list
            # - edge_attr = edge distances/latencies
            # - y = next-hop tables (targets)
            samples.append(create_gnn_data_object(top_state, rout_state))
    return samples
```