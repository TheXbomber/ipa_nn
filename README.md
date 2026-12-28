# IPA Routing Simulator

A research toolkit for **hop-by-hop packet routing in LEO satellite constellations**, combining a
discrete-time network simulator with a machine-learning pipeline that learns the routing policy and
compiles it into a lightweight model.

The simulator builds a Walker Delta constellation, derives inter-satellite (ISL) and ground-to-satellite
(GSL) links, injects link failures, and records the decisions of a reference local-rerouting algorithm.
Those records are used to train a **GNN teacher**, which is then distilled into a **small MLP student**
suitable for ONNX export and quantization.

![Simulator Globe](./docs/globe_ref.png)

---

## How it works

1. **Simulate.** A Walker Delta constellation is generated in ECEF coordinates. At each timestep the
   topology builder creates intra-plane ISLs, inter-plane ISLs (subject to a maximum range and Earth
   occlusion), and GSLs (subject to a minimum elevation angle). A configurable number of links are then
   marked as failed.

2. **Label.** For every source/destination pair the reference `RoutingSolver` produces a hop-by-hop trace:
   at each node it lists the local neighbours, the interface up/down state, the
   ingress port, and the next hop chosen by local rerouting. These traces become supervised training data.

3. **Learn.** A GNN teacher sees the whole graph at a timestep and predicts the egress port for each
   `(current node, destination)` query. A per-hop MLP student learns from the teacher's soft outputs
   (knowledge distillation), so it only needs a flat 42-dimensional (or less) feature vector per decision.

4. **Deploy.** The student is exported to ONNX (optionally INT8-quantized) and evaluated end-to-end inside
   the packet-walk simulator, where it can replace or assist the static routing table.

### Routing modes

The simulator and all evaluation tools share the same three routing-mode policies:

| Mode | Behaviour |
| --- | --- |
| `loose_pif` *(default)* | Loose Proactive-to-IPA Fallback. Table-first. When the routing table port is invalid (failed link, already-visited neighbour, no route) the model decides. Returns to the table as soon as it is usable again. |
| `strict_pif` | Strict Proactive-to-IPA Fallback. Table-first, but after the first model invocation the packet keeps using the model instead of returning to the routing table. |
| `full_ipa` | Always uses the Intelligent Packet. The model decides at every hop; the routing table is never consulted. |

---

## Repository layout

```
.
├── satellite_simulator/            # Discrete-time constellation & routing simulator
│   ├── demo.py                     # Small end-to-end demo + HTML animation
│   ├── generate_dataset.py         # Parallel dataset generator (JSONL)
│   ├── interactive_simulator.py    # Step-through packet walk with 3D HTML export
│   └── src/
│       ├── constellation.py        # Walker Delta generation (ECEF)
│       ├── ground_station.py       # Ground station model
│       ├── topology.py             # ISL/GSL construction, Earth occlusion
│       ├── routing.py              # Reference routing algorithms (Dijkstra, local reroute, table)
│       ├── simulator.py            # Orchestration, metrics, dataset export
│       └── visualization.py        # Plotly 3D HTML visualizations
│
├── ml_model/
│   ├── src/
│   │   ├── dataset.py              # JSONL → PyG conversion, features, labels, disk cache
│   │   ├── model.py                # GCNRouter (teacher)
│   │   ├── student_model.py        # MLPRouter (student)
│   │   ├── port_mask.py            # Shared router/loss port masks
│   │   ├── onnx_wrapper.py         # ONNX inference wrapper
│   │   └── trainer.py              # Training/evaluation loop
│   ├── training/
│   │   ├── train_teacher.py        # Train the GNN teacher
│   │   ├── distill_student.py      # Distil the teacher into the MLP student
│   │   └── export_onnx.py          # Export + quantize the student
│   └── testing/
│       ├── verify_routing.py       # Full hop-level + end-to-end report
│       ├── eval_all.py             # Batch evaluation over several models
│       ├── plot_results.py         # Comparison charts from evaluation reports
│       ├── benchmark_inference.py  # PyTorch vs ONNX FP32/INT8 latency and size benchmark
│       └── test_onnx_inference.py  # ONNX vs PyTorch parity check
│
├── scripts/                        # Local helper wrappers (git-ignored)
├── docs/                           # Thesis sources (src/main.tex, src/draft3.tex), compiled PDF and presentation
├── ground_stations.json            # 25-station ground-station catalogue
├── requirements.txt
└── checkpoints/  onnx_out/  test_results/  data_*/   # generated model artifacts (git-ignored)
```

---

## Installation

Python **3.9+** is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`torch-geometric` is required for the teacher model. A CUDA build of PyTorch is required for
GPU training.

---

## Quick start

```bash
# 0) activate the environment
source .venv/bin/activate

# 1) generate a dataset (here: 2 runs × 10 snapshots, fixed constellation)
python satellite_simulator/generate_dataset.py \
  --dir data_demo --runs 2 --duration 600 --step 60 --seed 42

# 2) train a teacher and distil a student
python ml_model/training/train_teacher.py \
  --dir data_demo --epochs 50 --seed 42 \
  --output-model checkpoints/teacher_demo.pt

python ml_model/training/distill_student.py \
  --dir data_demo --teacher-model checkpoints/teacher_demo.pt \
  --epochs 50 --hidden-dim 128 --in-features 42 --seed 42 \
  --output-model checkpoints/student_demo.pt

# 3) export and evaluate
python ml_model/training/export_onnx.py \
  -i checkpoints/student_demo.pt \
  -ox onnx_out/student_demo.onnx -oq onnx_out/student_demo_quant.onnx
  
python ml_model/testing/verify_routing.py \
  -m checkpoints/student_demo.pt -d data_demo \
  --routing-mode full_ipa --max-routes 50 --seed 42
```
