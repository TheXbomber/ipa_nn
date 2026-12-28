# Space-Based IPA Routing Simulator

A research toolkit for **hop-by-hop packet routing in LEO satellite constellations**, combining a
discrete-time network simulator with a machine-learning pipeline that learns the routing policy and
compiles it into a lightweight model.

The simulator builds a Walker Delta constellation, derives inter-satellite (ISL) and ground-to-satellite
(GSL) links, injects link failures, and records the decisions of a reference local-rerouting algorithm.
Those records are used to train a **GNN teacher**, which is then distilled into a **small MLP student**
suitable for ONNX export and quantization.

---

## Table of contents

- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Quick start](#quick-start)
- [1. Satellite simulator](#1-satellite-simulator)
- [2. Machine-learning pipeline](#2-machine-learning-pipeline)
- [3. Evaluation and plotting](#3-evaluation-and-plotting)
- [Artifacts and caches](#artifacts-and-caches)
- [Design notes](#design-notes)

---

## How it works

1. **Simulate.** A Walker Delta constellation is propagated in ECEF coordinates. At each timestep the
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

The simulator and all evaluation tools share the same three policies:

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
│       ├── constellation.py        # Walker Delta propagation (ECEF)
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
├── scripts/                        # Local helper wrappers (git-ignored, hard-coded paths)
│   ├── distill_and_test.sh
│   ├── quantize_and_test.sh
│   └── test.sh
├── docs/                           # Thesis sources (src/main.tex, src/draft3.tex), compiled PDF and presentation
├── ground_stations.json            # 25-station ground-station catalogue
├── requirements.txt
└── checkpoints/  onnx_out/  test_results/  data_*/   # generated artifacts (git-ignored)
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

---

## 1. Satellite simulator

### Constellation and topology

`WalkerDeltaConstellation` takes `T` total satellites, `P` planes, phasing `F`, inclination and altitude,
and evaluates positions at any timestep. `NetworkTopology` then builds a NetworkX graph:

- **Intra-plane ISLs** — permanent ring links inside each plane.
- **Inter-plane ISLs** — selected by `--inter-plane-strategy`
  (`closest`, `closest_adj_plane`, `furthest`, `grid`, `none`), limited by
  `--max-isl` and Earth line-of-sight.
- **GSLs** — selected by `--gsl-strategy` (`closest`, `closest_k`, `all_visible`), gated by
  `--min-elevation` and capped per station by `--max-gsl-links`.
- **Node degree** is hard-capped (default 8) so that the 8-port model head can represent every interface.

Failed links are **kept in the graph and in the port lists** (their physical interfaces still exist and
must stay index-aligned) but are **excluded from `edge_index`**, so the GNN never passes messages over a
dead link.

### Routing algorithms (`satellite_simulator/src/routing.py`)

| Method | Purpose |
| --- | --- |
| `solve_shortest_path` | Reference Dijkstra path, latency and hop count. |
| `solve_local_reroute` | The IPA reference policy: hop-by-hop local rerouting around failed links. Produces the labelled traces used for training. |
| `solve_reactive_dijkstra_path` | Per-hop Local Oracle baseline used as an evaluation reference. |
| `get_routing_table` | Static per-node next-hop tables (optional dataset export). |
| `compute_network_metrics` | Connectivity, latency and hop statistics. |

Every trace records neighbours in **canonical port order** (lexicographic by node ID) and stores both
`next_hop_node` and `next_port`, so labels survive any reordering.

### Dataset generation

```bash
python satellite_simulator/generate_dataset.py \
  --dir data_960s --runs 4 --duration 43200 --step 60 \
  --seed 42 --workers 8
```

Defaults produce a fixed `960/40/1` Walker constellation at 53° and 550 km, with hybrid link
failures (50% targeted along active paths, 50% random) and a per-timestep failure count drawn from
`0..--max-failures` (default 200). When `ground_stations.json` is found, its 25 fixed stations are
loaded; otherwise six random stations are generated (`--num-rand-stations`). The default run has
5 runs × 10 snapshots (`--duration 600 --step 60`).

Key options (see `--help` for the full, grouped list):

| Group | Options |
| --- | --- |
| Random generation | `--seed`, `--random-constellation`, `--num-sats/--sats`, `--planes`, `--phasing`, `--inclination`, `--altitude`, `--stations`, `--num-rand-stations`, `--target-destination` |
| Dataset output | `--dir`, `--runs`, `--duration`, `--step`, `--workers`, `--save-routing-tables` |
| Network topology | `--max-isl`, `--min-elevation`, `--inter-plane-strategy`, `--gsl-strategy`, `--max-gsl-links` |
| Link failures | `--max-failures/-k`, `--failure-strategy {random,targeted,hybrid}`, `--hybrid-ratio` |

> `--random-constellation` samples a new Walker configuration per run from small internal pools
> (`P ∈ {4,5,6,8,10}`, sats/plane `∈ {10,12,16,20,24}`), so `T = P × S` is 40–240 and the fixed
> geometry flags are ignored. Use it for topology-size diversity, not for large constellations.

Output is a pair of JSONL files per run:

```
data_960s/
├── topology_run1.jsonl     # one record per timestep
├── routing_run1.jsonl
└── ...
```

**Topology record**

```json
{
  "timestep": 0.0,
  "nodes": {"sat_0_0": {"type": "satellite", "pos": [x, y, z], "plane": 0, "sat_idx": 0}},
  "edges": [{"source": "sat_0_0", "target": "sat_0_1", "type": "intra_isl",
             "weight": 1234567.0, "distance": 1234567.0, "failed": false}],
  "failed_edges": [["sat_0_0", "sat_0_1"]]
}
```

Edge `type` is one of `intra_isl`, `inter_isl` or `gsl`.

**Routing record** (one per timestep)

```json
{
  "timestep": 0.0,
  "local_hop_records": [
    {
      "curr_node": "sat_0_0", "dst_node": "gs_1",
      "ingress_node": null, "ingress_port": -1,
      "ttl_remaining": 100, "max_ttl": 100,
      "neighbors": ["sat_0_1", "sat_1_0"],
      "interface_states": [1, 0],
      "next_hop_node": "sat_1_0", "next_port": 1,
      "action": "FORWARD"
    }
  ],
  "next_hop_tables": {"optional": "present only with --save-routing-tables"}
}
```

### Interactive simulator

Step through a single route hop by hop, inspect each model decision, and export the walk as a 3D HTML
animation with a multi-snapshot slider:

```bash
python satellite_simulator/interactive_simulator.py \
  -m checkpoints/student_demo.pt -d data_demo \
  --src "New York" --dst Tokyo \
  --routing-mode loose_pif --run-idx 0 --snap-idx 0
```

Useful flags: `--auto` (auto-play), `--delay`, `--loop-mode {off,observe,avoid,terminate}`,
`--allow-gs-relays`, `--visualization/--viz [file]`, `--no-visualization`, `--multi-snap`,
`--num-snaps`. Both `.pt` and `.onnx` models are accepted; the checkpoint type is auto-detected.

At startup the simulator measures the model's **isolated latency** (batch 1, CPU, one thread,
warm-up excluded) and shows it in the HUD and final summary. The per-hop **call time** is the
in-situ wall-clock cost inside the simulator loop (CUDA launch/sync, tensor conversion and cache
effects included), so it is larger and run-dependent; it is a diagnostic, not the model's latency.

---

## 2. Machine-learning pipeline

### Graph conversion, features and labels

`ml_model/src/dataset.py` converts every JSONL timestep into a PyTorch Geometric `Data` object:

| Field | Meaning |
| --- | --- |
| `x` | `[N, 6]` node features: normalized XYZ, `is_satellite`, plane, satellite index |
| `edge_index` | Active links only (failed links removed) |
| `student_x` | `[H, 42]` per-hop feature vectors |
| `y` | `[H]` target egress port (`0–7`) |
| `src_idx`, `dst_idx` | Graph node indices of the current node and destination |
| `failed_edges`, `node_ids`, `effective_radius`, … | Metadata for evaluation and visualization |

The 42-dimensional student input is:

```
8 interface states || 1 ingress-port (normalized) || 6 current-node || 6 destination
|| 3 relative displacement || 1 relative distance
|| 8 port directional cosines || 8 port distance progress || 1 relative plane
```

**Labels** are resolved from `next_hop_node`, not from the raw `next_port`, so they remain correct if the
neighbour list is reordered. `DROP` records are skipped because the model has eight port outputs and no
DROP class.

Parsed snapshots are cached next to the JSONL files as `pyg_cache_v2.pt` (or `pyg_cache_v2_norm.pt` when
`--normalize-scale` is used). The cache name embeds a version and is invalidated automatically when the
JSONL files are newer. Pass `--no-cache` to force a re-parse.

### Port masks

`ml_model/src/port_mask.py` defines the two masks used by training, distillation and evaluation:

| Mask | Used for | Rule |
| --- | --- | --- |
| `router_port_mask` | accuracy, argmax, routing | A port is selectable when its interface is up. The ingress port is removed only when at least one other selectable port exists; when it is the only one it stays selectable, so the router may U-turn out of a dead end. |
| `loss_port_mask` | teacher and student losses | The router mask with the label port forced open, so a hop whose label is the ingress still contributes to the loss. |

The walk applies the same rule after also masking non-destination ground-station neighbours. A hop with
no selectable port does not occur in the current datasets. With `--loop-mode off`, a pair of adjacent
nodes that each have no selectable port other than the link between them produces a two-node cycle that
runs until the TTL expires, and the route is reported as TTL-exceeded. A route terminates as a physical
drop only when a node has no selectable port at all.

### Teacher model

`ml_model/src/model.py` provides the `GCNRouter` teacher backbone, predicting one of 8 ports per query with 6 message-passing layers.

```bash
python ml_model/training/train_teacher.py \
  --dir data_960s --hidden-dim 256 --num-layers 6 \
  --epochs 500 --patience 10 --lr 1e-3 --seed 42 \
  --output-model checkpoints/teacher_gcn_256h.pt
```

Training defaults are `--hidden-dim 256`, `--num-layers 6`, `--epochs 500`, `--patience 10`,
`--lr 1e-3` and `--use-hop-features` enabled; `--seed` is unset by default (unseeded). Training uses an
80/20 random split of the snapshots and early stopping on validation accuracy.
Pass `--seed` to make the split, model initialization and DataLoader shuffling reproducible. Pass the
same seed to the evaluation scripts to select the same split.

The teacher uses plain cross-entropy over the 8 canonical ports. The loss mask is applied to its
logits for the loss and the router mask for validation accuracy. By default the classifier also receives the
per-hop IPA features (`--use-hop-features`: interface states, ingress and port geometry) so its output
can depend on the port, not only the `(src, dst)` pair. Pass `--no-use-hop-features` for the legacy
pair-only classifier. The choice is stored in the checkpoint and auto-detected on load.

### Student model

`MLPRouter` is a three-layer MLP (`in → hidden → hidden/2 → 8`) with LayerNorm (important for INT8
quantization) and dropout. Supported input sizes are **21, 25, 33 and 42** features (default 42),
always taken as the prefix of the 42-feature vector:

| Features | `--in-features` label | Contents |
| ---: | --- | --- |
| 21 | compact | interface states, ingress, current node, destination |
| 25 | cartesian | + relative displacement and distance |
| 33 | full clean | + 8 port directional cosines |
| 42 | enhanced | + 8 port distance-progress values and relative plane |

### Distillation

```bash
python ml_model/training/distill_student.py \
  --dir data_960s --teacher-model checkpoints/teacher_gcn_256h.pt \
  --hidden-dim 256 --in-features 42 --seed 42 \
  --temperature 1.5 --alpha 0.1 --epochs 500 \
  --output-model checkpoints/student_256h_42ft.pt
```

Defaults are `--hidden-dim 128`, `--in-features 42`, `--epochs 500`, `--patience 10`, `--lr 1e-3`,
`--temperature 1.5`, `--alpha 0.1` and masked soft targets enabled; `--seed` is unset by default.
The loss mixes soft targets from the teacher (temperature-scaled KL) with the hard port labels.
By default (`--mask-soft-target`) the KL is restricted with the loss mask: down links are removed
from both the teacher target and the student distribution, and the ingress port is removed only when
another usable port exists (see [Port masks](#port-masks)). The label port is kept open so hops whose
oracle label is itself masked still contribute. Pass `--no-mask-soft-target` for the unmasked KL. At
`--alpha 0` the teacher is not queried and only the hard labels are used. Accuracy and routing always
use the router mask only, so a hop whose label is a port the router forbids is scored as an error.

### ONNX export and quantization

```bash
python ml_model/training/export_onnx.py \
  -i checkpoints/student_256h_42ft.pt \
  -ox onnx_out/student_256h_42ft.onnx \
  -oq onnx_out/student_256h_42ft_quant.onnx
```

The script auto-detects the architecture from the checkpoint, prints the parameter count and the
estimated IPA packet-header overhead (fixed 106-byte metadata + serialized weights), and writes both a
float32 and a dynamic-INT8 model.

Parity check against the PyTorch original:

```bash
python ml_model/testing/test_onnx_inference.py \
  -ox onnx_out/student_256h_42ft.onnx \
  -m checkpoints/student_256h_42ft.pt \
  -d data_960s
```

Latency and size benchmark (PyTorch FP32 vs ONNX FP32 vs ONNX INT8):

```bash
python ml_model/testing/benchmark_inference.py \
  -i checkpoints/960s_200fl_5400_300_hybrid_closest/st_960s_200fl_256h_42ft_closest.pt \
  -d data_960s_200f_5400_300_hybrid_closest
```

It times batch-1 forward calls in alternating contiguous blocks per artifact, reports mean/median/std/p95/p99
and throughput, compares their file sizes, and writes a Markdown report plus a PNG/PDF plot to
`test_results/inference_bench/`. ONNX paths default to the checkpoint's sibling `.onnx` and
`_quant.onnx` files.

---

## 3. Evaluation and plotting

Both evaluation scripts report per-hop accuracy and end-to-end routing metrics. By default they use a
random 80/20 split and evaluate the validation subset; `--seed` seeds that split. `--eval-all` (alias
`--no-split`) evaluates every snapshot and disables the split. `--num-snaps` caps the evaluated
snapshots, and `--max-routes` limits the number of end-to-end routes simulated per snapshot
(default 100; `0` means all routes). `--eval-path-match` adds exact Global/Local Oracle path-match
metrics; without it, stretch is still reported.

`--loop-mode` controls how the packet walk handles path history:

| Mode | Visited-node penalty | Route termination | Loop metric |
| --- | --- | --- | --- |
| `off` | no | no | no |
| `observe` | no | no | yes |
| `avoid` | yes | no | yes |
| `terminate` | yes | yes | yes |

The default is `off`. `off` and `observe` keep routing stateless; `observe` additionally reports loop
events, and is the mode to use when evaluating a deployment that carries no visited-node state.

`--latency-device` selects the device used for model inference during the walk. `auto` (default) keeps
PyTorch on GPU when available; `cpu` forces single-threaded host inference. Per-hop call time is
diagnostic in-situ timing (it includes evaluator and runtime overhead), not the model's standalone
latency, so it is omitted from the results table unless `--report-call-time` is passed. When enabled,
the `Call Time` column is the median over hops after 10 warm-up calls; `verify_routing.py` prints the
median, mean and p95. ONNX models always receive CPU input tensors, even in `auto` mode. For the
inference latency to quote, use `benchmark_inference.py`.

### `verify_routing.py` — single model, full report

```bash
python ml_model/testing/verify_routing.py \
  -m checkpoints/student_256h_42ft.pt -d data_960s \
  --routing-mode full_ipa --max-routes 200 --seed 42 \
  --eval-path-match --loop-mode observe
```

Reports per-hop accuracy and call time, then end-to-end delivery, stretch against the Global Oracle
(global Dijkstra) and the Local Oracle (per-hop Dijkstra baseline), physical drops and TTL exhaustion.
`--eval-path-match` adds exact path-match rates; loop metrics are reported when `--loop-mode` is not
`off`.

### `eval_all.py` — several models side by side

```bash
python ml_model/testing/eval_all.py \
  -d data_960s -m checkpoints/student_256h_42ft.pt onnx_out \
  --routing-mode loose_pif --max-routes 200 --seed 42 \
  --save-md test_results/comparison.md
```

Supports directory globs, keyword filtering (`--filter`, `--filter-any`), display names/renames, and
markdown report export with the exact command transcript.

By default the table reports routing metrics, artifact size and invocation counts. `--latency-benchmark`
adds isolated forward-pass latency measured on real feature vectors (batch 1, CPU, one thread,
warm-up excluded): `Latency` (median) and `Latency p95`. Graph models are reported as `N/A`. Tune the
protocol with `--latency-iterations`, `--latency-warmup` and `--latency-inputs`. `--report-call-time`
adds the in-situ call time instead (diagnostic only).

### `plot_results.py` — comparison charts

```bash
python ml_model/testing/plot_results.py \
  -f test_results/comparison.md \
  -m acc oracle_str deliv --format both
```

Metrics: `acc`, `inf_time` (in-situ call time, diagnostic), `latency` (isolated median), `latency_p95`
(isolated p95), `oracle_str` (Global Oracle stretch), `react_str` (Local Oracle stretch), `deliv`,
`oracle_match` (Global Oracle exact match), `react_match` (Local Oracle exact match), `loop_rate`,
`hops_per_route`, `total_invocs`, `phys_drop`, `ttl_exceed`. Run `--help` for the full table. Multiple
report files can be overlaid with `--combine`; output formats are `png`, `pdf`, `svg`, `html`, `both`
(PNG + HTML, default) or `all`, written to `test_results/plots/` unless `--output` is given. Charts
also support `--all-metrics`, keyword filtering, renaming and sorting.

### Comparing modes fairly

`--only-model-routes` keeps only the routes where the model was actually invoked. Use it to measure model
quality on the hard, failure-affected subset. For **cross-mode or cross-architecture comparisons**, run
all variants **without** that flag and with the **same** `--max-routes`, `--seed`, dataset and snapshot
count — otherwise table-only routes are excluded from some rows and included in others.

Note that stretch is only accumulated for successfully delivered routes, so it should always be read
next to the drop and delivery numbers.

---

## Artifacts and caches

| Path | Contents |
| --- | --- |
| `checkpoints/` | Trained teacher/student `.pt` files, grouped by dataset |
| `checkpoints/fixed_for_ppt/` | The teacher and seven students behind `test_results/fixed_for_ppt/` (32h, 64h, 128h, and 256h with 21/25/33/42 features), with `.pt`, `.onnx` and `_quant.onnx`; `failure_sweep/` holds the 360 s sweep teacher and 256h/42ft student |
| `onnx_out/` | Exported and quantized ONNX models |
| `test_results/` | Evaluation reports (`.md`) and charts (`.png`/`.html`), including `inference_bench/` |
| `test_results/fixed_for_ppt/` | Canonical thesis reports: destination strategy and case studies, 50/100/200-failure sweeps, failure mix and strategy, ISL strategy, loop modes, feature tiers, hidden widths, routing-mode comparison, teacher vs student, and performance |
| `scripts/` | Local helper wrappers for distillation/export/evaluation batches (hard-coded dataset and checkpoint paths) |
| `data*/`, `demo_data/` | Generated JSONL datasets and `pyg_cache_v2.pt` |
| `html_visualizations/` | Saved 3D route animations |

All artifacts and local helper scripts in these paths are git-ignored (`checkpoints/`, `onnx_out/`,
`test_results/`, `html_visualizations/`, `data/`, `scripts/*.sh`, and generated JSONL/HTML/model files).

---

## Design notes

- **One canonical port order.** The solver, dataset conversion, evaluation and interactive simulator all
  sort neighbours lexicographically by node ID. Changing that order invalidates every label.
- **Eight ports.** The model head has 8 outputs and the topology builder caps node degree at 8. Links on
  higher-degree nodes cannot be represented.
- **Failed links keep their ports.** Interface state vectors include failed links so that port indices
  stay aligned; only `edge_index` drops them.
- **DROP is not a class.** Records whose action is `DROP` are skipped during conversion.
- **`--normalize-scale` must match everywhere.** Training, evaluation and ONNX parity all need the same
  setting, because it changes the feature scale (and the cache filename).
- **Seeds.** Training and evaluation accept `--seed`, which controls the 80/20 snapshot split, model
  initialization and DataLoader shuffling. Use the same value in training and evaluation to select the
  same split. `--eval-all` evaluates all snapshots and disables splitting.
