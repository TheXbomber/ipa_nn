import os
import sys
import argparse

_SAFE_SHELL_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_@%+=:,./-"
)

def _shell_quote(arg: str) -> str:
    """Quotes one argv entry for a copy-pasteable command transcript."""
    if arg and all(c in _SAFE_SHELL_CHARS for c in arg):
        return arg
    escaped = (
        arg.replace("\\", "\\\\")
           .replace('"', '\\"')
           .replace("$", "\\$")
           .replace("`", "\\`")
    )
    return f'"{escaped}"'

def main():
    parser = argparse.ArgumentParser(
        description="Batch Evaluate Multiple Student MLP & Teacher GCN Models for Hop-by-Hop & End-to-End Routing.",
        epilog=(
            "examples:\n"
            "  # Compare a student and a teacher on the same route set.\n"
            "  python eval_all.py -d data_960s -m checkpoints/st.pt checkpoints/tc.pt --routing-mode loose_pif --max-routes 200 --seed 42 --save-md test_results/compare.md\n"
            "\n"
            "  # Sweep every checkpoint in a directory, keeping only .onnx files.\n"
            "  python eval_all.py -d data_960s -m onnx_out --filter .onnx --routing-mode full_ipa --seed 42\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    dataset_group = parser.add_argument_group("dataset")
    models_group = parser.add_argument_group("models")
    routing_group = parser.add_argument_group("routing")
    eval_group = parser.add_argument_group("evaluation")
    output_group = parser.add_argument_group("output")

    dataset_group.add_argument("--dir", "--data", "--dataset", "-d", type=str, nargs="+", required=True, help="Space-separated directories or file paths containing dataset files.")
    dataset_group.add_argument("--num-snaps", type=int, default=None, help="Maximum number of snapshots to evaluate (default: None for all snapshots).")
    dataset_group.add_argument("--eval-all", "--no-split", action="store_true", default=False, help="Evaluate every snapshot in the dataset instead of a random 80/20 validation subset.")
    dataset_group.add_argument("--no-cache", action="store_true", default=False, help="Disable reading/writing fast disk cache (pyg_cache_v2.pt) and re-parse raw JSONL files.")

    models_group.add_argument("--models", "-m", type=str, nargs="+", required=True, help="Space-separated paths to model checkpoints (.pt) or directories containing .pt checkpoints.")
    models_group.add_argument("--filter-models", "--filter", type=str, nargs="+", default=None, help="Filter to only evaluate models containing these keywords (default: ALL keywords must match, e.g. --filter 42ft st_ .onnx).")
    models_group.add_argument("--filter-any", "--filter-or", action="store_true", default=False, help="Match models containing ANY of the filter keywords instead of ALL (OR logic).")

    routing_group.add_argument("--routing-mode", "--mode", type=str, default="loose_pif", choices=["loose_pif", "strict_pif", "full_ipa"], help="Routing mode: 'loose_pif' (table-first, return to table after failure), 'strict_pif' (table-first, stick to model after failure), 'full_ipa' (always use model).")
    routing_group.add_argument("--max-hops", "--ttl", type=int, default=100, help="Maximum TTL/hops for packet walk simulation (default: 100).")
    routing_group.add_argument("--target-destination", "--target-dst", type=str, default=None, help="Target a specific destination node ID (e.g. 'Sydney', 'Tokyo'). If set or auto-detected, end-to-end evaluation will target this destination.")
    routing_group.add_argument("--loop-mode", type=str, default="off", choices=["off", "observe", "avoid", "terminate"], help="Loop handling: 'off' = stateless (no path history, no loop metric; default), 'observe' = stateless routing with loop metrics, 'avoid' = visited-node logit penalty, 'terminate' = penalty plus route termination.")
    routing_group.add_argument("--detect-loops", action="store_true", default=False, help=argparse.SUPPRESS)

    eval_group.add_argument("--seed", type=int, default=None, help="Optional random seed for validation dataset split (default: None for random unseeded split).")
    eval_group.add_argument("--max-routes", type=int, default=100, help="Maximum routes per snapshot to simulate (default: 100, set 0 for all routes)")
    eval_group.add_argument("--only-model-routes", "--eval-model-only", action="store_true", help="Only evaluate routes where the model decision was used at least once (excludes pure table routes).")
    eval_group.add_argument("--eval-path-match", "--eval-path-matches", "--path-match", action="store_true", default=False, help="Evaluate exact path match against the Global Oracle and Local Oracle baselines (default: False / disabled). Path stretch is always computed.")
    eval_group.add_argument("--normalize-scale", action="store_true", help="Use scale-invariant normalized features to evaluate constellations of different sizes (default: False, uses legacy scale).")
    eval_group.add_argument("--latency-device", type=str, default="auto", choices=["auto", "cpu"], help="Device used for model inference: 'auto' (GPU if available) or 'cpu' (host-side; comparable PyTorch vs ONNX per-hop latency; default: auto).")
    eval_group.add_argument("--report-call-time", action="store_true", default=False, help="Include the in-situ per-hop model call time in the results table. Diagnostic only: it includes evaluator and runtime overhead, so it is not the model's standalone inference latency (default: False).")
    eval_group.add_argument("--latency-benchmark", action="store_true", default=False, help="Measure isolated forward-pass latency (batch 1, CPU, one thread, warm-up excluded) for student MLP / ONNX routers and add Latency and Latency p95 columns. Graph models are reported as N/A (default: False).")
    eval_group.add_argument("--latency-iterations", type=int, default=2000, help="Timed forward passes per model for --latency-benchmark (default: 2000).")
    eval_group.add_argument("--latency-warmup", type=int, default=200, help="Warm-up forward passes per model for --latency-benchmark (default: 200).")
    eval_group.add_argument("--latency-inputs", type=int, default=256, help="Number of real feature vectors used for --latency-benchmark (default: 256).")

    output_group.add_argument("--model-names", "--names", "--labels", type=str, nargs="+", default=None, help="Custom display names for models. Can be positional (1:1 matching model count) or key=value / key:value pairs (e.g. --names 'PyTorch FP32' 'ONNX INT8' or --names 'st_closest=Student' 'tc_closest=Teacher').")
    output_group.add_argument("--rename", type=str, nargs="+", default=None, help="Rename models using key=value or key:value mappings (e.g. --rename 'closest=Baseline' 'norm=LayerNorm').")
    output_group.add_argument("--save", "--save-md", "--save-output", "--output-md", "-o", dest="save_md", type=str, nargs="?", const="test_results/eval_results.md", default=None, help="Save evaluation results as a formatted markdown (.md) table. Can specify a filepath or defaults to 'test_results/eval_results.md'.")
    args = parser.parse_args()

    if args.detect_loops:
        args.loop_mode = "terminate"

    import torch
    import io
    import glob
    import re
    import copy
    import math
    import statistics
    import time
    import numpy as np
    from torch.utils.data import DataLoader

    def natural_sort_key(s: str):
        return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    ml_model_dir = os.path.dirname(script_dir)
    project_root = os.path.dirname(ml_model_dir)
    src_dir = os.path.join(ml_model_dir, "src")

    for p in [project_root, ml_model_dir, src_dir, script_dir]:
        if p not in sys.path:
            sys.path.insert(0, p)

    try:
        from src.student_model import MLPRouter
        from src.model import GCNRouter, ResGATRouter
        from src.dataset import SatelliteDataset, collate_snapshots
        from src.onnx_wrapper import ONNXRouterWrapper
        from verify_routing import verify_dataset_routing
    except ImportError:
        from student_model import MLPRouter
        from model import GCNRouter, ResGATRouter
        from dataset import SatelliteDataset, collate_snapshots
        from onnx_wrapper import ONNXRouterWrapper
        from verify_routing import verify_dataset_routing

    force_cpu = args.latency_device == 'cpu'
    device = torch.device('cpu' if force_cpu or not torch.cuda.is_available() else 'cuda')
    print(f"Loading dataset from '{args.dir}' on device {device}...", flush=True)
    if force_cpu:
        print("Latency device: forced CPU (host-side inference timing)", flush=True)
        torch.set_num_threads(1)
    latency_threads = 1 if (force_cpu or args.latency_benchmark) else None
    full_dataset = SatelliteDataset(topo_path_or_dir=args.dir, verbose=True, normalize_scale=args.normalize_scale, use_cache=not args.no_cache)
    if args.eval_all:
        val_dataset = full_dataset
        print(f"Evaluating all {len(full_dataset)} snapshot(s) (no train/validation split).", flush=True)
    else:
        if args.seed is None:
            print("Warning: no --seed provided; the 80/20 validation split is random and results will not be reproducible across invocations.", flush=True)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        generator = torch.Generator().manual_seed(args.seed) if args.seed is not None else None
        _, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size], generator=generator)
    if args.num_snaps is not None and args.num_snaps < len(val_dataset):
        val_dataset = torch.utils.data.Subset(val_dataset, range(args.num_snaps))
    loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_snapshots)

    def collect_latency_inputs(dataset, max_inputs: int):
        """Collect real per-hop student feature vectors for isolated timing."""
        chunks = []
        total = 0
        for i in range(len(dataset)):
            data = dataset[i]
            sx = getattr(data, "student_x", None)
            if sx is None or sx.numel() == 0:
                continue
            chunks.append(sx.detach().cpu().numpy().astype(np.float32))
            total += chunks[-1].shape[0]
            if total >= max_inputs:
                break
        if not chunks:
            return None
        return np.concatenate(chunks, axis=0)[:max_inputs]

    def benchmark_isolated_latency(model, inputs_np, iterations: int, warmup: int):
        """Median and p95 of isolated batch-1 forward passes (CPU, one thread)."""
        if inputs_np is None or not hasattr(model, "fc1"):
            return None
        in_features = int(getattr(model, "in_features", inputs_np.shape[1]))
        x_np = inputs_np[:, :in_features]
        n = x_np.shape[0]
        if n == 0:
            return None

        prev_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            if getattr(model, "onnx_path", None):
                session = model.session
                input_name = model.input_name
                output_name = model.output_name

                def call(idx):
                    session.run([output_name], {input_name: x_np[idx:idx + 1]})
            else:
                cpu_model = copy.deepcopy(model).to("cpu").eval()
                tensors = [torch.from_numpy(x_np[i:i + 1]) for i in range(n)]

                def call(idx):
                    cpu_model(tensors[idx])

            with torch.inference_mode():
                for i in range(warmup):
                    call(i % n)
                times = []
                for i in range(iterations):
                    t0 = time.perf_counter()
                    call(i % n)
                    times.append(time.perf_counter() - t0)
        finally:
            torch.set_num_threads(prev_threads)

        times.sort()
        median_us = statistics.median(times) * 1e6
        p95_us = times[min(len(times) - 1, math.ceil(0.95 * len(times)) - 1)] * 1e6
        return median_us, p95_us

    latency_inputs = collect_latency_inputs(full_dataset, args.latency_inputs) if args.latency_benchmark else None
    if args.latency_benchmark and latency_inputs is None:
        print("Warning: no student feature vectors found; --latency-benchmark will report N/A.", flush=True)

    model_paths = []
    inline_names = {}
    for m in args.models:
        custom_name = None
        target_path = m
        if "=" in m and not os.path.exists(m):
            part1, part2 = m.split("=", 1)
            part1_s = part1.strip()
            part2_s = part2.strip()
            if os.path.exists(part2_s) or glob.glob(part2_s):
                custom_name = part1_s
                target_path = part2_s
            elif os.path.exists(part1_s) or glob.glob(part1_s):
                custom_name = part2_s
                target_path = part1_s

        if os.path.isdir(target_path):
            found_models = sorted(
                glob.glob(os.path.join(target_path, "*.pt")) + glob.glob(os.path.join(target_path, "*.onnx")),
                key=natural_sort_key
            )
            if not found_models:
                print(f"Warning: No .pt or .onnx models found in directory '{target_path}'", flush=True)
            for p in found_models:
                model_paths.append(p)
                if custom_name:
                    inline_names[os.path.abspath(p)] = f"{custom_name} ({os.path.basename(p)})"
        else:
            matching = sorted(glob.glob(target_path), key=natural_sort_key)
            if matching:
                for p in matching:
                    model_paths.append(p)
                    if custom_name:
                        inline_names[os.path.abspath(p)] = custom_name
            else:
                model_paths.append(target_path)
                if custom_name:
                    inline_names[os.path.abspath(target_path)] = custom_name

    # Deduplicate while preserving order
    seen = set()
    deduped_models = []
    for p in model_paths:
        abs_p = os.path.abspath(p)
        if abs_p not in seen:
            seen.add(abs_p)
            deduped_models.append(p)
    model_paths = deduped_models

    # Apply keyword filter if specified
    if args.filter_models:
        raw_keywords = []
        for item in args.filter_models:
            raw_keywords.extend(item.strip().split())
        keywords = [k.lower() for k in raw_keywords if k.strip()]

        if args.filter_any:
            filtered = [p for p in model_paths if any(k in os.path.basename(p).lower() for k in keywords)]
        else:
            filtered = [p for p in model_paths if all(k in os.path.basename(p).lower() for k in keywords)]

        if not filtered:
            match_mode = "ANY" if args.filter_any else "ALL"
            print(f"Warning: No models matched {match_mode} filter keywords {keywords}. Evaluating all discovered models.", flush=True)
        else:
            match_mode = "ANY" if args.filter_any else "ALL"
            print(f"Applied {match_mode} filter {keywords}: selected {len(filtered)} / {len(model_paths)} models.", flush=True)
            for p in filtered:
                print(f"  -> {os.path.basename(p)}", flush=True)
            model_paths = filtered

    if not model_paths:
        print("Error: No valid model checkpoint files found to evaluate.", flush=True)
        return

    # Build final mapping of model path -> display name
    display_name_map = {}
    display_name_map.update(inline_names)

    rename_rules = {}
    if args.rename:
        for r in args.rename:
            if "=" in r:
                k, v = r.split("=", 1)
                rename_rules[k.strip()] = v.strip()
            elif ":" in r:
                k, v = r.split(":", 1)
                rename_rules[k.strip()] = v.strip()

    if args.model_names:
        is_mapping = any("=" in item or ":" in item for item in args.model_names)
        if is_mapping:
            for item in args.model_names:
                if "=" in item:
                    k, v = item.split("=", 1)
                    rename_rules[k.strip()] = v.strip()
                elif ":" in item:
                    k, v = item.split(":", 1)
                    rename_rules[k.strip()] = v.strip()
        else:
            if len(args.model_names) != len(model_paths):
                print(f"Notice: Provided {len(args.model_names)} custom name(s) for {len(model_paths)} model(s). Mapping positionally in order.", flush=True)
            for idx, p in enumerate(model_paths):
                if idx < len(args.model_names):
                    display_name_map[os.path.abspath(p)] = args.model_names[idx].strip()

    for p in model_paths:
        abs_p = os.path.abspath(p)
        base_name = os.path.basename(p)
        if abs_p not in display_name_map:
            for k, v in rename_rules.items():
                if k.lower() in base_name.lower() or k.lower() in p.lower():
                    display_name_map[abs_p] = v
                    break
        if abs_p not in display_name_map:
            display_name_map[abs_p] = base_name

    model_col_w = max(50, max((len(name) for name in display_name_map.values()), default=50) + 2)

    cols = [
        ('Model Checkpoint', model_col_w),
        ('Per-Hop Acc', 28),
    ]
    if args.latency_benchmark:
        cols.extend([
            ('Latency', 11),
            ('Latency p95', 13),
        ])
    if args.report_call_time:
        cols.append(('Call Time', 10))
    cols.extend([
        ('Size', 11),
        ('Model Invocs', 22),
        ('Reachable Deliv', 22),
        ('Global Str', 11),
        ('Local Str', 11),
    ])
    if args.eval_path_match:
        cols.extend([
            ('Global Match', 13),
            ('Local Match', 12),
        ])
    if args.loop_mode != "off":
        cols.append(('Loop Rate', 12))
    cols.extend([
        ('Phys Drop', 12),
        ('TTL Exceed', 12),
    ])

    header_line = " | ".join(f"{name:<{w}}" for name, w in cols)
    border_line = "=" * len(header_line)
    header_printed = False
    md_rows = []
    report_model_routes = None

    for ckpt_path in model_paths:
        if not os.path.exists(ckpt_path):
            print(f"{os.path.basename(ckpt_path):<40} | FILE NOT FOUND: '{ckpt_path}'", flush=True)
            continue
        size_kb = os.path.getsize(ckpt_path) / 1024.0
        
        if ckpt_path.endswith('.onnx'):
            model = ONNXRouterWrapper(ckpt_path, num_threads=latency_threads)
        else:
            state_dict = torch.load(ckpt_path, map_location=device)
            has_in_proj = 'in_proj.weight' in state_dict
            has_att = any('att' in k for k in state_dict)
            hop_features = 0
            if has_in_proj and 'classifier.0.weight' in state_dict:
                _hd = state_dict['in_proj.weight'].shape[0]
                hop_features = max(0, state_dict['classifier.0.weight'].shape[1] - _hd * 2 - 5)
            
            if has_in_proj and has_att:
                in_features = state_dict['in_proj.weight'].shape[1]
                hidden_dim = state_dict['in_proj.weight'].shape[0]
                num_ports = state_dict['classifier.3.weight'].shape[0] if 'classifier.3.weight' in state_dict else 8
                conv_indices = set(int(k.split('.')[1]) for k in state_dict if k.startswith('convs.') and '.' in k[6:])
                num_layers = len(conv_indices) if conv_indices else 6
                heads = 4
                for att_key in ['convs.0.att', 'convs.0.att_src']:
                    if att_key in state_dict:
                        att_tensor = state_dict[att_key]
                        heads = att_tensor.shape[1] if att_tensor.dim() > 1 else att_tensor.shape[0]
                        break
                model = ResGATRouter(in_features=in_features, hidden_dim=hidden_dim, heads=heads, num_layers=num_layers, num_ports=num_ports, hop_features=hop_features).to(device)
            elif has_in_proj:
                in_features = state_dict['in_proj.weight'].shape[1]
                hidden_dim = state_dict['in_proj.weight'].shape[0]
                num_ports = state_dict['classifier.3.weight'].shape[0] if 'classifier.3.weight' in state_dict else 8
                conv_indices = set(int(k.split('.')[1]) for k in state_dict if k.startswith('convs.') and '.' in k[6:])
                num_layers = len(conv_indices) if conv_indices else 6
                model = GCNRouter(in_features=in_features, hidden_dim=hidden_dim, num_layers=num_layers, num_ports=num_ports, hop_features=hop_features).to(device)
            else:
                hidden_dim = state_dict['fc1.weight'].shape[0] if 'fc1.weight' in state_dict else 64
                in_features = state_dict['fc1.weight'].shape[1] if 'fc1.weight' in state_dict else 42
                num_ports = state_dict['fc3.weight'].shape[0] if 'fc3.weight' in state_dict else 8
                has_norm = 'norm.weight' in state_dict
                model = MLPRouter(in_features=in_features, hidden_dim=hidden_dim, num_ports=num_ports, use_norm=has_norm).to(device)

            model.load_state_dict(state_dict)

        # Silence stdout of verify_dataset_routing to format clean table row
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            verify_dataset_routing(
                model, loader, device,
                max_hops=args.max_hops, max_degree=8,
                routing_mode=args.routing_mode,
                target_destination=args.target_destination,
                only_model_routes=args.only_model_routes,
                eval_path_match=args.eval_path_match,
                loop_mode=args.loop_mode,
                max_routes_per_snap=args.max_routes,
                use_cache=not args.no_cache
            )
            out = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout

        latency_stats = None
        if args.latency_benchmark:
            latency_stats = benchmark_isolated_latency(
                model, latency_inputs,
                iterations=args.latency_iterations,
                warmup=args.latency_warmup,
            )

        def extract_metric(out_text, key):
            lines = [line for line in out_text.splitlines() if key in line]
            if not lines:
                return "N/A"
            val = lines[0].split(":", 1)[1].strip()
            return val.replace("optimal shortest path", "").strip()

        acc = extract_metric(out, 'Per-Hop Decision Accuracy:')
        inf_time = "N/A"
        if args.report_call_time:
            inf_time = extract_metric(out, 'Median Per-Hop Call Time:')
            if inf_time == "N/A":
                inf_time = extract_metric(out, 'Median Per-Hop Inference Time:')
            if inf_time == "N/A":
                inf_time = extract_metric(out, 'Average Per-Hop Inference Time:')
            inf_time = inf_time.split('(')[0].strip()
        model_routes = extract_metric(out, 'Routes Using Model Decisions:')
        if report_model_routes is None:
            report_model_routes = model_routes
        model_invocs = extract_metric(out, 'Total Model Invocations:')
        reach_deliv = extract_metric(out, 'Reachable Path Delivery Rate:')
        
        oracle_match = extract_metric(out, 'Global Oracle Match:')
        if oracle_match == "N/A":
            oracle_match = extract_metric(out, 'Global Dijkstra (Oracle) Match:')
            if oracle_match == "N/A":
                oracle_match = extract_metric(out, 'Path Match Rate:')
            if oracle_match == "N/A":
                oracle_match = extract_metric(out, 'Exact Path Match Rate:')

        oracle_stretch = extract_metric(out, 'Global Oracle Stretch:')
        if oracle_stretch == "N/A":
            oracle_stretch = extract_metric(out, 'Global Dijkstra (Oracle) Stretch:')
        if oracle_stretch == "N/A":
            oracle_stretch = extract_metric(out, 'Average Path Stretch Factor:')

        react_match = extract_metric(out, 'Local Oracle Match:')
        if react_match == "N/A":
            react_match = extract_metric(out, 'Local Dijkstra (Reactive) Match:')
        react_stretch = extract_metric(out, 'Local Oracle Stretch:')
        if react_stretch == "N/A":
            react_stretch = extract_metric(out, 'Local Dijkstra (Reactive) Stretch:')

        loop = extract_metric(out, 'Routing Loop Rate:')
        drop = extract_metric(out, 'Physical Drop Rate:')
        if drop == "N/A":
            drop = extract_metric(out, 'Explicit Model DROP Rate:')
        ttl = extract_metric(out, 'TTL Exceeded Rate:')

        if not header_printed:
            if args.only_model_routes:
                print(f"\nRoutes Using Model Decisions: {report_model_routes} (Table-only routes excluded)")
                print(">>> FILTER ACTIVE: Evaluating ONLY routes where model decision was used <<<", flush=True)
            else:
                print(f"\nRoutes Using Model Decisions: {report_model_routes} (All simulated routes evaluated)", flush=True)

            print("\n" + border_line, flush=True)
            print(header_line, flush=True)
            print(border_line, flush=True)
            header_printed = True

        model_name = display_name_map.get(os.path.abspath(ckpt_path), os.path.basename(ckpt_path))
        row_vals = [
            (model_name, model_col_w),
            (acc, 28),
        ]
        if args.latency_benchmark:
            if latency_stats is not None:
                row_vals.extend([
                    (f"{latency_stats[0]:.2f} μs", 11),
                    (f"{latency_stats[1]:.2f} μs", 13),
                ])
            else:
                row_vals.extend([
                    ("N/A", 11),
                    ("N/A", 13),
                ])
        if args.report_call_time:
            row_vals.append((inf_time, 10))
        row_vals.extend([
            (f"{size_kb:.1f} KB", 11),
            (model_invocs, 22),
            (reach_deliv, 22),
            (oracle_stretch, 10),
            (react_stretch, 10),
        ])
        if args.eval_path_match:
            row_vals.extend([
                (oracle_match, 12),
                (react_match, 12),
            ])
        if args.loop_mode != "off":
            row_vals.append((loop, 12))
        row_vals.extend([
            (drop, 12),
            (ttl, 12),
        ])
        print(" | ".join(f"{val:<{w}}" for val, w in row_vals), flush=True)
        md_rows.append([val for val, _ in row_vals])

    if header_printed:
        print(border_line + "\n", flush=True)

    if args.save_md and header_printed:
        import datetime
        md_col_names = [name for name, _ in cols]
        md_align = [":---"] + [":---:"] * (len(md_col_names) - 1)
        
        target_info = f"`{args.target_destination}`" if args.target_destination else "All Available"
        filter_str = f"Only routes using model decisions ({report_model_routes})" if args.only_model_routes else "All simulated routes"
        cmd_parts = (["python3"] if sys.argv[0].endswith(".py") else []) + list(sys.argv)
        cmd_str = " ".join(_shell_quote(part) for part in cmd_parts)
        seed_str = f"`{args.seed}`" if args.seed is not None else "`None`"
        md_lines = [
            "# IPA Routing Batch Evaluation Report\n",
            f"- **Generated**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"- **Dataset(s)**: `{', '.join(args.dir) if isinstance(args.dir, list) else args.dir}`",
            f"- **Seed**: {seed_str}",
            *([f"- **Latency (isolated)**: batch 1, CPU, 1 thread, {args.latency_warmup} warm-up + {args.latency_iterations} timed calls, median / p95; models timed sequentially"] if args.latency_benchmark else []),
            *([f"- **Latency Device**: `{args.latency_device}`"] if args.report_call_time else []),
            f"- **Split**: {'All snapshots (no split)' if args.eval_all else '80/20 validation'}",
            f"- **Target Destination**: {target_info}",
            f"- **Routing Mode**: `{args.routing_mode}`",
            f"- **Filter**: {filter_str}",
            f"- **Loop Mode**: `{args.loop_mode}`",
            f"- **Scale Normalization**: {'Enabled' if args.normalize_scale else 'Disabled'}",
            f"- **Max Routes / Snapshot**: {args.max_routes if (args.max_routes and args.max_routes > 0) else 'Uncapped'}",
            f"- **Max Hops**: {args.max_hops}",
            f"- **Command**: `{cmd_str}`",
            "",
            "| " + " | ".join(md_col_names) + " |",
            "| " + " | ".join(md_align) + " |"
        ]
        for row in md_rows:
            formatted_row = [f"`{row[0]}`"] + row[1:]
            md_lines.append("| " + " | ".join(formatted_row) + " |")
        
        raw_out_path = args.save_md
        if os.path.dirname(raw_out_path) == "":
            raw_out_path = os.path.join("test_results", raw_out_path)
        md_out_path = os.path.abspath(raw_out_path)
        os.makedirs(os.path.dirname(md_out_path), exist_ok=True)
        with open(md_out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")
        print(f"Saved evaluation markdown report to: {md_out_path}\n", flush=True)

if __name__ == "__main__":
    main()
