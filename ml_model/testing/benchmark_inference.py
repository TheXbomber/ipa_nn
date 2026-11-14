import argparse
import glob
import os
import sys
import time
from datetime import datetime

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ML_MODEL_DIR = os.path.dirname(SCRIPT_DIR)
PROJECT_ROOT = os.path.dirname(ML_MODEL_DIR)
SRC_DIR = os.path.join(ML_MODEL_DIR, "src")
for _p in (PROJECT_ROOT, ML_MODEL_DIR, SRC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _sibling(path: str, suffix: str) -> str:
    root, _ = os.path.splitext(path)
    return root + suffix


def load_pytorch_model(ckpt_path: str):
    import torch
    from src.student_model import MLPRouter

    state_dict = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(state_dict, dict) or "fc1.weight" not in state_dict:
        raise ValueError(f"'{ckpt_path}' is not a student MLP state dict.")

    in_features = int(state_dict["fc1.weight"].shape[1])
    hidden_dim = int(state_dict["fc1.weight"].shape[0])
    num_ports = int(state_dict["fc3.weight"].shape[0])
    use_norm = "norm.weight" in state_dict

    model = MLPRouter(
        in_features=in_features,
        hidden_dim=hidden_dim,
        num_ports=num_ports,
        use_norm=use_norm,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def open_onnx_session(path: str, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])


def load_inputs(data_dir: str, max_inputs: int):
    """Return (features float32 [N, F], labels int64 [N] or None, source string)."""
    import torch
    from torch.utils.data import DataLoader
    from src.dataset import SatelliteDataset, collate_snapshots

    path = data_dir
    if os.path.isdir(data_dir):
        candidates = sorted(glob.glob(os.path.join(data_dir, "*topology*.jsonl")))
        if not candidates:
            raise FileNotFoundError(f"No *topology*.jsonl file found in '{data_dir}'.")
        path = candidates[0]

    dataset = SatelliteDataset(path, verbose=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_snapshots)
    batch = next(iter(loader))
    x = batch.student_x.detach().cpu().numpy().astype(np.float32)
    y = batch.y.detach().cpu().numpy().astype(np.int64) if hasattr(batch, "y") else None
    if max_inputs and x.shape[0] > max_inputs:
        idx = np.linspace(0, x.shape[0] - 1, max_inputs).astype(int)
        x = x[idx]
        if y is not None:
            y = y[idx]
    return x, y, os.path.basename(path)


def synthetic_inputs(in_features: int, count: int = 256):
    rng = np.random.default_rng(42)
    return rng.uniform(-1.0, 1.0, size=(count, in_features)).astype(np.float32), None, "synthetic (uniform [-1, 1])"


def bench_backends(entries, iterations: int, warmup: int, blocks: int = 5):
    """Time each backend in short contiguous blocks, reheating between switches.

    Timing every call round-robin across backends keeps their weights fighting
    for cache: one backend's footprint evicts another's and inflates measured
    latency (about 2x for ONNX in practice). Here each backend runs a
    contiguous block after a short reheat, so its weights stay resident, while
    alternating blocks spreads slow clock drift across backends.
    """
    names = list(entries.keys())
    blocks = max(1, min(blocks, max(1, iterations)))
    per_block = iterations // blocks
    remainder = iterations % blocks
    warm_per_block = max(1, warmup // blocks) if warmup > 0 else 0

    timings = {name: [] for name in names}
    for b in range(blocks):
        count = per_block + (1 if b < remainder else 0)
        for name in names:
            fn = entries[name]["fn"]
            payloads = entries[name]["payloads"]
            for _ in range(warm_per_block):
                fn(payloads[0])
            for i in range(count):
                payload = payloads[i % len(payloads)]
                t0 = time.perf_counter()
                fn(payload)
                t1 = time.perf_counter()
                timings[name].append((t1 - t0) * 1e6)
    return timings


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "throughput": float(1e6 / np.mean(values)),
    }


def fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.2f} MB"
    return f"{n / 1024:.1f} KB"


def plot_results(latency, sizes, labels, out_png, out_pdf=None, speedups=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#4B5563", "#2F6DA3", "#C2410C"]
    fig, (ax_lat, ax_size) = plt.subplots(1, 2, figsize=(10.0, 3.9))

    names = list(latency.keys())
    xpos = np.arange(len(names))

    means = [latency[n]["median"] for n in names]
    p95 = [latency[n]["p95"] for n in names]
    bars = ax_lat.bar(xpos, means, width=0.55, color=colors[: len(names)], zorder=3)
    for bar, med, hi in zip(bars, means, p95):
        ax_lat.errorbar(
            bar.get_x() + bar.get_width() / 2,
            med,
            yerr=[[0.0], [max(hi - med, 1e-3)]],
            fmt="none",
            ecolor="black",
            elinewidth=1.0,
            capsize=3.5,
            capthick=1.0,
            zorder=4,
        )
        ax_lat.text(
            bar.get_x() + bar.get_width() / 2,
            hi * 1.10,
            f"{med:.0f} µs",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax_lat.set_yscale("log")
    tick_labels = []
    for n in names:
        text = labels.get(n, n)
        if speedups and n in speedups and speedups[n] > 1.02:
            text += f"\n{speedups[n]:.1f}× faster"
        tick_labels.append(text)
    ax_lat.set_xticks(xpos, tick_labels, fontsize=10)
    ax_lat.set_ylabel("Per-inference latency (µs, log scale)", fontsize=10)
    ax_lat.set_title("Latency (median, whisker = p95)", fontsize=11)
    ax_lat.grid(axis="y", color="#D1D5DB", linewidth=0.6, zorder=0)
    ax_lat.set_ylim(min(means) / 4.0, max(p95) * 3.2)
    for spine in ("top", "right"):
        ax_lat.spines[spine].set_visible(False)

    snames = list(sizes.keys())
    sval = [sizes[n] / 1024.0 for n in snames]
    spos = np.arange(len(snames))
    sbars = ax_size.bar(
        spos, sval, width=0.55, color=[colors[i] for i in range(len(snames))], zorder=3
    )
    base = sizes["ONNX FP32"]
    for bar, val, nm in zip(sbars, sval, snames):
        ax_size.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.03,
            f"{val:.0f} KB\n{100.0 * sizes[nm] / base:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax_size.set_xticks(spos, [labels.get(n, n) for n in snames], fontsize=10)
    ax_size.set_ylabel("Artifact size (KB)", fontsize=10)
    ax_size.set_title("Model size (share of ONNX FP32)", fontsize=11)
    ax_size.grid(axis="y", color="#D1D5DB", linewidth=0.6, zorder=0)
    ax_size.set_ylim(0, max(sval) * 1.35)
    for spine in ("top", "right"):
        ax_size.spines[spine].set_visible(False)

    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=300)
    if out_pdf:
        fig.savefig(out_pdf)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Microbenchmark PyTorch vs ONNX FP32 vs ONNX INT8 inference latency and model size.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "example:\n"
            "  python ml_model/testing/benchmark_inference.py \\\n"
            "    -i checkpoints/run/st_256h_42ft.pt --data data_960s_200f_5400_300_hybrid_closest\n"
        ),
    )
    parser.add_argument("--checkpoint", "-i", required=True, help="PyTorch student checkpoint (.pt).")
    parser.add_argument("--onnx", "-ox", default=None, help="FP32 ONNX file (default: sibling '<checkpoint>.onnx').")
    parser.add_argument("--quant-onnx", "-oq", default=None, help="INT8 ONNX file (default: sibling '<checkpoint>_quant.onnx').")
    parser.add_argument("--data", "-d", default=None, help="Dataset directory/file for realistic inputs and parity check.")
    parser.add_argument("--iterations", "-n", type=int, default=2000, help="Timed inference calls per backend (default: 2000).")
    parser.add_argument("--warmup", type=int, default=200, help="Warm-up calls per backend (default: 200).")
    parser.add_argument("--threads", type=int, default=1, help="Threads per backend (default: 1).")
    parser.add_argument("--max-inputs", type=int, default=256, help="Distinct input vectors used for timing (default: 256).")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: test_results/inference_bench).")
    parser.add_argument("--save-md", default=None, help="Report path (default: <out-dir>/<stem>_bench.md).")
    parser.add_argument("--save-plot", default=None, help="Plot path (default: <out-dir>/<stem>_bench.png).")
    parser.add_argument("--no-plot", action="store_true", help="Skip plot generation.")
    args = parser.parse_args()

    import torch
    import onnxruntime as ort

    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    ckpt = os.path.abspath(args.checkpoint)
    onnx_fp32 = os.path.abspath(args.onnx) if args.onnx else _sibling(ckpt, ".onnx")
    onnx_int8 = os.path.abspath(args.quant_onnx) if args.quant_onnx else _sibling(ckpt, "_quant.onnx")

    for p in (ckpt, onnx_fp32, onnx_int8):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing '{p}'. Export it first with:\n"
                f"  python ml_model/training/export_onnx.py -i {ckpt}"
            )

    stem = os.path.splitext(os.path.basename(ckpt))[0]
    out_dir = os.path.abspath(args.out_dir or os.path.join(PROJECT_ROOT, "test_results", "inference_bench"))
    md_path = os.path.abspath(args.save_md) if args.save_md else os.path.join(out_dir, f"{stem}_bench.md")
    png_path = os.path.abspath(args.save_plot) if args.save_plot else os.path.join(out_dir, f"{stem}_bench.png")
    pdf_path = os.path.splitext(png_path)[0] + ".pdf"

    pytorch_model = load_pytorch_model(ckpt)
    sess_fp32 = open_onnx_session(onnx_fp32, args.threads)
    sess_int8 = open_onnx_session(onnx_int8, args.threads)

    in_name = sess_fp32.get_inputs()[0].name
    out_name = sess_fp32.get_outputs()[0].name
    in_features = sess_fp32.get_inputs()[0].shape[1]

    if args.data:
        x_all, y_all, input_source = load_inputs(args.data, args.max_inputs)
    else:
        x_all, y_all, input_source = synthetic_inputs(in_features)
    if x_all.shape[1] != in_features:
        raise ValueError(f"Model expects {in_features} features, dataset provides {x_all.shape[1]}.")

    def run_pt_batch(x):
        with torch.inference_mode():
            return pytorch_model(torch.from_numpy(x)).numpy()

    def run_fp32_batch(x):
        return sess_fp32.run([out_name], {in_name: x})[0]

    def run_int8_batch(x):
        return sess_int8.run([out_name], {in_name: x})[0]

    # ---- numerical parity on the full input batch -------------------------
    logits_pt = run_pt_batch(x_all)
    logits_fp32 = run_fp32_batch(x_all)
    logits_int8 = run_int8_batch(x_all)
    pred_pt = logits_pt.argmax(axis=1)
    pred_fp32 = logits_fp32.argmax(axis=1)
    pred_int8 = logits_int8.argmax(axis=1)

    parity = {
        "ONNX FP32": {
            "agree": float((pred_fp32 == pred_pt).mean() * 100.0),
            "mae": float(np.abs(logits_fp32 - logits_pt).mean()),
            "max": float(np.abs(logits_fp32 - logits_pt).max()),
        },
        "ONNX INT8": {
            "agree": float((pred_int8 == pred_pt).mean() * 100.0),
            "mae": float(np.abs(logits_int8 - logits_pt).mean()),
            "max": float(np.abs(logits_int8 - logits_pt).max()),
        },
    }
    acc = {}
    if y_all is not None:
        acc["PyTorch FP32"] = float((pred_pt == y_all).mean() * 100.0)
        acc["ONNX FP32"] = float((pred_fp32 == y_all).mean() * 100.0)
        acc["ONNX INT8"] = float((pred_int8 == y_all).mean() * 100.0)

    # ---- size -------------------------------------------------------------
    n_params = sum(p.numel() for p in pytorch_model.parameters())
    sizes = {
        "PyTorch FP32": os.path.getsize(ckpt),
        "ONNX FP32": os.path.getsize(onnx_fp32),
        "ONNX INT8": os.path.getsize(onnx_int8),
    }

    # ---- latency ----------------------------------------------------------
    pt_forward = pytorch_model

    rows_np = [x_all[i:i + 1] for i in range(x_all.shape[0])]
    rows_pt = [torch.from_numpy(r) for r in rows_np]

    entries = {
        "PyTorch FP32": {"fn": pt_forward, "payloads": rows_pt},
        "ONNX FP32": {"fn": run_fp32_batch, "payloads": rows_np},
        "ONNX INT8": {"fn": run_int8_batch, "payloads": rows_np},
    }
    with torch.inference_mode():
        timings = bench_backends(entries, args.iterations, args.warmup)
    lat = {name: stats(v) for name, v in timings.items()}

    labels = {"PyTorch FP32": "PyTorch\nFP32", "ONNX FP32": "ONNX\nFP32", "ONNX INT8": "ONNX\nINT8"}

    speedups = {n: lat["PyTorch FP32"]["median"] / lat[n]["median"] for n in lat}
    if not args.no_plot:
        plot_results(lat, sizes, labels, png_path, pdf_path, speedups=speedups)

    # ---- report -----------------------------------------------------------
    base_lat = lat["PyTorch FP32"]["median"]
    lines = []
    lines.append(f"# Inference Benchmark — `{stem}`\n")
    lines.append(f"- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **Checkpoint**: `{ckpt}`")
    lines.append(f"- **FP32 ONNX**: `{onnx_fp32}`")
    lines.append(f"- **INT8 ONNX**: `{onnx_int8}`")
    lines.append(f"- **Inputs**: {x_all.shape[0]} vectors from {input_source}")
    lines.append(f"- **Batch size**: 1 (one packet decision per call)")
    lines.append(f"- **Threads per backend**: {args.threads} (ONNX Runtime sequential execution)")
    lines.append(f"- **Iterations**: {args.iterations} timed calls per backend, {args.warmup} warm-up calls")
    lines.append(f"- **ONNX Runtime**: {ort.__version__} | **PyTorch**: {torch.__version__}")
    lines.append("")
    lines.append("## Model")
    lines.append("")
    lines.append(f"- Parameters: **{n_params:,}**")
    lines.append(f"- Input features: {in_features}, hidden dim: {pytorch_model.fc1.out_features}, output ports: {pytorch_model.fc3.out_features}")
    lines.append(f"- LayerNorm: {'yes' if pytorch_model.use_norm else 'no'}")
    lines.append("")
    lines.append("## Artifact size")
    lines.append("")
    lines.append("| Artifact | File | Size | vs PyTorch | vs ONNX FP32 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    for name in ("PyTorch FP32", "ONNX FP32", "ONNX INT8"):
        p = {"PyTorch FP32": ckpt, "ONNX FP32": onnx_fp32, "ONNX INT8": onnx_int8}[name]
        lines.append(
            f"| {name} | `{os.path.basename(p)}` | {fmt_bytes(sizes[name])} | "
            f"{100.0 * sizes[name] / sizes['PyTorch FP32']:.1f}% | "
            f"{100.0 * sizes[name] / sizes['ONNX FP32']:.1f}% |"
        )
    lines.append("")
    lines.append(f"Quantization reduces the ONNX artifact from {fmt_bytes(sizes['ONNX FP32'])} "
                 f"to {fmt_bytes(sizes['ONNX INT8'])} ({100.0 * sizes['ONNX INT8'] / sizes['ONNX FP32']:.1f}% of FP32).")
    lines.append("")
    lines.append("## Latency (batch = 1)")
    lines.append("")
    lines.append("| Backend | Mean | Median | Std | p95 | p99 | Min | Max | Throughput | vs PyTorch (median) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in ("PyTorch FP32", "ONNX FP32", "ONNX INT8"):
        s = lat[name]
        lines.append(
            f"| {name} | {s['mean']:.1f} µs | {s['median']:.1f} µs | {s['std']:.1f} µs | "
            f"{s['p95']:.1f} µs | {s['p99']:.1f} µs | {s['min']:.1f} µs | {s['max']:.1f} µs | "
            f"{s['throughput']:,.0f} inf/s | {base_lat / s['median']:.2f}× |"
        )
    lines.append("")
    lines.append("## Numerical parity (same inputs, batch run)")
    lines.append("")
    if y_all is not None:
        lines.append("| Backend | Top-1 accuracy | Top-1 agreement with PyTorch | Mean abs logit error | Max abs logit error |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        lines.append(f"| PyTorch FP32 | {acc['PyTorch FP32']:.2f}% | — | — | — |")
        for name in ("ONNX FP32", "ONNX INT8"):
            p = parity[name]
            lines.append(
                f"| {name} | {acc[name]:.2f}% | {p['agree']:.2f}% | {p['mae']:.5f} | {p['max']:.5f} |"
            )
    else:
        lines.append("| Backend | Top-1 agreement with PyTorch | Mean abs logit error | Max abs logit error |")
        lines.append("| :--- | ---: | ---: | ---: |")
        for name in ("ONNX FP32", "ONNX INT8"):
            p = parity[name]
            lines.append(f"| {name} | {p['agree']:.2f}% | {p['mae']:.5f} | {p['max']:.5f} |")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Timings cover the forward pass only: feature extraction and host-side tensor marshalling are excluded.")
    lines.append("- Each backend runs contiguous blocks after a reheat, so its weights stay in cache; blocks alternate across backends to spread clock drift.")
    lines.append("- ONNX INT8 uses dynamic post-training quantization (`QuantType.QInt8`); activations are quantized at run time.")
    lines.append("- `.pt` size includes PyTorch pickle metadata; `.onnx` size includes the serialized graph, not only the weights.")
    lines.append("")
    cmd = " ".join(["python3", os.path.relpath(__file__, PROJECT_ROOT)] + sys.argv[1:])
    lines.append(f"**Command**: `{cmd}`")
    lines.append("")

    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    print(f"Report: {md_path}")
    if not args.no_plot:
        print(f"Plot:   {png_path}")


if __name__ == "__main__":
    main()
