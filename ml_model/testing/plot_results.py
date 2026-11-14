#!/usr/bin/env python3
"""
Graph Generation CLI for IPA Testing Reports.

Parses Markdown evaluation tables from `test_results/` and generates
publication-ready static plots (PNG, PDF, SVG via Matplotlib) and/or
interactive HTML charts (via Plotly).

Usage examples:
    # 1. Plot specific metrics (Accuracy & Stretch) as both PNG and HTML:
    python3 ml_model/testing/plot_results.py -f test_results/hidden_dim_comp_onnx_full_ipa.md -m acc oracle_str

    # 2. Plot all primary metrics for a report:
    python3 ml_model/testing/plot_results.py -f test_results/hidden_dim_comp_onnx_full_ipa.md --all-metrics

    # 3. Sort models by accuracy and export as PDF:
    python3 ml_model/testing/plot_results.py -f test_results/santiago_dataset_full_ipa.md -m acc oracle_str inf_time --sort-by acc --format pdf

    # 4. Compare specific models using a name filter:
    python3 ml_model/testing/plot_results.py -f test_results/hidden_dim_comp_onnx_full_ipa.md --filter 256h quant
"""

import os
import sys
import re
import argparse
from typing import List, Dict, Any, Optional
from collections import Counter

METRIC_DEFINITIONS = {
    "acc": {
        "aliases": ["acc", "accuracy", "per_hop_acc", "per-hop-acc"],
        "name": "Per-Hop Accuracy",
        "unit": "%",
        "higher_is_better": True,
        "format": "{:.2f}%"
    },
    "inf_time": {
        "aliases": ["inf_time", "inftime", "speed", "inf-time", "call_time", "call-time"],
        "name": "Per-Hop Call Time (in-situ)",
        "unit": "μs",
        "higher_is_better": False,
        "format": "{:.1f} μs"
    },
    "latency": {
        "aliases": ["latency", "isolated_latency", "isolated-latency", "forward_latency", "forward-latency", "fwd_latency"],
        "name": "Isolated Inference Latency (median)",
        "unit": "μs",
        "higher_is_better": False,
        "format": "{:.2f} μs"
    },
    "latency_p95": {
        "aliases": ["latency_p95", "latency-p95", "p95_latency", "p95-latency", "p95"],
        "name": "Isolated Inference Latency (p95)",
        "unit": "μs",
        "higher_is_better": False,
        "format": "{:.2f} μs"
    },
    "oracle_str": {
        "aliases": ["oracle_str", "oracle", "oracle_stretch", "oracle-str", "global_oracle", "global-oracle"],
        "name": "Global Oracle Path Stretch",
        "unit": "x",
        "higher_is_better": False,
        "format": "{:.3f}x"
    },
    "react_str": {
        "aliases": ["react_str", "reactive", "react_stretch", "react-str", "local_oracle", "local-oracle"],
        "name": "Local Oracle Path Stretch",
        "unit": "x",
        "higher_is_better": False,
        "format": "{:.3f}x"
    },
    "deliv": {
        "aliases": ["deliv", "delivery", "reachable_deliv", "reachable-deliv", "reachability"],
        "name": "Destination Delivery Rate",
        "unit": "%",
        "higher_is_better": True,
        "format": "{:.2f}%"
    },
    "oracle_match": {
        "aliases": ["oracle_match", "oracle-match", "oracle_path_match", "oracle-path-match", "global_match", "global-match"],
        "name": "Global Oracle Exact Path Match",
        "unit": "%",
        "higher_is_better": True,
        "format": "{:.2f}%"
    },
    "react_match": {
        "aliases": ["react_match", "react-match", "react_path_match", "reactive_match", "local_match", "local-match"],
        "name": "Local Oracle Exact Path Match",
        "unit": "%",
        "higher_is_better": True,
        "format": "{:.2f}%"
    },
    "loop_rate": {
        "aliases": ["loop_rate", "loop-rate", "loop", "loops", "routing_loop", "routing-loop"],
        "name": "Routing Loop Rate",
        "unit": "%",
        "higher_is_better": False,
        "format": "{:.2f}%"
    },
    "hops_per_route": {
        "aliases": ["hops", "hops_per_route", "hp/rt", "h/route", "invocs_per_route"],
        "name": "Average Invocations (Hops / Route)",
        "unit": "hops",
        "higher_is_better": False,
        "format": "{:.2f}"
    },
    "total_invocs": {
        "aliases": ["total_invocs", "invocs", "invocations", "total_model_invocs", "total-invocs"],
        "name": "Total Model Invocations",
        "unit": "hops",
        "higher_is_better": False,
        "format": "{:,.0f}"
    },
    "phys_drop": {
        "aliases": ["phys_drop", "drop", "physical_drop", "drops"],
        "name": "Physical Port Dead-End Drops",
        "unit": "%",
        "higher_is_better": False,
        "format": "{:.2f}%"
    },
    "ttl_exceed": {
        "aliases": ["ttl_exceed", "ttl", "ttl_exceeded", "ttl-exceed"],
        "name": "TTL Exceeded Rate",
        "unit": "%",
        "higher_is_better": False,
        "format": "{:.2f}%"
    }
}


def resolve_metric_key(user_input: str) -> Optional[str]:
    """Resolves a user-provided metric string or alias to a canonical key."""
    norm = user_input.strip().lower()
    for key, spec in METRIC_DEFINITIONS.items():
        if norm == key or norm in spec["aliases"]:
            return key
    return None


def parse_markdown_table(filepath: str) -> List[Dict[str, Any]]:
    """
    Parses an IPA evaluation markdown file and extracts model rows and metric values.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Report file '{filepath}' does not exist.")

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    table_rows = []
    header_found = False
    headers = []

    for line in lines:
        line_str = line.strip()
        if not line_str.startswith("|"):
            continue

        cols = [c.strip() for c in line_str.split("|")[1:-1]]
        if not cols:
            continue

        if not header_found:
            # Check if this line is the table header
            if "Model Checkpoint" in cols[0]:
                header_found = True
                headers = [h.strip() for h in cols]
            continue

        # Skip separator line (e.g. | :--- | :---: |)
        if all(re.match(r"^:?-+:?$", c) for c in cols):
            continue

        if len(cols) != len(headers):
            continue

        raw_row = dict(zip(headers, cols))
        model_name = raw_row.get("Model Checkpoint", "").replace("`", "").strip()
        if not model_name:
            continue

        parsed_metrics: Dict[str, Any] = {"model": model_name}

        for h, val in raw_row.items():
            h_norm = h.lower()
            val_clean = val.replace("`", "").strip()

            if "acc" in h_norm:
                # Format: "1251730 / 1526429 (82.00%)"
                pct_match = re.search(r"\((\d+\.?\d*)%\)", val_clean)
                if pct_match:
                    parsed_metrics["acc"] = float(pct_match.group(1))

            elif "latency" in h_norm and "p95" in h_norm:
                # Format: "20.78 μs"
                val_match = re.search(r"(\d+\.?\d*)", val_clean)
                if val_match:
                    parsed_metrics["latency_p95"] = float(val_match.group(1))

            elif "inf time" in h_norm or "call time" in h_norm or "inference latency" in h_norm:
                # Format: "297.23 μs"
                val_match = re.search(r"(\d+\.?\d*)", val_clean)
                if val_match:
                    parsed_metrics["inf_time"] = float(val_match.group(1))

            elif "latency" in h_norm:
                # Format: "16.24 μs"
                val_match = re.search(r"(\d+\.?\d*)", val_clean)
                if val_match:
                    parsed_metrics["latency"] = float(val_match.group(1))

            elif "invoc" in h_norm:
                # Format: "17726 (11.82 hp/rt)" or "17726 (11.82 h/route)"
                hp_match = re.search(r"\((\d+\.?\d*)\s*(?:hp/rt|h/route)\)", val_clean)
                if hp_match:
                    parsed_metrics["hops_per_route"] = float(hp_match.group(1))
                tot_match = re.search(r"^(\d+)", val_clean)
                if tot_match:
                    parsed_metrics["total_invocs"] = int(tot_match.group(1))

            elif "deliv" in h_norm or "reach" in h_norm:
                # Format: "1500 / 1500 (100.00%)"
                pct_match = re.search(r"\((\d+\.?\d*)%\)", val_clean)
                if pct_match:
                    parsed_metrics["deliv"] = float(pct_match.group(1))

            elif "oracle match" in h_norm or ("match" in h_norm and "global" in h_norm):
                # Format: "524 / 1000 (52.40%)" or "52.40%"
                pct_match = re.search(r"\((\d+\.?\d*)%\)", val_clean) or re.search(r"(\d+\.?\d*)%", val_clean)
                if pct_match:
                    parsed_metrics["oracle_match"] = float(pct_match.group(1))

            elif "react match" in h_norm or ("match" in h_norm and "local" in h_norm):
                # Format: "524 / 1000 (52.40%)" or "52.40%"
                pct_match = re.search(r"\((\d+\.?\d*)%\)", val_clean) or re.search(r"(\d+\.?\d*)%", val_clean)
                if pct_match:
                    parsed_metrics["react_match"] = float(pct_match.group(1))

            elif "react str" in h_norm or "local oracle" in h_norm or "local str" in h_norm:
                # Format: "1.285x"
                str_match = re.search(r"(\d+\.?\d*)x?", val_clean)
                if str_match:
                    parsed_metrics["react_str"] = float(str_match.group(1))

            elif "oracle str" in h_norm or "global oracle" in h_norm or "global str" in h_norm:
                # Format: "1.313x"
                str_match = re.search(r"(\d+\.?\d*)x?", val_clean)
                if str_match:
                    parsed_metrics["oracle_str"] = float(str_match.group(1))

            elif "loop" in h_norm:
                # Format: "0 (0.00%)" or "0.40% (4)" or "0.00%"
                pct_match = re.search(r"\((\d+\.?\d*)%\)", val_clean) or re.search(r"(\d+\.?\d*)%", val_clean)
                if pct_match:
                    parsed_metrics["loop_rate"] = float(pct_match.group(1))

            elif "phys drop" in h_norm:
                # Format: "0 (0.00%)"
                pct_match = re.search(r"\((\d+\.?\d*)%\)", val_clean)
                if pct_match:
                    parsed_metrics["phys_drop"] = float(pct_match.group(1))

            elif "ttl exceed" in h_norm:
                # Format: "0 (0.00%)"
                pct_match = re.search(r"\((\d+\.?\d*)%\)", val_clean)
                if pct_match:
                    parsed_metrics["ttl_exceed"] = float(pct_match.group(1))

        table_rows.append(parsed_metrics)

    return table_rows


def shorten_model_name(name: str) -> str:
    """Shortens lengthy model checkpoint names for clean graph labels."""
    cleaned = os.path.basename(name)
    cleaned = re.sub(r"^checkpoints/", "", cleaned)
    cleaned = re.sub(r"^onnx_out/", "", cleaned)
    return cleaned


def plot_with_matplotlib(
    data: List[Dict[str, Any]],
    metrics: List[str],
    output_path: str,
    title: str = "Model Comparison",
    xlabel: Optional[str] = None,
    dpi: int = 300
):
    """Generates a high-quality static plot using Matplotlib."""
    import matplotlib.pyplot as plt

    n_metrics = len(metrics)
    models = [d.get("display_name") or shorten_model_name(d["model"]) for d in data]

    # Setup aesthetic figure layout
    if n_metrics == 1:
        fig, axes = plt.subplots(1, 1, figsize=(max(8, len(models) * 0.9), 5.5))
        axes = [axes]
    elif n_metrics == 2:
        fig, axes = plt.subplots(1, 2, figsize=(max(12, len(models) * 1.4), 5.5))
    elif n_metrics <= 4:
        fig, axes = plt.subplots(2, 2, figsize=(max(14, len(models) * 1.2), 9))
        axes = axes.flatten()
    else:
        rows = (n_metrics + 2) // 3
        fig, axes = plt.subplots(rows, 3, figsize=(18, rows * 4.5))
        axes = axes.flatten()

    colors = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4", "#EF4444", "#64748B"]

    for i, metric in enumerate(metrics):
        ax = axes[i]
        spec = METRIC_DEFINITIONS.get(metric, {"name": metric, "unit": "", "format": "{}"})
        values = [d.get(metric, 0.0) for d in data]

        col = colors[i % len(colors)]
        bars = ax.bar(range(len(models)), values, color=col, width=0.62, edgecolor="#1E293B", linewidth=0.8, alpha=0.9)

        ax.set_title(f"{spec['name']} ({spec['unit']})" if spec["unit"] else spec["name"], fontsize=12, fontweight="bold", pad=10)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=35, ha="right", fontsize=9, fontweight="normal")
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=10, fontweight="bold", labelpad=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)

        # Dynamic y-axis scaling
        min_v = min(values) if values else 0.0
        max_v = max(values) if values else 1.0
        margin = (max_v - min_v) * 0.18 if (max_v - min_v) > 0 else 0.1
        if min_v >= 0 and metric in ["acc", "deliv"]:
            ax.set_ylim(max(0, min_v - margin * 1.5), min(100.5, max_v + margin))
        elif min_v >= 1.0 and "str" in metric:
            ax.set_ylim(max(0.9, min_v - margin), max_v + margin)
        else:
            ax.set_ylim(max(0, min_v - margin * 0.5), max_v + margin)

        # Annotate numbers on top of bars
        for bar, val in zip(bars, values):
            h = bar.get_height()
            formatted_val = spec["format"].format(val)
            ax.annotate(
                formatted_val,
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
                color="#0F172A"
            )

    # Hide extra unused subplots if any
    for j in range(n_metrics, len(axes)):
        fig.delaxes(axes[j])

    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.99)
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"📊 Saved static plot to: {output_path}")


def plot_with_plotly(
    data: List[Dict[str, Any]],
    metrics: List[str],
    output_path: str,
    title: str = "Model Comparison",
    xlabel: Optional[str] = None
):
    """Generates an interactive HTML plot using Plotly."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    n_metrics = len(metrics)
    models = [d.get("display_name") or shorten_model_name(d["model"]) for d in data]

    if n_metrics == 1:
        rows, cols = 1, 1
    elif n_metrics == 2:
        rows, cols = 1, 2
    elif n_metrics <= 4:
        rows, cols = 2, 2
    else:
        rows = (n_metrics + 2) // 3
        cols = 3

    subplot_titles = [f"{METRIC_DEFINITIONS[m]['name']} ({METRIC_DEFINITIONS[m]['unit']})" if METRIC_DEFINITIONS[m]['unit'] else METRIC_DEFINITIONS[m]['name'] for m in metrics]

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=subplot_titles,
        vertical_spacing=0.18,
        horizontal_spacing=0.08
    )

    colors = ["#2563EB", "#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4", "#EF4444", "#64748B"]

    for i, metric in enumerate(metrics):
        r = (i // cols) + 1
        c = (i % cols) + 1
        spec = METRIC_DEFINITIONS[metric]
        values = [d.get(metric, 0.0) for d in data]
        text_labels = [spec["format"].format(v) for v in values]

        bar = go.Bar(
            x=models,
            y=values,
            name=spec["name"],
            text=text_labels,
            textposition="outside",
            marker=dict(color=colors[i % len(colors)], line=dict(color="#1E293B", width=1)),
            showlegend=False,
            hovertemplate=f"<b>%{{x}}</b><br>{spec['name']}: %{{y}} {spec['unit']}<extra></extra>"
        )
        fig.add_trace(bar, row=r, col=c)

    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", font=dict(size=18, family="Arial")),
        template="plotly_white",
        height=max(480, rows * 360),
        margin=dict(t=80, b=100, l=60, r=40)
    )

    if xlabel:
        fig.update_xaxes(title_text=f"<b>{xlabel}</b>", tickangle=-35, tickfont=dict(size=10), title_font=dict(size=11, family="Arial"))
    else:
        fig.update_xaxes(tickangle=-35, tickfont=dict(size=10))

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.write_html(output_path, include_plotlyjs="cdn")
    print(f"🌐 Saved interactive HTML plot to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate comparison graphs (Matplotlib PNG/PDF and Plotly HTML) from IPA evaluation tables.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
  # Plot the default metric set from a single report.
  python plot_results.py -f test_results/closest/performance_full_ipa.md

  # Merge two reports into one comparison chart with custom model names.
  python plot_results.py -f a.md b.md --combine --names Student Teacher -o comparison.png

available metrics:
  acc             : Per-Hop Accuracy (%)
  inf_time        : Per-Hop Call Time, in-situ diagnostic (μs)
  latency         : Isolated Inference Latency, median (μs)
  latency_p95     : Isolated Inference Latency, p95 (μs)
  oracle_str      : Path Distance Stretch vs Global Oracle (x)
  react_str       : Path Distance Stretch vs Local Oracle (x)
  deliv           : Reachable Destination Delivery Rate (%)
  oracle_match    : Exact Path Match vs Global Oracle (%)
  react_match     : Exact Path Match vs Local Oracle (%)
  loop_rate       : Routing Loop Rate (%)
  hops_per_route  : Average Invocations (Hops per Route)
  total_invocs    : Total Model Invocations (raw count)
  phys_drop       : Physical Port Dead-End Drops (%)
  ttl_exceed      : TTL Exceeded Rate (%)
        """
    )

    input_group = parser.add_argument_group("input")
    models_group = parser.add_argument_group("models")
    metrics_group = parser.add_argument_group("metrics")
    output_group = parser.add_argument_group("output")
    chart_group = parser.add_argument_group("chart")

    input_group.add_argument("--file", "-f", type=str, nargs="+", required=True, help="Path(s) to markdown evaluation table (.md file(s)).")
    input_group.add_argument(
        "--combine", "--merge", action="store_true", default=False,
        help="Combine models from all specified markdown files into a single unified comparison plot (default: False)."
    )

    models_group.add_argument(
        "--filter-models", "--filter", type=str, nargs="+", default=None,
        help="Filter to include models containing these keywords (default: all keywords must match, e.g. --filter 42ft st_ .onnx)."
    )
    models_group.add_argument(
        "--filter-any", "--filter-or", action="store_true",
        help="Match models containing ANY of the filter keywords instead of ALL (OR logic)."
    )
    models_group.add_argument(
        "--model-names", "--names", "--labels", type=str, nargs="+", default=None,
        help="Custom display names for models on graphs. Can be positional (1:1 matching models in table) or key=value / key:value pairs (e.g. --names 'PyTorch FP32' 'ONNX INT8' or --names 'closest=Baseline' 'norm=LayerNorm')."
    )
    models_group.add_argument(
        "--rename", type=str, nargs="+", default=None,
        help="Rename models on graphs using key=value or key:value mappings (e.g. --rename 'closest=Baseline' 'norm=LayerNorm')."
    )

    metrics_group.add_argument(
        "--metrics", "-m", type=str, nargs="+", default=None,
        help="Space-separated list of metrics to plot (e.g., -m acc oracle_str latency). Defaults to ['acc', 'latency', 'oracle_str', 'deliv']."
    )
    metrics_group.add_argument("--all-metrics", "-a", action="store_true", help="Plot all available metrics in a grid (default: False).")

    output_group.add_argument(
        "--format", choices=["png", "pdf", "svg", "html", "both", "all"], default="both",
        help="Output format: 'both' (PNG + HTML, default), 'png', 'pdf', 'svg', 'html', or 'all'."
    )
    output_group.add_argument(
        "--output", "-o", type=str, default=None,
        help="Custom output filename or directory path (bare filenames default to test_results/plots/)."
    )

    chart_group.add_argument("--sort-by", type=str, default=None, help="Sort models by a metric before plotting (e.g. --sort-by acc or --sort-by oracle_str).")
    chart_group.add_argument("--sort-desc", action="store_true", help="Sort in descending order (default: ascending, except for acc/deliv where descending is standard).")
    chart_group.add_argument("--title", "-t", type=str, default=None, help="Custom chart title.")
    chart_group.add_argument(
        "--xlabel", "--x-label", type=str, default=None,
        help="Custom label for the X axis (e.g. --xlabel 'Model Architecture' or --xlabel 'Hidden Dimension')."
    )

    args = parser.parse_args()
    default_dir = "test_results/plots"

    def render_plot(plot_rows: List[Dict[str, Any]], base_out: str, chart_title: str):
        # 1. Filter models if specified
        if args.filter_models:
            raw_keywords = []
            for item in args.filter_models:
                raw_keywords.extend(item.strip().split())
            keywords = [k.lower() for k in raw_keywords if k.strip()]

            if args.filter_any:
                filtered = [r for r in plot_rows if any(k in r["model"].lower() for k in keywords)]
            else:
                filtered = [r for r in plot_rows if all(k in r["model"].lower() for k in keywords)]

            if not filtered:
                match_mode = "ANY" if args.filter_any else "ALL"
                print(f"Warning: No models matched {match_mode} filter keywords {keywords}. Using all models.")
            else:
                plot_rows = filtered

        if not plot_rows:
            print(f"No models left to plot for '{base_out}'.", file=sys.stderr)
            return

        # 2. Apply custom model names / rename rules if specified
        rename_rules = {}
        if args.rename:
            for r_rule in args.rename:
                if "=" in r_rule:
                    k, v = r_rule.split("=", 1)
                    rename_rules[k.strip()] = v.strip()
                elif ":" in r_rule:
                    k, v = r_rule.split(":", 1)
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
                if len(args.model_names) != len(plot_rows):
                    print(f"Notice: Provided {len(args.model_names)} custom name(s) for {len(plot_rows)} model(s). Mapping positionally in order.")
                for idx, row in enumerate(plot_rows):
                    if idx < len(args.model_names):
                        row["display_name"] = args.model_names[idx].strip()
                        row["model"] = args.model_names[idx].strip()

        if rename_rules:
            for row in plot_rows:
                curr_name = row.get("display_name") or row["model"]
                for k, v in rename_rules.items():
                    if k.lower() in curr_name.lower():
                        row["display_name"] = v
                        row["model"] = v
                        break

        # 3. Determine metrics to plot
        if args.all_metrics:
            chosen_metrics = list(METRIC_DEFINITIONS.keys())
        elif args.metrics:
            chosen_metrics = []
            for m in args.metrics:
                key = resolve_metric_key(m)
                if key:
                    if key not in chosen_metrics:
                        chosen_metrics.append(key)
                else:
                    print(f"Warning: Unrecognized metric '{m}'. Skipping. Valid metrics: {list(METRIC_DEFINITIONS.keys())}")
            if not chosen_metrics:
                print(f"Error: No valid metrics selected for '{base_out}'.", file=sys.stderr)
                return
        else:
            chosen_metrics = ["acc", "latency", "oracle_str", "deliv"]

        # Filter out metrics that are not present in the data
        valid_metrics = [m for m in chosen_metrics if any(m in r for r in plot_rows)]
        if not valid_metrics:
            print(f"Error: None of the selected metrics {chosen_metrics} were found for '{base_out}'.", file=sys.stderr)
            return

        # 4. Sort models if requested
        if args.sort_by:
            sort_key = resolve_metric_key(args.sort_by)
            if sort_key:
                higher_better = METRIC_DEFINITIONS[sort_key]["higher_is_better"]
                descending = args.sort_desc or (higher_better and not args.sort_desc)
                plot_rows.sort(key=lambda r: r.get(sort_key, 0.0), reverse=descending)
            else:
                print(f"Warning: Invalid sort metric '{args.sort_by}'.")

        # 5. Generate graphs based on chosen format
        fmt = args.format.lower()
        if fmt in ["png", "both", "all"]:
            plot_with_matplotlib(plot_rows, valid_metrics, f"{base_out}.png", title=chart_title, xlabel=args.xlabel)

        if fmt in ["pdf", "all"]:
            plot_with_matplotlib(plot_rows, valid_metrics, f"{base_out}.pdf", title=chart_title, xlabel=args.xlabel)

        if fmt in ["svg", "all"]:
            plot_with_matplotlib(plot_rows, valid_metrics, f"{base_out}.svg", title=chart_title, xlabel=args.xlabel)

        if fmt in ["html", "both", "all"]:
            plot_with_plotly(plot_rows, valid_metrics, f"{base_out}.html", title=chart_title, xlabel=args.xlabel)

    if args.combine:
        all_parsed = []
        for file_path in args.file:
            try:
                f_rows = parse_markdown_table(file_path)
            except Exception as e:
                print(f"Error parsing '{file_path}': {e}", file=sys.stderr)
                continue
            if not f_rows:
                print(f"No valid model rows found in '{file_path}'.", file=sys.stderr)
                continue
            file_tag = os.path.splitext(os.path.basename(file_path))[0]
            all_parsed.append((file_path, file_tag, f_rows))

        if not all_parsed:
            print("Error: No valid model data found across specified files.", file=sys.stderr)
            return

        # Check for duplicate model names across files
        model_counts = Counter(r["model"] for _, _, f_rows in all_parsed for r in f_rows)
        has_collisions = any(c > 1 for c in model_counts.values())

        combined_rows = []
        for _, file_tag, f_rows in all_parsed:
            for r in f_rows:
                r_copy = dict(r)
                if has_collisions and model_counts[r["model"]] > 1:
                    r_copy["model"] = f"{r['model']} [{file_tag}]"
                    r_copy["display_name"] = r_copy["model"]
                combined_rows.append(r_copy)

        if args.output:
            raw_out = args.output.strip()
            out_no_ext = os.path.splitext(raw_out)[0]
            if os.path.dirname(out_no_ext) == "":
                base_out = os.path.join(default_dir, out_no_ext)
            else:
                base_out = out_no_ext
        else:
            base_out = os.path.join(default_dir, "combined_comparison")

        chart_title = args.title or "IPA Multi-Report Evaluation Comparison"
        render_plot(combined_rows, base_out, chart_title)

    else:
        for file_path in args.file:
            try:
                rows = parse_markdown_table(file_path)
            except Exception as e:
                print(f"Error parsing '{file_path}': {e}", file=sys.stderr)
                continue

            if not rows:
                print(f"No valid model rows found in '{file_path}'.", file=sys.stderr)
                continue

            base_name = os.path.splitext(os.path.basename(file_path))[0]
            if args.output:
                raw_out = args.output.strip()
                if len(args.file) > 1 or os.path.isdir(raw_out) or raw_out.endswith("/") or raw_out.endswith("\\"):
                    out_dir = raw_out
                    base_out = os.path.join(out_dir, base_name)
                else:
                    out_no_ext = os.path.splitext(raw_out)[0]
                    if os.path.dirname(out_no_ext) == "":
                        base_out = os.path.join(default_dir, out_no_ext)
                    else:
                        base_out = out_no_ext
            else:
                base_out = os.path.join(default_dir, base_name)

            chart_title = args.title or f"IPA Evaluation Comparison: {base_name.replace('_', ' ').title()}"
            render_plot(rows, base_out, chart_title)


if __name__ == "__main__":
    main()
