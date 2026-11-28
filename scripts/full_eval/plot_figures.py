"""Publication-grade Matplotlib figure & Markdown table generator for full GPU scaling results.

Reads resumable JSONL result files produced by ``run_full_suite.py`` and emits
300-DPI PNG + SVG charts:
1. ``fig1_rl_parity.{png,svg}`` — Multi-triplet Base vs RL vs Verifier-Guided IS parity.
2. ``fig2_width_m_scaling.{png,svg}`` — Candidate width M scaling (accuracy + latency/slots).
3. ``fig3_stages_s_scaling.{png,svg}`` — Stage depth S scaling & P=1 -> P=2 Block-SMC jump.
4. ``fig4_tts_pareto.{png,svg}`` — Cross-method Pareto frontiers (latency & compute slots).
5. ``fig5_reward_distributions.{png,svg}`` — Correct vs incorrect reward separation & AUROC.
6. ``fig6_temp_sensitivity.{png,svg}`` — Temperature sweep on GPQA-Diamond.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "base": "#6B7280",
    "beam": "#0072B2",
    "bon": "#E69F00",
    "power": "#CC79A7",
    "is_vf": "#009E73",
    "is_rm": "#D55E00",
    "rl": "#56B4E9",
    "rl2": "#332288",
    "correct": "#009E73",
    "incorrect": "#D55E00",
}


def setup_style() -> None:
    plt = _plt()
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def load_jsonl_records(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return ``(records, arm_summaries_by_arm)`` deduplicating by ``(arm, problem_id)``."""
    records_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return [], {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        kind = row.get("kind")
        if kind == "record":
            records_by_key[(str(row["arm"]), str(row["problem_id"]))] = row
        elif kind == "arm_summary":
            summaries[str(row["arm"])] = row
    records = list(records_by_key.values())
    # Recompute exact summaries from records so partial/resumed runs are exact.
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[str(rec["arm"])].append(rec)
    for arm, items in grouped.items():
        n = len(items)
        c = sum(1 for x in items if x["correct"])
        prev = summaries.get(arm, {})
        summaries[arm] = {
            **prev,
            "arm": arm,
            "total": n,
            "correct": c,
            "accuracy": c / max(1, n),
            "mean_problem_wall_seconds": sum(float(x["wall_seconds"]) for x in items) / max(1, n),
            "total_forward_token_slots": sum(int(x["forward_token_slots"]) for x in items),
            "mean_forward_token_slots": sum(int(x["forward_token_slots"]) for x in items) / max(1, n),
            "total_flops": sum(int(x["flops"]) for x in items),
            "mean_generated_tokens": sum(int(x["generated_tokens"]) for x in items) / max(1, n),
        }
    return records, summaries


def compute_auroc(scores: list[float], labels: list[bool]) -> float:
    """Exact rank-based ROC-AUC (returns 0.5 when only one class is present)."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return 0.5
    arr = np.asarray(scores, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.int64)
    order = np.argsort(arr)
    sorted_s = arr[order]
    sorted_y = y_arr[order]
    # Average ranks for ties
    n = len(sorted_s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    n_pos = int(y_arr.sum())
    n_neg = n - n_pos
    rank_sum_pos = float(ranks[sorted_y == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _save(fig: Any, out_stem: Path) -> None:
    plt = _plt()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"))
    fig.savefig(out_stem.with_suffix(".svg"))
    plt.close(fig)


def plot_rl_parity(spec: list[dict[str, Any]], out_stem: Path) -> None:
    """Multi-triplet grouped bar chart: Base vs Verifier-Free IS vs Verifier IS vs BoN vs RL."""
    if not spec:
        return
    plt = _plt()
    n_panels = len(spec)
    cols = min(3, n_panels)
    rows = int(np.ceil(n_panels / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.0 * rows), squeeze=False)
    for idx, panel in enumerate(spec):
        ax = axes[idx // cols][idx % cols]
        labels = [item["label"] for item in panel["bars"]]
        values = [100.0 * float(item["accuracy"]) for item in panel["bars"]]
        colors = [PALETTE.get(item.get("color", "base"), "#4B5563") for item in panel["bars"]]
        x = np.arange(len(labels))
        bars = ax.bar(x, values, color=colors, width=0.62, edgecolor="#1F2937", linewidth=0.6)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(panel["title"])
        ymin = max(0.0, min(values) - 10.0)
        ymax = min(105.0, max(values) + 9.0)
        ax.set_ylim(ymin, ymax)
    for idx in range(n_panels, rows * cols):
        axes[idx // cols][idx % cols].axis("off")
    fig.suptitle("Base + Converged Multi-Stage IS vs. Domain RL Checkpoints", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out_stem)


def plot_scaling_curve(
    datasets_data: dict[str, list[dict[str, Any]]],
    *,
    x_key: str,
    x_label: str,
    title: str,
    out_stem: Path,
    highlight_x: float | None = None,
    highlight_note: str | None = None,
) -> None:
    """Two-panel scaling figure: Accuracy (%) and Relative Latency/Slots vs x_key."""
    if not datasets_data:
        return
    plt = _plt()
    n_ds = len(datasets_data)
    fig, axes = plt.subplots(2, n_ds, figsize=(5.2 * n_ds, 6.2), squeeze=False, sharex="col")
    for col, (ds_label, points) in enumerate(datasets_data.items()):
        pts = sorted(points, key=lambda p: p[x_key])
        xs = [p[x_key] for p in pts]
        accs = [100.0 * p["accuracy"] for p in pts]
        rel_lat = [p["rel_latency"] for p in pts]
        rel_slots = [p["rel_slots"] for p in pts]

        ax_top = axes[0][col]
        ax_top.plot(xs, accs, marker="o", linewidth=2.2, color=PALETTE["is_vf"], label="Converged IS")
        y_vals = list(accs)
        if "base_accuracy" in pts[0]:
            b_acc = 100.0 * pts[0]["base_accuracy"]
            ax_top.axhline(b_acc, linestyle=":", color=PALETTE["base"], linewidth=1.6, label="Base")
            y_vals.append(b_acc)
        y_lo, y_hi = min(y_vals), max(y_vals)
        y_span = max(1.0, y_hi - y_lo)
        ax_top.set_ylim(y_lo - 0.14 * y_span, y_hi + 0.22 * y_span)
        if highlight_x is not None:
            ax_top.axvline(highlight_x, linestyle="--", color=PALETTE["is_rm"], alpha=0.75, linewidth=1.3)
            if highlight_note:
                ax_top.text(
                    highlight_x + 0.12,
                    y_lo + 0.10 * y_span,
                    highlight_note,
                    color=PALETTE["is_rm"],
                    fontsize=8,
                    fontweight="bold",
                    bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 1.5},
                )
        for x, y in zip(xs, accs):
            ax_top.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax_top.set_title(ds_label)
        ax_top.set_ylabel("Accuracy (%)")
        ax_top.legend(loc="lower right")

        ax_bot = axes[1][col]
        ax_bot.plot(xs, rel_lat, marker="s", linewidth=2.0, color=PALETTE["beam"], label="Rel. Latency (× Base)")
        ax_bot.plot(xs, rel_slots, marker="^", linewidth=2.0, linestyle="--", color=PALETTE["bon"], label="Rel. Token Slots (× Base)")
        if highlight_x is not None:
            ax_bot.axvline(highlight_x, linestyle="--", color=PALETTE["is_rm"], alpha=0.75, linewidth=1.3)
        ax_bot.set_xlabel(x_label)
        ax_bot.set_ylabel("Relative Cost (× Base)")
        ax_bot.set_xticks(xs)
        ax_bot.legend(loc="upper left")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, out_stem)


def plot_pareto(datasets_curves: dict[str, dict[str, list[dict[str, Any]]]], out_stem: Path) -> None:
    """2xN Pareto frontier grid: Accuracy vs Rel. Latency (top) and Rel. Token Slots (bottom)."""
    if not datasets_curves:
        return
    plt = _plt()
    n_ds = len(datasets_curves)
    fig, axes = plt.subplots(2, n_ds, figsize=(5.6 * n_ds, 7.0), squeeze=False)
    style_map = {
        "Base": ("o", PALETTE["base"]),
        "Beam Search": ("s", PALETTE["beam"]),
        "Best-of-N": ("^", PALETTE["bon"]),
        "Power Sampling": ("D", PALETTE["power"]),
        "Converged IS": ("*", PALETTE["is_vf"]),
        "Converged IS (RM)": ("P", PALETTE["is_rm"]),
    }
    for col, (ds_label, methods) in enumerate(datasets_curves.items()):
        for row_idx, (cost_key, xlabel) in enumerate((
            ("rel_latency", "Relative Wall-Clock Latency (× Base)"),
            ("rel_slots", "Relative Forward Token Slots (× Base)"),
        )):
            ax = axes[row_idx][col]
            all_x, all_y = [], []
            for method_name, pts in methods.items():
                pts_s = sorted(pts, key=lambda p: p[cost_key])
                xs = [p[cost_key] for p in pts_s]
                ys = [100.0 * p["accuracy"] for p in pts_s]
                all_x.extend(xs)
                all_y.extend(ys)
                marker, color = style_map.get(method_name, ("o", "#374151"))
                ms = 10 if marker == "*" else 6.5
                ax.plot(xs, ys, marker=marker, markersize=ms, linewidth=2.0, color=color, label=method_name)
                offset_key = "offset_lat" if cost_key == "rel_latency" else "offset_slots"
                for p in pts_s:
                    if p.get("tag"):
                        dx, dy = p.get(offset_key, p.get("offset", (4, 5)))
                        ax.annotate(
                            p["tag"],
                            (p[cost_key], 100.0 * p["accuracy"]),
                            textcoords="offset points",
                            xytext=(dx, dy),
                            fontsize=7.5,
                        )
            if all_x and all_y:
                x_span = max(1.0, max(all_x) - min(all_x))
                y_span = max(1.0, max(all_y) - min(all_y))
                ax.set_xlim(min(all_x) - 0.06 * x_span, max(all_x) + 0.14 * x_span)
                ax.set_ylim(min(all_y) - 0.12 * y_span, max(all_y) + 0.16 * y_span)
            ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel("Accuracy (%)")
            if row_idx == 0:
                ax.set_title(ds_label)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=True, bbox_to_anchor=(0.5, 0.99), fontsize=8.8)
    fig.suptitle("Cross-Method Inference Scaling Pareto Frontier", fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    _save(fig, out_stem)


def plot_reward_distributions(
    pool_records_by_dataset: dict[str, list[dict[str, Any]]],
    out_stem: Path,
) -> dict[str, dict[str, float]]:
    """Plot stratified Correct vs Incorrect score histograms + AUROC for each reward signal."""
    auroc_table: dict[str, dict[str, float]] = {}
    if not pool_records_by_dataset:
        return auroc_table
    plt = _plt()
    reward_keys = [
        ("self_certainty", "Self-Certainty"),
        ("consilience", "Consilience"),
        ("vote", "Self-Consistency Vote"),
        ("neural", "Neural Verifier (PRM)"),
    ]
    ds_names = list(pool_records_by_dataset.keys())
    # Filter to reward keys actually present
    present_keys = [
        (k, lbl)
        for k, lbl in reward_keys
        if any(
            k in cand
            for recs in pool_records_by_dataset.values()
            for r in recs
            for cand in r.get("pool", [])
        )
    ]
    fig, axes = plt.subplots(len(ds_names), len(present_keys), figsize=(4.0 * len(present_keys), 3.3 * len(ds_names)), squeeze=False)
    for row_i, ds_name in enumerate(ds_names):
        auroc_table[ds_name] = {}
        recs = pool_records_by_dataset[ds_name]
        for col_i, (rkey, rlabel) in enumerate(present_keys):
            ax = axes[row_i][col_i]
            corr_key = "consilience_correct" if rkey == "consilience" else "correct"
            scores, labels = [], []
            within_aucs: list[float] = []
            for r in recs:
                ps, py = [], []
                for cand in r.get("pool", []):
                    if rkey in cand:
                        s_val = float(cand[rkey])
                        y_val = bool(cand.get(corr_key, cand["correct"]))
                        scores.append(s_val)
                        labels.append(y_val)
                        ps.append(s_val)
                        py.append(y_val)
                if any(py) and not all(py):
                    within_aucs.append(compute_auroc(ps, py))
            auroc = compute_auroc(scores, labels)
            within_mean = float(np.mean(within_aucs)) if within_aucs else 0.5
            auroc_table[ds_name][rkey] = round(auroc, 4)
            auroc_table[ds_name][f"{rkey}_within"] = round(within_mean, 4)
            pos = [s for s, y in zip(scores, labels) if y]
            neg = [s for s, y in zip(scores, labels) if not y]
            lo, hi = (min(scores), max(scores)) if scores else (0.0, 1.0)
            if hi <= lo:
                hi = lo + 1.0
            bins = np.linspace(lo, hi, 24)
            if neg:
                ax.hist(neg, bins=bins, density=True, alpha=0.50, color=PALETTE["incorrect"], label="Incorrect")
            if pos:
                ax.hist(pos, bins=bins, density=True, alpha=0.55, color=PALETTE["correct"], label="Correct")
            ax.set_title(f"{ds_name}: {rlabel}\nGlobal AUC = {auroc:.3f} | Within-Q = {within_mean:.3f}")
            ax.set_xlabel("Reward Score")
            if col_i == 0:
                ax.set_ylabel("Density")
            ax.legend(fontsize=7.5)
    fig.suptitle("Reward Score Separation: Correct vs. Incorrect Completions", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out_stem)
    return auroc_table


def plot_temp_sensitivity(points: list[dict[str, Any]], out_stem: Path) -> None:
    """Plot Base vs Converged IS Accuracy & Rel. Latency across sampling temperatures."""
    if not points:
        return
    plt = _plt()
    pts = sorted(points, key=lambda p: p["temperature"])
    ts = [p["temperature"] for p in pts]
    base_acc = [100.0 * p["base_accuracy"] for p in pts]
    is_acc = [100.0 * p["is_accuracy"] for p in pts]
    rel_lat = [p["rel_latency"] for p in pts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.0))
    ax1.fill_between(ts, base_acc, is_acc, color=PALETTE["is_vf"], alpha=0.10)
    ax1.plot(ts, base_acc, marker="o", linewidth=2.0, color=PALETTE["base"], label="Base")
    ax1.plot(ts, is_acc, marker="*", markersize=9, linewidth=2.2, color=PALETTE["is_vf"], label="Converged IS (8:2:4 SC)")
    for t, b, s in zip(ts, base_acc, is_acc):
        ax1.annotate(f"{s:.1f}%", (t, s), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold", color=PALETTE["is_vf"])
        ax1.annotate(f"{b:.1f}%", (t, b), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color=PALETTE["base"])
    lo_y = min(base_acc) - 2.4
    hi_y = max(is_acc) + 2.4
    ax1.set_ylim(lo_y, hi_y)
    ax1.set_xlabel("Sampling Temperature $T$")
    ax1.set_ylabel("GPQA-Diamond Accuracy (%)")
    ax1.set_title("Accuracy vs. Sampling Temperature")
    ax1.set_xticks(ts)
    ax1.legend(loc="center right", framealpha=0.92)

    ax2.plot(ts, rel_lat, marker="s", linewidth=2.0, color=PALETTE["beam"], label="IS Rel. Latency (× Base)")
    mean_lat = float(np.mean(rel_lat))
    ax2.axhline(mean_lat, color=PALETTE["base"], linestyle="--", linewidth=1.1, alpha=0.75, label=f"Mean ({mean_lat:.2f}×)")
    for t, r in zip(ts, rel_lat):
        ax2.annotate(f"{r:.2f}×", (t, r), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=PALETTE["beam"])
    ax2.set_ylim(max(0.0, min(rel_lat) - 1.5), max(rel_lat) + 1.5)
    ax2.set_xlabel("Sampling Temperature $T$")
    ax2.set_ylabel("Relative Wall-Clock Latency (× Base)")
    ax2.set_title("Latency Overhead vs. Sampling Temperature")
    ax2.set_xticks(ts)
    ax2.legend(loc="lower right", framealpha=0.92)
    fig.suptitle("Temperature Sensitivity on GPQA-Diamond (198 Questions)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save(fig, out_stem)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON manifest specifying figure inputs.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    setup_style()
    cfg = json.loads(args.manifest.read_text(encoding="utf-8"))
    out_summary: dict[str, Any] = {}
    if "rl_parity" in cfg:
        plot_rl_parity(cfg["rl_parity"], args.out_dir / "fig1_rl_parity")
        out_summary["fig1_rl_parity"] = True
    if "width_m" in cfg:
        plot_scaling_curve(
            cfg["width_m"],
            x_key="m",
            x_label="Candidate Width M",
            title="Scaling Candidate Width M (Fixed K=2, S=4)",
            out_stem=args.out_dir / "fig2_width_m_scaling",
        )
        out_summary["fig2_width_m_scaling"] = True
    if "stages_s" in cfg:
        plot_scaling_curve(
            cfg["stages_s"],
            x_key="s",
            x_label="Progressive Stage Depth S",
            title="Scaling Stage Depth S (Fixed M=8, K=2) & Auto Block-SMC",
            out_stem=args.out_dir / "fig3_stages_s_scaling",
            highlight_x=2.5,
            highlight_note="Auto P=2\nBlock-SMC",
        )
        out_summary["fig3_stages_s_scaling"] = True
    if "pareto" in cfg:
        plot_pareto(cfg["pareto"], args.out_dir / "fig4_tts_pareto")
        out_summary["fig4_tts_pareto"] = True
    if "reward_pools" in cfg:
        pools = {}
        for label, jpath in cfg["reward_pools"].items():
            recs, _ = load_jsonl_records(Path(jpath))
            pools[label] = [r for r in recs if "pool" in r]
        out_summary["auroc"] = plot_reward_distributions(pools, args.out_dir / "fig5_reward_distributions")
    if "temp_sensitivity" in cfg:
        plot_temp_sensitivity(cfg["temp_sensitivity"], args.out_dir / "fig6_temp_sensitivity")
        out_summary["fig6_temp_sensitivity"] = True
    print(json.dumps(out_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
