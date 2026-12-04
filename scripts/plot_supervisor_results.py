"""
plot_supervisor_results.py
--------------------------
Read a supervisor JSONL log and produce three publication-quality figures:

  1. timeline.png   — per-frame timeline with three subplots:
                       (a) DKL(z_content) with tau_c threshold + ODD shading
                       (b) DKL(z_weather) with tau_w threshold + NOT_GOOD shading
                       (c) Branch B flag count per frame

  2. distributions.png — score distribution histograms:
                       (a) DKL(z_content): IN_ODD vs OUTSIDE_ODD frames
                       (b) Branch B Mahalanobis: flagged vs not-flagged detections

  3. summary.png    — text table with per-run statistics

Usage
-----
  python scripts/plot_supervisor_results.py \\
      --jsonl outputs/supervisor/supervisor_myvideo.jsonl \\
      --output-dir outputs/supervisor/plots

  # Overlay multiple runs for comparison (distributions only)
  python scripts/plot_supervisor_results.py \\
      --jsonl run1.jsonl run2.jsonl \\
      --labels "Urban dry" "Highway wet" \\
      --output-dir outputs/supervisor/plots
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless rendering
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Plot SOTIF supervisor JSONL results"
    )
    p.add_argument(
        "--jsonl", nargs="+", required=True,
        help="One or more supervisor_*.jsonl files"
    )
    p.add_argument(
        "--labels", nargs="+",
        help="Display label per JSONL (defaults to filename stem)"
    )
    p.add_argument(
        "--output-dir", default="outputs/supervisor/plots",
        help="Directory to save plots (default: outputs/supervisor/plots)"
    )
    p.add_argument(
        "--dpi", type=int, default=150,
        help="Figure DPI (default 150)"
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> List[dict]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_series(records: List[dict]) -> dict:
    """
    Extract flat numpy arrays from a list of supervisor records.

    Returns
    -------
    dict with keys:
        frame_ids, timestamps
        dkl_c, dkl_w, tau_c, tau_w
        odd_flags       : 1=OUTSIDE_ODD, 0=IN_ODD, NaN=UNKNOWN
        env_flags       : 1=NOT_GOOD,    0=GOOD,   NaN=UNKNOWN
        wx_classes      : list of str
        b_flag_counts   : int per frame
        b_scores        : flat array of all Mahalanobis scores
        b_flagged       : flat bool array matching b_scores
    """
    frame_ids    = []
    timestamps   = []
    dkl_c_vals   = []
    dkl_w_vals   = []
    tau_c_vals   = []
    tau_w_vals   = []
    odd_flags    = []
    env_flags    = []
    wx_classes   = []
    b_flag_counts= []
    b_scores_all = []
    b_flagged_all= []

    for r in records:
        frame_ids.append(r["frame_id"])
        timestamps.append(r["timestamp"])

        ba = r.get("branch_a", {})
        dkl_c = ba.get("content_anomaly_score")
        dkl_w = ba.get("weather_score")
        dkl_c_vals.append(float(dkl_c) if dkl_c is not None else np.nan)
        dkl_w_vals.append(float(dkl_w) if dkl_w is not None else np.nan)
        tau_c_vals.append(float(ba.get("content_threshold", np.nan)))
        tau_w_vals.append(float(ba.get("weather_threshold", np.nan)))

        odd = ba.get("odd_status", "UNKNOWN")
        odd_flags.append(1 if odd == "OUTSIDE_ODD" else (0 if odd == "IN_ODD" else np.nan))
        env = ba.get("environment_status", "UNKNOWN")
        env_flags.append(1 if env == "NOT_GOOD" else (0 if env == "GOOD" else np.nan))
        wx_classes.append(ba.get("weather_class", "UNKNOWN"))

        bb = r.get("branch_b", {})
        b_flag_counts.append(int(bb.get("persons_flagged", 0)))
        for obj in bb.get("objects", []):
            b_scores_all.append(float(obj["branch_b_score"]))
            b_flagged_all.append(bool(obj["branch_b_flagged"]))

    return {
        "frame_ids":     np.array(frame_ids),
        "timestamps":    np.array(timestamps),
        "dkl_c":         np.array(dkl_c_vals),
        "dkl_w":         np.array(dkl_w_vals),
        "tau_c":         np.nanmean(tau_c_vals) if tau_c_vals else np.nan,
        "tau_w":         np.nanmean(tau_w_vals) if tau_w_vals else np.nan,
        "odd_flags":     np.array(odd_flags, dtype=float),
        "env_flags":     np.array(env_flags, dtype=float),
        "wx_classes":    wx_classes,
        "b_flag_counts": np.array(b_flag_counts),
        "b_scores":      np.array(b_scores_all),
        "b_flagged":     b_flagged_all,
    }


# ---------------------------------------------------------------------------
# Plot 1 — Timeline
# ---------------------------------------------------------------------------

def plot_timeline(series: dict, label: str, out_path: Path, dpi: int) -> None:
    """Three-subplot timeline for a single run."""
    ts   = series["timestamps"]
    x    = ts if ts[-1] > 0 else series["frame_ids"]
    xlab = "Time (s)" if ts[-1] > 0 else "Frame"

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    fig.suptitle(f"SOTIF Supervisor Timeline — {label}", fontsize=13, y=0.98)

    # ── (a) DKL(z_content) ────────────────────────────────────────────────────
    ax = axes[0]
    tau_c = series["tau_c"]
    ax.plot(x, series["dkl_c"], color="#2196F3", lw=0.8, label="DKL(z_content)")
    ax.axhline(tau_c, color="#F44336", lw=1.2, ls="--", label=f"τ_c={tau_c:.2f}")
    # Shade OUTSIDE_ODD regions
    _shade_regions(ax, x, series["odd_flags"], color="#F44336", alpha=0.12,
                   label="OUTSIDE_ODD")
    ax.set_ylabel("DKL(z_content)", fontsize=9)
    ax.set_title("Branch A — Domain / ODD Monitor", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, lw=0.3, alpha=0.5)

    # ── (b) DKL(z_weather) ────────────────────────────────────────────────────
    ax = axes[1]
    tau_w = series["tau_w"]
    ax.plot(x, series["dkl_w"], color="#4CAF50", lw=0.8, label="DKL(z_weather)")
    ax.axhline(tau_w, color="#FF9800", lw=1.2, ls="--", label=f"τ_w={tau_w:.2f}")
    _shade_regions(ax, x, series["env_flags"], color="#FF9800", alpha=0.12,
                   label="NOT_GOOD weather")
    ax.set_ylabel("DKL(z_weather)", fontsize=9)
    ax.set_title("Branch A — Weather / Environment Monitor", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, lw=0.3, alpha=0.5)

    # ── (c) Branch B flag count per frame ─────────────────────────────────────
    ax = axes[2]
    ax.bar(x, series["b_flag_counts"], color="#E91E63", width=0.8*np.diff(x).mean() if len(x)>1 else 1,
           label="Flagged persons / frame")
    ax.set_ylabel("Flagged detections", fontsize=9)
    ax.set_xlabel(xlab, fontsize=9)
    ax.set_title("Branch B — Object-Level Anomaly Flags", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, lw=0.3, alpha=0.5, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Timeline saved: {out_path}")


def _shade_regions(ax, x, flags, color, alpha, label):
    """Shade contiguous regions where flags==1."""
    if len(x) < 2:
        return
    in_region = False
    start = None
    patched = False
    for i, f in enumerate(flags):
        if f == 1 and not in_region:
            in_region = True
            start = x[i]
        elif f != 1 and in_region:
            ax.axvspan(start, x[i], color=color, alpha=alpha,
                       label=label if not patched else "_nolegend_")
            patched = True
            in_region = False
    if in_region:
        ax.axvspan(start, x[-1], color=color, alpha=alpha,
                   label=label if not patched else "_nolegend_")


# ---------------------------------------------------------------------------
# Plot 2 — Score Distributions
# ---------------------------------------------------------------------------

def plot_distributions(
    all_series: List[dict],
    labels: List[str],
    out_path: Path,
    dpi: int,
) -> None:
    """
    Two-panel histogram comparing DKL_c and Branch B Mahalanobis distributions
    across all provided runs.  Each run gets its own colour.
    """
    n_runs = len(all_series)
    colors = plt.cm.tab10(np.linspace(0, 0.9, n_runs))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("SOTIF Supervisor — Score Distributions", fontsize=13)

    # ── DKL(z_content) ────────────────────────────────────────────────────────
    ax = axes[0]
    for s, lbl, col in zip(all_series, labels, colors):
        dkl_c = s["dkl_c"]
        valid  = dkl_c[~np.isnan(dkl_c)]
        if len(valid) == 0:
            continue
        ax.hist(valid, bins=40, alpha=0.5, color=col, label=lbl, density=True)
        ax.axvline(s["tau_c"], color=col, lw=1.5, ls="--",
                   label=f"τ_c={s['tau_c']:.2f} ({lbl})")
    ax.set_xlabel("DKL(z_content)", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.set_title("Domain ODD Score Distribution", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, lw=0.3, alpha=0.5)

    # ── Branch B Mahalanobis ─────────────────────────────────────────────────
    ax = axes[1]
    for s, lbl, col in zip(all_series, labels, colors):
        scores  = s["b_scores"]
        flagged = s["b_flagged"]
        if len(scores) == 0:
            continue
        normal_scores  = scores[~flagged]
        flagged_scores = scores[flagged]
        # Normal (not flagged)
        if len(normal_scores) > 0:
            ax.hist(normal_scores, bins=40, alpha=0.4, color=col,
                    label=f"{lbl} — normal ({len(normal_scores)})", density=True)
        # Flagged
        if len(flagged_scores) > 0:
            ax.hist(flagged_scores, bins=20, alpha=0.7, color=col,
                    hatch="//", label=f"{lbl} — flagged ({len(flagged_scores)})",
                    density=True, edgecolor=col)
        # Threshold
        if len(all_series) == 1 and len(scores) > 0:
            thr = float(np.nanmean([
                obj["branch_b_threshold"]
                for r in _loaded_records  # injected below
                for obj in r.get("branch_b", {}).get("objects", [])
            ] or [0]))
            if thr > 0:
                ax.axvline(thr, color=col, lw=1.5, ls="--",
                           label=f"threshold={thr:.2f}")
    ax.set_xlabel("Mahalanobis distance", fontsize=9)
    ax.set_ylabel("Density", fontsize=9)
    ax.set_title("Branch B Score Distribution", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, lw=0.3, alpha=0.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Distributions saved: {out_path}")


# ---------------------------------------------------------------------------
# Plot 3 — Summary table
# ---------------------------------------------------------------------------

def plot_summary(
    all_series: List[dict],
    labels: List[str],
    out_path: Path,
    dpi: int,
) -> None:
    rows = []
    col_headers = [
        "Scenario", "Frames",
        "OUTSIDE_ODD (%)", "NOT_GOOD (%)",
        "Persons det.", "B-flags", "Flag rate (%)",
    ]

    for s, lbl in zip(all_series, labels):
        n = len(s["frame_ids"])
        ood_pct  = 100 * float(np.nansum(s["odd_flags"] == 1)) / max(n, 1)
        env_pct  = 100 * float(np.nansum(s["env_flags"] == 1)) / max(n, 1)
        n_det    = int(len(s["b_scores"]))
        n_flag   = int(np.sum(s["b_flagged"]))
        flag_pct = 100 * n_flag / max(n_det, 1)

        rows.append([
            lbl, str(n),
            f"{ood_pct:.1f}%", f"{env_pct:.1f}%",
            str(n_det), str(n_flag), f"{flag_pct:.1f}%",
        ])

    fig, ax = plt.subplots(figsize=(13, 1 + 0.55 * len(rows)))
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=col_headers,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.6)
    # Header styling
    for col_idx in range(len(col_headers)):
        tbl[(0, col_idx)].set_facecolor("#37474F")
        tbl[(0, col_idx)].set_text_props(color="white", fontweight="bold")

    fig.suptitle("SOTIF Supervisor — Run Summary", fontsize=13, y=0.98)
    plt.tight_layout()
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Summary table saved: {out_path}")

    # Also print to stdout
    print("\n" + "=" * 80)
    print("  SOTIF Supervisor Summary")
    print("=" * 80)
    header_fmt = "{:<24} {:>7} {:>16} {:>14} {:>12} {:>9} {:>12}"
    print(header_fmt.format(*col_headers))
    print("-" * 80)
    for row in rows:
        print(header_fmt.format(*row))
    print("=" * 80)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

_loaded_records: List[dict] = []  # injected for threshold lookup in distributions

def main() -> None:
    global _loaded_records
    args = parse_args()

    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_paths = [Path(j).expanduser() for j in args.jsonl]
    labels = args.labels or [p.stem for p in jsonl_paths]
    if len(labels) < len(jsonl_paths):
        labels += [p.stem for p in jsonl_paths[len(labels):]]

    all_records = [load_jsonl(p) for p in jsonl_paths]
    all_series  = [extract_series(r) for r in all_records]

    # Inject for threshold lookup in distributions plot
    _loaded_records = all_records[0] if all_records else []

    stem = jsonl_paths[0].stem.replace("supervisor_", "")

    # Timeline — first run only (or one per run)
    for records, series, lbl in zip(all_records, all_series, labels):
        tl_stem = lbl.lower().replace(" ", "_")
        plot_timeline(series, lbl,
                      out_dir / f"timeline_{tl_stem}.png", args.dpi)

    # Distributions — all runs overlaid
    plot_distributions(all_series, labels,
                       out_dir / "distributions.png", args.dpi)

    # Summary table
    plot_summary(all_series, labels,
                 out_dir / "summary.png", args.dpi)


if __name__ == "__main__":
    main()
