"""Analyze monitor failures and export a multi-sheet Excel workbook.

Reads val_percentile_records.csv and produces:
  Sheet 1 — Summary          : overall counts, AUROC, threshold context
  Sheet 2 — Confusion Matrix : TP/FP/TN/FN broken down by match_label
  Sheet 3 — False Negatives  : every y_true=1 the monitor MISSED (flagged=0)
  Sheet 4 — False Positives  : every y_true=0 the monitor wrongly flagged
  Sheet 5 — Score Bins       : mahalanobis score distribution, correct vs incorrect
  Sheet 6 — Conf vs Maha     : confidence vs mahalanobis for each match_label

Usage
-----
    python scripts/analyze_monitor_failures.py
    python scripts/analyze_monitor_failures.py --records path/to/records.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from omegaconf import OmegaConf


# ── colour helpers ────────────────────────────────────────────────────────────
RED_FILL   = "FFC7CE"   # light red
GREEN_FILL = "C6EFCE"   # light green
YELLOW_FILL= "FFEB9C"   # light yellow
BLUE_FILL  = "BDD7EE"   # light blue
GREY_FILL  = "D9D9D9"

def _fill(ws, row, col, hex_color):
    from openpyxl.styles import PatternFill
    ws.cell(row=row, column=col).fill = PatternFill(
        fill_type="solid", fgColor=hex_color)

def _bold(ws, row, col):
    from openpyxl.styles import Font
    ws.cell(row=row, column=col).font = Font(bold=True)

def _autofit(ws):
    for col in ws.columns:
        max_len = max((len(str(c.value)) if c.value else 0) for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 50)

def _header_row(ws, row, values, fill=BLUE_FILL):
    from openpyxl.styles import PatternFill, Font, Alignment
    for col, v in enumerate(values, 1):
        cell = ws.cell(row=row, column=col, value=v)
        cell.fill = PatternFill(fill_type="solid", fgColor=fill)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center")


# ── AUROC (no sklearn) ────────────────────────────────────────────────────────
def _auroc(y_true, scores):
    y = np.asarray(y_true)
    s = np.asarray(scores)
    order = np.argsort(-s)
    y_s = y[order]
    n_pos = y.sum(); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tp = np.cumsum(y_s); fp = np.cumsum(1 - y_s)
    return float(np.trapz(tp / n_pos, fp / n_neg))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config",  default="configs/bdd100k_monitor.yaml")
    p.add_argument("--records", default="",
                   help="Path to val_percentile_records.csv (auto-resolved if empty)")
    p.add_argument("--output",  default="",
                   help="Output Excel path (default: evaluation/monitor_failure_analysis.xlsx)")
    return p.parse_args()


def main():
    args = parse_args()

    cfg = OmegaConf.load(str(PROJECT_ROOT / args.config))
    OmegaConf.resolve(cfg)

    records_csv = Path(args.records) if args.records else \
        Path(cfg.outputs.evaluation_dir) / "val_percentile_records.csv"
    if not records_csv.exists():
        raise FileNotFoundError(f"Records not found: {records_csv}\nRun Stage 13 first.")

    out_path = Path(args.output) if args.output else \
        Path(cfg.outputs.evaluation_dir) / "monitor_failure_analysis.xlsx"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(records_csv)
    threshold = df.loc[df["y_true"] == 0, "mahalanobis"].quantile(0.95)

    # ensure flagged column is bool-compatible
    df["flagged"] = df["flagged"].astype(float).fillna(0).astype(bool)

    # Derived columns
    df["outcome"] = "TN"   # correct, not flagged
    df.loc[(df["y_true"]==1) & (~df["flagged"]), "outcome"] = "FN"   # missed error
    df.loc[(df["y_true"]==1) &  (df["flagged"]), "outcome"] = "TP"   # caught error
    df.loc[(df["y_true"]==0) &  (df["flagged"]), "outcome"] = "FP"   # false alarm

    auroc_maha = _auroc(df["y_true"],  df["mahalanobis"])
    auroc_conf = _auroc(df["y_true"], -df["yolo_conf"])
    conf_n = (-df["yolo_conf"] - (-df["yolo_conf"]).mean()) / df["yolo_conf"].std()
    maha_n = (df["mahalanobis"] - df["mahalanobis"].mean()) / df["mahalanobis"].std()
    auroc_comb = _auroc(df["y_true"], conf_n + maha_n)

    print(f"Records : {len(df)}")
    print(f"AUROC mahalanobis : {auroc_maha:.4f}")
    print(f"AUROC confidence  : {auroc_conf:.4f}")
    print(f"AUROC combined    : {auroc_comb:.4f}")
    print(f"Writing → {out_path}")

    import openpyxl
    from openpyxl.styles import PatternFill, Font, Alignment
    from openpyxl.utils.dataframe import dataframe_to_rows

    wb = openpyxl.Workbook()

    # ── Sheet 1: Summary ──────────────────────────────────────────────────────
    ws = wb.active
    ws.title = "1_Summary"

    rows = [
        ("SOTIF MONITOR — FAILURE ANALYSIS", ""),
        ("", ""),
        ("OVERALL COUNTS", ""),
        ("Total predictions",          len(df)),
        ("  y=0  correct person",       int((df["y_true"]==0).sum())),
        ("  y=1  incorrect (to catch)", int((df["y_true"]==1).sum())),
        ("    └ wrong_class",           int((df["match_label"]=="wrong_class").sum())),
        ("    └ false_positive",        int((df["match_label"]=="false_positive").sum())),
        ("", ""),
        ("MONITOR OUTCOME", ""),
        ("TP — caught errors (flagged & y=1)",   int((df["outcome"]=="TP").sum())),
        ("FN — MISSED errors (not flagged & y=1)", int((df["outcome"]=="FN").sum())),
        ("TN — correct, not flagged",            int((df["outcome"]=="TN").sum())),
        ("FP — false alarm (flagged & y=0)",     int((df["outcome"]=="FP").sum())),
        ("", ""),
        ("DETECTION RATE per error type", ""),
        ("wrong_class caught",
         f"{int(((df['match_label']=='wrong_class') & df['flagged']).sum())} / "
         f"{int((df['match_label']=='wrong_class').sum())}  "
         f"({100*((df['match_label']=='wrong_class') & df['flagged']).mean():.1f}%)"),
        ("false_positive caught",
         f"{int(((df['match_label']=='false_positive') & df['flagged']).sum())} / "
         f"{int((df['match_label']=='false_positive').sum())}  "
         f"({100*((df['match_label']=='false_positive') & df['flagged']).mean():.1f}%)"),
        ("", ""),
        ("AUROC COMPARISON", ""),
        ("Mahalanobis only",            round(auroc_maha, 4)),
        ("YOLO confidence only",        round(auroc_conf, 4)),
        ("Combined (conf + maha)",      round(auroc_comb, 4)),
        ("", ""),
        ("THRESHOLD (p95 correct)",     round(threshold, 4)),
        ("Mean score — correct person", round(df[df["y_true"]==0]["mahalanobis"].mean(), 2)),
        ("Mean score — wrong_class",    round(df[df["match_label"]=="wrong_class"]["mahalanobis"].mean(), 2)),
        ("Mean score — false_positive", round(df[df["match_label"]=="false_positive"]["mahalanobis"].mean(), 2)),
        ("", ""),
        ("WHY SO MANY FALSE NEGATIVES?", ""),
        ("Threshold is p95 of CORRECT scores →",  round(threshold, 2)),
        ("wrong_class mean score →",
         round(df[df["match_label"]=="wrong_class"]["mahalanobis"].mean(), 2)),
        ("wrong_class scores BELOW threshold →",
         int(((df["match_label"]=="wrong_class") & (~df["flagged"])).sum())),
        ("These look like real persons to the monitor. YOLO confidence barely drops.",""),
        ("Mean YOLO conf — correct  →", round(df[df["y_true"]==0]["yolo_conf"].mean(), 3)),
        ("Mean YOLO conf — wrong_class →", round(df[df["match_label"]=="wrong_class"]["yolo_conf"].mean(), 3)),
    ]

    for r, (label, value) in enumerate(rows, 1):
        ws.cell(row=r, column=1, value=label)
        ws.cell(row=r, column=2, value=value)
        if label in ("OVERALL COUNTS", "MONITOR OUTCOME", "DETECTION RATE per error type",
                     "AUROC COMPARISON", "WHY SO MANY FALSE NEGATIVES?"):
            _fill(ws, r, 1, BLUE_FILL)
            _bold(ws, r, 1)
        if label == "SOTIF MONITOR — FAILURE ANALYSIS":
            ws.cell(row=r, column=1).font = Font(bold=True, size=14)
        if "MISSED" in label or "FN" in label:
            _fill(ws, r, 1, RED_FILL)
            _fill(ws, r, 2, RED_FILL)

    _autofit(ws)

    # ── Sheet 2: Confusion Matrix by match_label ──────────────────────────────
    ws2 = wb.create_sheet("2_Confusion_By_Label")
    _header_row(ws2, 1,
        ["match_label", "total", "TP (caught)", "FN (missed)", "catch_rate_%",
         "mean_conf", "mean_mahal", "conf<0.4_%", "mahal>threshold_%"])

    label_groups = ["correct_person", "wrong_class", "false_positive"]
    for r, lbl in enumerate(label_groups, 2):
        sub = df[df["match_label"] == lbl]
        is_error = lbl != "correct_person"
        tp  = int((sub["flagged"] & (sub["y_true"]==1)).sum()) if is_error else "-"
        fn  = int((~sub["flagged"] & (sub["y_true"]==1)).sum()) if is_error else "-"
        cr  = f"{100*sub['flagged'].mean():.1f}%" if is_error else "N/A"
        conf_low = f"{100*(sub['yolo_conf']<0.4).mean():.1f}%"
        maha_hi  = f"{100*(sub['mahalanobis']>threshold).mean():.1f}%"

        vals = [lbl, len(sub), tp, fn, cr,
                round(sub["yolo_conf"].mean(), 3),
                round(sub["mahalanobis"].mean(), 2),
                conf_low, maha_hi]
        for c, v in enumerate(vals, 1):
            ws2.cell(row=r, column=c, value=v)

        # colour FN red, correct green
        fill = GREEN_FILL if lbl == "correct_person" else (
               RED_FILL if lbl == "wrong_class" else YELLOW_FILL)
        for c in range(1, len(vals)+1):
            _fill(ws2, r, c, fill)

    _autofit(ws2)

    # ── Sheet 3: False Negatives (missed errors) ──────────────────────────────
    ws3 = wb.create_sheet("3_False_Negatives_MISSED")
    fn_df = df[(df["y_true"]==1) & (~df["flagged"])].copy()
    fn_df = fn_df.sort_values("mahalanobis", ascending=True)  # lowest score first = most missed
    fn_df["gap_to_threshold"] = threshold - fn_df["mahalanobis"]  # how far below threshold

    _header_row(ws3, 1, list(fn_df.columns))
    for r, row_data in enumerate(fn_df.itertuples(index=False), 2):
        for c, v in enumerate(row_data, 1):
            ws3.cell(row=r, column=c, value=v)
        # Highlight wrong_class rows darker red
        if fn_df.iloc[r-2]["match_label"] == "wrong_class":
            for c in range(1, len(fn_df.columns)+1):
                _fill(ws3, r, c, RED_FILL)
        else:
            for c in range(1, len(fn_df.columns)+1):
                _fill(ws3, r, c, YELLOW_FILL)

    ws3.cell(row=1, column=1).comment = None
    # Add a note row at top
    ws3.insert_rows(1)
    ws3.cell(row=1, column=1,
             value=f"FALSE NEGATIVES: {len(fn_df)} errors the monitor MISSED  "
                   f"(flagged=0 but y_true=1)  |  "
                   f"wrong_class={int((fn_df['match_label']=='wrong_class').sum())}  "
                   f"false_positive={int((fn_df['match_label']=='false_positive').sum())}  |  "
                   f"Sorted by mahalanobis ASC = most egregiously missed first")
    ws3.cell(row=1, column=1).font = Font(bold=True, color="9C0006")
    _autofit(ws3)

    # ── Sheet 4: False Positives (false alarms on correct detections) ─────────
    ws4 = wb.create_sheet("4_False_Positives_ALARMS")
    fp_df = df[(df["y_true"]==0) & (df["flagged"])].copy()
    fp_df = fp_df.sort_values("mahalanobis", ascending=False)

    _header_row(ws4, 1, list(fp_df.columns))
    for r, row_data in enumerate(fp_df.itertuples(index=False), 2):
        for c, v in enumerate(row_data, 1):
            ws4.cell(row=r, column=c, value=v)

    ws4.insert_rows(1)
    ws4.cell(row=1, column=1,
             value=f"FALSE POSITIVES: {len(fp_df)} correct detections the monitor wrongly flagged  "
                   f"|  Sorted by mahalanobis DESC = highest score first")
    ws4.cell(row=1, column=1).font = Font(bold=True, color="7030A0")
    _autofit(ws4)

    # ── Sheet 5: Score Distribution Bins ─────────────────────────────────────
    ws5 = wb.create_sheet("5_Score_Distribution")
    bins = list(range(40, 130, 5)) + [200]
    bin_labels = [f"{bins[i]}-{bins[i+1]}" for i in range(len(bins)-1)]

    correct  = df[df["y_true"]==0]["mahalanobis"]
    wc       = df[df["match_label"]=="wrong_class"]["mahalanobis"]
    fp_      = df[df["match_label"]=="false_positive"]["mahalanobis"]

    _header_row(ws5, 1,
        ["score_bin", "correct_person_n", "wrong_class_n", "false_positive_n",
         "correct_%", "wrong_class_%", "false_positive_%", "above_threshold"])

    for r, (lo, hi, lbl) in enumerate(zip(bins, bins[1:], bin_labels), 2):
        c_n  = int(((correct >= lo) & (correct < hi)).sum())
        wc_n = int(((wc     >= lo) & (wc     < hi)).sum())
        fp_n = int(((fp_    >= lo) & (fp_    < hi)).sum())
        c_p  = f"{100*c_n/max(len(correct),1):.1f}%"
        wc_p = f"{100*wc_n/max(len(wc),1):.1f}%"
        fp_p = f"{100*fp_n/max(len(fp_),1):.1f}%"
        above = "YES" if lo >= threshold else ("PARTIAL" if hi > threshold else "no")

        vals = [lbl, c_n, wc_n, fp_n, c_p, wc_p, fp_p, above]
        for col, v in enumerate(vals, 1):
            ws5.cell(row=r, column=col, value=v)

        if above == "YES":
            for col in range(1, len(vals)+1):
                _fill(ws5, r, col, RED_FILL)
        elif above == "PARTIAL":
            for col in range(1, len(vals)+1):
                _fill(ws5, r, col, YELLOW_FILL)

    # Threshold marker
    ws5.append([])
    ws5.append([f"Threshold = {threshold:.1f}  (p95 correct person scores)"])
    ws5.append(["Bins ABOVE threshold are flagged as anomalies"])
    ws5.append(["Key insight: wrong_class peak overlaps correct_person distribution"])
    _autofit(ws5)

    # ── Sheet 6: Per-image summary of worst FN images ─────────────────────────
    ws6 = wb.create_sheet("6_Worst_FN_Images")
    fn_by_image = (df[(df["y_true"]==1) & (~df["flagged"])]
                   .groupby("image")
                   .agg(
                       missed_errors=("y_true", "count"),
                       wrong_class_missed=("match_label",
                           lambda x: (x=="wrong_class").sum()),
                       mean_conf=("yolo_conf", "mean"),
                       mean_mahal=("mahalanobis", "mean"),
                       min_mahal=("mahalanobis", "min"),
                   )
                   .sort_values("missed_errors", ascending=False)
                   .head(100)
                   .reset_index())

    fn_by_image = fn_by_image.round(3)
    _header_row(ws6, 1, list(fn_by_image.columns))
    ws6.insert_rows(1)
    ws6.cell(row=1, column=1,
             value="TOP 100 IMAGES WITH MOST MISSED ERRORS  |  "
                   "wrong_class_missed = SOTIF-critical failures per image")
    ws6.cell(row=1, column=1).font = Font(bold=True)

    for r, row_data in enumerate(fn_by_image.itertuples(index=False), 3):
        for c, v in enumerate(row_data, 1):
            ws6.cell(row=r, column=c, value=v)
        if fn_by_image.iloc[r-3]["wrong_class_missed"] > 0:
            for c in range(1, len(fn_by_image.columns)+1):
                _fill(ws6, r, c, RED_FILL)

    _autofit(ws6)

    wb.save(str(out_path))
    print(f"\nSaved: {out_path}")
    print("\nSheets:")
    print("  1_Summary              — overall stats + why FN count is high")
    print("  2_Confusion_By_Label   — catch rate per match_label type")
    print("  3_False_Negatives      — every missed error, sorted by score (worst first)")
    print("  4_False_Positives      — every false alarm on correct detections")
    print("  5_Score_Distribution   — where correct/wrong_class/fp scores fall vs threshold")
    print("  6_Worst_FN_Images      — which images have the most missed errors")


if __name__ == "__main__":
    main()
