"""Collect the validation runs into one table: mean of the last 5 epochs per run (single-epoch and best-epoch values are noisy).

  .venv/bin/python src/summarize_runs.py

Reads runs/<name>/{config.json,metrics.csv} (runs/ is not committed) and writes reports/experiments_summary.csv.
The final model (trained on folds 1-3 with no validation fold) has no validation metrics and is skipped.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("unet_r18_bcedice", "segmentation"), ("unet_r18_bceft", "segmentation"), ("cls_r18", "classification"),
        ("mt_r18", "multi-task"), ("mt_r18_f2", "multi-task"), ("mt_r18_f3", "multi-task")]
METRICS = (["macro_dice"] + [f"dice_c{c}" for c in range(1, 6)] + ["fp_rate_c6", "bal_acc", "macro_f1", "acc"]
           + [f"recall_c{c}" for c in range(1, 7)])


def main():
    rows = []
    for name, task in RUNS:
        cfg = json.loads((ROOT / "runs" / name / "config.json").read_text())
        log = pd.read_csv(ROOT / "runs" / name / "metrics.csv")
        last5 = log.tail(5)
        rows.append({"run": name, "task": task, "loss": cfg.get("loss", "cross_entropy"), "val_fold": cfg["val_fold"],
                     "epochs": len(log), **{m: last5[m].mean() for m in METRICS if m in last5}})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "reports" / "experiments_summary.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
