#!/usr/bin/env python
from pathlib import Path
import pandas as pd

TARGETS = ["AuroraA", "BRD4", "CAIX", "CK1a", "CK1d", "DDR1", "MAPK14", "PARP2", "sEH"]
STAGES = [
    "data_target_pretrain",
    "cold_v4_pretrain",
    "delft_coldv4_ratio_1to1",
    "delft_coldv4_ratio_1to5",
    "delft_coldv4_ratio_1to10",
]
ROOT = Path("/share/home/u25511/wangyan/MMF_DTI/results/all9_mmf_coldv4_ft_lr5e6_ep10_screen")
rows = []
missing = []
for target in TARGETS:
    for stage in STAGES:
        p = ROOT / target / f"{target}_{stage}_summary.csv"
        if not p.exists():
            missing.append(str(p))
            continue
        rows.append(pd.read_csv(p))
if missing:
    print("Missing summaries:")
    for m in missing:
        print(m)
if rows:
    df = pd.concat(rows, ignore_index=True)
    out = ROOT / "all9_mmf_prediction_summary.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} rows={len(df)}")
    wide = df.pivot_table(index="target", columns="stage", values=["AUROC", "AUPRC", "top1pct_EF", "top5pct_EF", "top10pct_EF"], aggfunc="first")
    wide.columns = [f"{metric}_{stage}" for metric, stage in wide.columns]
    wide = wide.reset_index()
    wide_out = ROOT / "all9_mmf_prediction_summary_wide.csv"
    wide.to_csv(wide_out, index=False)
    print(f"wrote {wide_out} rows={len(wide)}")
if missing:
    raise SystemExit(1)
