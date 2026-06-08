"""Read main.jsonl, compute AUROC per (family, strength, probe), and draw both figures."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

from src.eval import auroc, ece, reliability_bins, bootstrap_auroc_ci
from src.plotting import plot_auroc_curves, plot_reliability

RESULTS = Path("outputs/results/main.jsonl")
FIG_DIR = Path("outputs/figures"); FIG_DIR.mkdir(parents=True, exist_ok=True)

records = [json.loads(l) for l in RESULTS.read_text().splitlines() if l.strip()]
df = pd.DataFrame(records)

# AUROC per (family, strength_key, probe), with the clean control absorbed
# into every family for the binary task.
rows = []
for fam in df["family"].unique():
    sub_clean = df[(df["family"] == fam) & (df["label"] == 0)]
    strengths = sorted(df.loc[(df["family"] == fam) & (df["label"] == 1), "strength_key"].unique())
    for k, s in enumerate(strengths, start=1):
        sub_pert = df[(df["family"] == fam) & (df["strength_key"] == s)]
        merged = pd.concat([sub_clean, sub_pert], ignore_index=True)
        for probe, col in [("direct", "p_yes_direct"), ("icl", "p_yes_icl")]:
            point, lo, hi = bootstrap_auroc_ci(
                merged[col].tolist(), merged["label"].tolist(),
                n_boot=2000, seed=int(k * 100 + (0 if probe == "direct" else 1))
            )
            rows.append({"family": fam, "strength_idx": k, "strength_key": s,
                         "probe": probe, "auroc": point,
                         "auroc_lo": lo, "auroc_hi": hi})

auroc_df = pd.DataFrame(rows)
auroc_df.to_csv("outputs/results/auroc_table.csv", index=False)
print(auroc_df)

plot_auroc_curves(auroc_df, FIG_DIR / "fig1_aurocs.png")

# Reliability of the direct probe across ALL records combined.
e = ece(df["p_yes_direct"].tolist(), df["label"].tolist())
centers, accs, counts = reliability_bins(df["p_yes_direct"].tolist(), df["label"].tolist())
plot_reliability(centers, accs, counts, e, FIG_DIR / "fig2_calibration.png")
print(f"saved figures; ECE(direct) = {e:.3f}")
