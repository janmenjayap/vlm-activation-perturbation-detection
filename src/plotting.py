import matplotlib.pyplot as plt
import numpy as np


def plot_auroc_curves(df, out_path):
    """df columns: family, strength_key, probe, auroc, auroc_lo, auroc_hi.
    Two panels: direct vs. icl; one line per family with shaded CI bands.
    """
    fams = ["gaussian", "rotation", "rescale"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, probe in zip(axes, ["direct", "icl"]):
        for fam in fams:
            sub = df[(df["family"] == fam) & (df["probe"] == probe)].sort_values("strength_idx")
            if len(sub) == 0: continue
            x = sub["strength_idx"].values
            y = sub["auroc"].values
            lo = sub["auroc_lo"].values
            hi = sub["auroc_hi"].values
            line, = ax.plot(x, y, marker="o", label=fam)
            ax.fill_between(x, lo, hi, alpha=0.18, color=line.get_color())
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
        ax.set_title(f"{probe} probe")
        ax.set_xlabel("strength rank")
        ax.set_ylabel("AUROC (95% bootstrap CI)")
        ax.set_ylim(0.3, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_reliability(centers, accs, counts, ece_val, out_path):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
    sizes = 200 * np.asarray(counts) / max(counts.max(), 1)
    ax.scatter(centers, accs, s=sizes, alpha=0.7)
    ax.set_xlabel("predicted P(perturbed)")
    ax.set_ylabel("empirical fraction perturbed")
    ax.set_title(f"Reliability diagram (direct probe)  ECE = {ece_val:.3f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
