"""t-SNE visualisation of the real 16-D Behavioural feature space: benign
windows, ransomware windows, and the same ransomware windows after the
real EOT-PGD attack (results/ransmap_tsne_features.csv, from
experiment_ransmap_tsne_features.py). Makes sec:adversarial's decision-
level collapse visible at the feature-geometry level: adversarial points
should land inside/near the benign cluster, not remain a distinct group
that merely crosses a decision boundary.

Needs scikit-learn (sklearn.manifold.TSNE), which lives in
Agentic_SABRE's venv, not this project's own -- run with:
  /home/henry_k/Agentic_SABRE/.venv/bin/python3 src/pipeline/plot_usenix_tsne.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

CSV_PATH = Path(__file__).resolve().parents[2] / "results" / "ransmap_tsne_features.csv"
OUT_PATH = Path(__file__).resolve().parents[2] / "paper_usenix" / "figures" / "tsne_adversarial.pdf"

COLORS = {
    "benign": "#457b9d",
    "ransomware": "#1d3557",
    "ransomware_adversarial": "#e63946",
}
LABELS = {
    "benign": "Benign",
    "ransomware": "Ransomware (original)",
    "ransomware_adversarial": r"Ransomware (adversarial, $\epsilon{=}0.25$)",
}
MARKERS = {
    "benign": "o",
    "ransomware": "o",
    "ransomware_adversarial": "^",
}


def main():
    groups, feats = [], []
    with open(CSV_PATH) as f:
        reader = csv.DictReader(f)
        feature_cols = [c for c in reader.fieldnames if c != "group"]
        for row in reader:
            groups.append(row["group"])
            feats.append([float(row[c]) for c in feature_cols])

    X = np.array(feats, dtype=np.float32)
    groups = np.array(groups)

    print(f"Running t-SNE on {len(X)} points, {X.shape[1]}-D ...")
    emb = TSNE(n_components=2, perplexity=30, random_state=0, init="pca").fit_transform(X)

    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    for group in ["benign", "ransomware", "ransomware_adversarial"]:
        mask = groups == group
        ax.scatter(emb[mask, 0], emb[mask, 1], s=7, alpha=0.55,
                   c=COLORS[group], marker=MARKERS[group], label=LABELS[group],
                   edgecolors="none")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("t-SNE dim. 1", fontsize=7.8)
    ax.set_ylabel("t-SNE dim. 2", fontsize=7.8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=6.0,
              frameon=False, ncol=1, markerscale=1.6)
    fig.tight_layout()

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
