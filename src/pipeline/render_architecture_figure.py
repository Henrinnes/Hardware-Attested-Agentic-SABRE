"""Renders the layered architecture figure (matching paper/figures/architecture.drawio)
as a 300dpi PNG for inclusion in the AAAI-27 paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, FancyBboxPatch

OUT_PATH = Path(__file__).resolve().parents[2] / "paper" / "figures" / "architecture.png"

LAYERS = [
    ("Protected VM / Workload Boundary",
     "behavioural telemetry → SABRE agents → risk, uncertainty",
     "#f5f5f5"),
    ("TPM/vTPM Trust Layer",
     "PCR measure → nonce-bound quote → verify → key release",
     "#e8e8e8"),
    ("Zero Trust Policy Engine",
     "attestation + risk + uncertainty + conformal set → action",
     "#dadada"),
]

FOOTER = "Allow / Monitor / Quarantine / Deny Key / Escalate / Isolate"


def main():
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    box_w, box_h = 8.6, 2.0
    x0 = (10 - box_w) / 2
    tops = [9.6, 6.85, 4.1]  # top y-coordinate of each box; gap between boxes = 0.75

    for (title, subtitle, color), top in zip(LAYERS, tops):
        box = FancyBboxPatch(
            (x0, top - box_h), box_w, box_h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=1.2, edgecolor="#555555", facecolor=color,
        )
        ax.add_patch(box)
        ax.text(5, top - 0.62, title, ha="center", va="center", fontsize=12, fontweight="bold")
        ax.text(5, top - 1.35, subtitle, ha="center", va="center", fontsize=9.5, wrap=True)

    for top, next_top in zip(tops[:-1], tops[1:]):
        start_y = top - box_h
        end_y = next_top
        arrow = FancyArrow(
            5, start_y, 0, end_y - start_y,
            width=0.02, head_width=0.22, head_length=0.18,
            length_includes_head=True, color="#333333",
        )
        ax.add_patch(arrow)

    ax.text(5, tops[-1] - box_h - 0.6, FOOTER, ha="center", va="center", fontsize=10.5, style="italic")

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=300)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
