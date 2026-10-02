"""Renders the TDSC paper's architecture figure: behavioural evidence (left)
and hardware trust (right) converge at the Zero Trust policy engine; Allow
releases the key on two TPM-enforced paths, and a containment decision
extends PCR 15, feeding back into attestation. Adapted from
render_usenix_architecture_figure.py."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = Path(__file__).resolve().parents[2] / "paper_tdsc" / "figures" / "architecture.pdf"

UNTRUSTED_FILL = "#fde8e8"
TRUSTED_FILL = "#e3f2ea"
CONFORMAL_FILL = "#fff3cd"
POLICY_FILL = "#dfe7f5"
RELEASE_FILL = "#e8f0fe"
CONTAIN_FILL = "#fbe3d0"


def _box(ax, x, y, w, h, title, subtitle, fill, fontsize=8.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                                linewidth=1.1, edgecolor="#444444", facecolor=fill, zorder=3))
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fontsize,
            fontweight="bold", zorder=4)
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=fontsize - 1.4, zorder=4)


def _arrow(ax, xy_from, xy_to, style="-", color="#333333", rad=0.0):
    ax.add_patch(FancyArrowPatch(xy_from, xy_to, arrowstyle="-|>", mutation_scale=11, linewidth=1.15,
                                 linestyle=style, color=color, zorder=2,
                                 connectionstyle=f"arc3,rad={rad}"))


def main():
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 13)
    ax.axis("off")
    col_w, left_x, right_x = 4.6, 0.5, 6.9

    for x, label, colour in ((0.1, "Untrusted / monitored", "#b23b3b"), (6.5, "Trusted computing base", "#2f7a4f")):
        ax.add_patch(FancyBboxPatch((x, 8.6), 5.4, 3.9, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    linewidth=1.0, linestyle="--", edgecolor=colour, facecolor="none", zorder=1))
        ax.text(x + 2.7, 12.65, label, fontsize=7.5, style="italic", color=colour, ha="center")

    _box(ax, left_x, 10.5, col_w, 1.5, "VM telemetry", "storage + memory access windows (10 s)", UNTRUSTED_FILL)
    _box(ax, left_x, 8.8, col_w, 1.5, "Agentic SABRE detector",
         "behavioural + semantic + knowledge $\\to$ fused $p,\\ \\sigma$", UNTRUSTED_FILL)
    _arrow(ax, (left_x + col_w / 2, 10.5), (left_x + col_w / 2, 10.3))

    _box(ax, right_x, 10.5, col_w, 1.5, "Measured boot + containment",
         "PCR 0, 2, 4, 7 (firmware $\\to$ kernel); PCR 15", TRUSTED_FILL)
    _box(ax, right_x, 8.8, col_w, 1.5, "TPM 2.0 (vTPM) + verifier",
         "restricted EK-bound AK; quote $\\to$ checkquote: $a$", TRUSTED_FILL)
    _arrow(ax, (right_x + col_w / 2, 10.5), (right_x + col_w / 2, 10.3))

    _box(ax, 0.5, 6.1, 3.4, 1.4, "Mondrian conformal\ncalibration", "same score $\\to$ set $\\Gamma$",
         CONFORMAL_FILL, fontsize=7.4)
    _arrow(ax, (left_x + 0.9, 8.8), (1.6, 7.5), color="#8a6d1f")

    _box(ax, 2.9, 4.0, 6.2, 1.6, "Zero Trust policy $\\pi_\\Theta(p,\\sigma,a,\\Gamma)$",
         "attestation dominance: $a=0 \\Rightarrow$ DenyKey", POLICY_FILL, fontsize=9)
    _arrow(ax, (left_x + col_w - 0.4, 8.8), (4.4, 5.6))
    _arrow(ax, (right_x + col_w / 2, 8.8), (7.6, 5.6))
    _arrow(ax, (2.2, 6.1), (3.3, 5.6), color="#8a6d1f")

    _box(ax, 0.6, 1.2, 5.0, 1.8, "Allow: TPM-enforced release",
         "remote: credential blob to EK + AK\nlocal: key sealed to PolicyPCR", RELEASE_FILL, fontsize=8)
    _box(ax, 6.4, 1.2, 5.0, 1.8, "Quarantine / Isolate / DenyKey",
         "extend PCR 15 $\\Rightarrow$ later quotes fail\n(irreversible until reboot)", CONTAIN_FILL, fontsize=8)
    _arrow(ax, (4.6, 4.0), (3.1, 3.0))
    _arrow(ax, (7.4, 4.0), (8.9, 3.0))
    # Containment feedback: the verdict becomes platform state.
    _arrow(ax, (11.4, 2.1), (11.5, 10.6), style="--", color="#b5651d", rad=0.0)
    ax.text(11.75, 6.4, "containment\nPCR extend", fontsize=6.5, rotation=90, ha="center", va="center",
            color="#b5651d", style="italic")

    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight", pad_inches=0.05)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
