"""Renders the USENIX paper's architecture figure: three independent
evidence paths -- behavioural (left), a conformal calibration gate
(bottom-left, derived from the same behavioural score but a separately
calibrated guarantee), and hardware trust (right) -- converging at the
Zero Trust Policy Engine, matching Section 3.1's "Zero Trust Fusion
Architecture" text exactly, including the real backend components
(swtpm/tpm2-tools, not the AAAI paper's hash-simulator abstraction).
Adapted from the AAAI paper's render_architecture_figure.py."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = Path(__file__).resolve().parents[2] / "paper_usenix" / "figures" / "architecture.pdf"

UNTRUSTED_FILL = "#fde8e8"
TRUSTED_FILL = "#e3f2ea"
CONFORMAL_FILL = "#fff3cd"
POLICY_FILL = "#dfe7f5"


def _box(ax, x, y, w, h, title, subtitle, fill, fontsize=8.0):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                          linewidth=1.1, edgecolor="#444444", facecolor=fill, zorder=3)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", zorder=4)
    ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
            fontsize=fontsize - 1.4, zorder=4)
    return box


def _arrow(ax, xy_from, xy_to, style="-", color="#333333"):
    arrow = FancyArrowPatch(xy_from, xy_to, arrowstyle="-|>", mutation_scale=11,
                             linewidth=1.15, linestyle=style, color=color, zorder=2)
    ax.add_patch(arrow)


def main():
    fig, ax = plt.subplots(figsize=(6.8, 6.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 13)
    ax.axis("off")

    col_w = 4.6
    left_x, right_x = 0.5, 6.9

    # Trust-boundary background regions, drawn first (zorder=1).
    untrusted_region = FancyBboxPatch((0.1, 8.6), 5.4, 3.9, boxstyle="round,pad=0.05,rounding_size=0.15",
                                       linewidth=1.0, linestyle="--", edgecolor="#b23b3b",
                                       facecolor="none", zorder=1)
    ax.add_patch(untrusted_region)
    ax.text(2.8, 12.65, "Untrusted / monitored", fontsize=7.5, style="italic",
            color="#b23b3b", ha="center")

    trusted_region = FancyBboxPatch((6.5, 8.6), 5.4, 3.9, boxstyle="round,pad=0.05,rounding_size=0.15",
                                     linewidth=1.0, linestyle="--", edgecolor="#2f7a4f",
                                     facecolor="none", zorder=1)
    ax.add_patch(trusted_region)
    ax.text(9.2, 12.65, "Trusted computing base", fontsize=7.5, style="italic",
            color="#2f7a4f", ha="center")

    # Left path: behavioural evidence, real three-agent fusion (untrusted
    # telemetry source, but SABRE agent weights are measured at boot).
    _box(ax, left_x, 10.5, col_w, 1.5, "Protected VM Telemetry",
         "storage + memory access windows", UNTRUSTED_FILL)
    _box(ax, left_x, 8.8, col_w, 1.5, "3-Agent SABRE Fusion",
         "Behavioural+Semantic+Knowledge $\\to$ Decision MLP: $r, u$", UNTRUSTED_FILL)
    _arrow(ax, (left_x + col_w / 2, 10.5), (left_x + col_w / 2, 10.3))

    # Right path: real hardware trust (independent of behaviour).
    _box(ax, right_x, 10.5, col_w, 1.5, "Platform + Telemetry PCR State",
         "boot chain, TPM2_PCR_Extend chain (§2.4)", TRUSTED_FILL)
    _box(ax, right_x, 8.8, col_w, 1.5, "Real TPM 2.0: swtpm/tpm2-tools",
         "TPM2_Quote $\\to$ tpm2_checkquote: $a$", TRUSTED_FILL)
    _arrow(ax, (right_x + col_w / 2, 10.5), (right_x + col_w / 2, 10.3))

    # Third gate: Mondrian conformal calibration on the same behavioural
    # score, producing a separately-calibrated prediction set c -- an
    # independent guarantee, not an independent data source, drawn below
    # the untrusted region (not overlapping its border) so it reads as a
    # distinct downstream step, not a third parallel column.
    _box(ax, 0.5, 6.1, 3.4, 1.4, "Mondrian Conformal\nCalibration",
         "class-conditional quantiles $\\to$ set $c$", CONFORMAL_FILL, fontsize=7.4)
    _arrow(ax, (left_x + 0.9, 8.8), (1.6, 7.5), color="#8a6d1f")
    ax.text(2.5, 8.15, "same score,\nseparate guarantee", fontsize=6.0, ha="center",
            style="italic", color="#8a6d1f")

    # Convergence: three independently-computed signals -> policy engine.
    # The SABRE->policy arrow starts from the right edge of the SABRE box
    # (not its centre) so its path clears the conformal box below-left.
    _box(ax, 2.9, 4.0, 6.2, 1.6, "Zero Trust Policy Engine $\\pi_\\Theta$",
         "fuses $(r, u, a, c)$ -- computed on disjoint state", POLICY_FILL, fontsize=9)
    _arrow(ax, (left_x + col_w - 0.4, 8.8), (4.4, 5.6))
    _arrow(ax, (right_x + col_w / 2, 8.8), (7.6, 5.6))
    _arrow(ax, (2.2, 6.1), (3.3, 5.6), color="#8a6d1f")
    ax.text(6.0, 9.6, "no shared\nmutable state", fontsize=6.3, ha="center", style="italic", color="#555555")

    # Final action footer.
    _box(ax, 1.6, 1.8, 8.8, 1.3, "Action",
         "Allow / Monitor / Quarantine / Deny Key / Escalate / Isolate",
         "#f2f2f2", fontsize=9)
    _arrow(ax, (6, 4.0), (6, 3.1))

    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight", pad_inches=0.05)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
