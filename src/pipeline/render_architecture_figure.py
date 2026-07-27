"""Renders the architecture figure: two independent information-flow paths
(behavioural, on the left; hardware trust, on the right) converging at the
Zero Trust Policy Engine, with an explicit trust-boundary annotation
(matching the Threat Model's Trusted vs. monitored components), as a
300dpi PNG for the AAAI-27 paper. Replaces an earlier, flatter 3-stacked-
box version that a reviewer correctly noted didn't show information flow,
trust boundaries, or the independence of the two evidence sources."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_PATH = Path(__file__).resolve().parents[2] / "paper" / "figures" / "architecture.png"

UNTRUSTED_FILL = "#fde8e8"
TRUSTED_FILL = "#e3f2ea"
POLICY_FILL = "#dfe7f5"


def _box(ax, x, y, w, h, title, subtitle, fill, fontsize=8.3):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
                          linewidth=1.1, edgecolor="#444444", facecolor=fill, zorder=3)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
            fontsize=fontsize, fontweight="bold", zorder=4)
    ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
            fontsize=fontsize - 1.3, zorder=4)
    return box


def _arrow(ax, xy_from, xy_to, style="-", color="#333333"):
    arrow = FancyArrowPatch(xy_from, xy_to, arrowstyle="-|>", mutation_scale=12,
                             linewidth=1.2, linestyle=style, color=color, zorder=2)
    ax.add_patch(arrow)


def main():
    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 11)
    ax.axis("off")

    col_w = 4.6
    left_x, right_x = 0.5, 6.9

    # Trust-boundary background regions, drawn first (zorder=1).
    untrusted_region = FancyBboxPatch((0.1, 6.6), 5.4, 3.9, boxstyle="round,pad=0.05,rounding_size=0.15",
                                       linewidth=1.0, linestyle="--", edgecolor="#b23b3b",
                                       facecolor="none", zorder=1)
    ax.add_patch(untrusted_region)
    ax.text(2.8, 10.65, "Untrusted / monitored", fontsize=7.5, style="italic",
            color="#b23b3b", ha="center")

    trusted_region = FancyBboxPatch((6.5, 6.6), 5.4, 3.9, boxstyle="round,pad=0.05,rounding_size=0.15",
                                     linewidth=1.0, linestyle="--", edgecolor="#2f7a4f",
                                     facecolor="none", zorder=1)
    ax.add_patch(trusted_region)
    ax.text(9.2, 10.65, "Trusted computing base", fontsize=7.5, style="italic",
            color="#2f7a4f", ha="center")

    # Left path: behavioural evidence (untrusted source, trusted agent weights).
    _box(ax, left_x, 8.5, col_w, 1.5, "Protected VM Telemetry",
         "storage + memory access windows", UNTRUSTED_FILL)
    _box(ax, left_x, 6.8, col_w, 1.5, "SABRE Agents (MC-Dropout)",
         "score pool → risk $r$, uncertainty $u$", UNTRUSTED_FILL)
    _arrow(ax, (left_x + col_w / 2, 8.5), (left_x + col_w / 2, 8.3))

    # Right path: hardware trust (independent of behaviour).
    _box(ax, right_x, 8.5, col_w, 1.5, "Platform PCR State",
         "firmware, secure boot, VM policy", TRUSTED_FILL)
    _box(ax, right_x, 6.8, col_w, 1.5, "TPM/vTPM: Measure → Quote → Verify",
         "nonce-bound, replay-resistant → attestation $a$", TRUSTED_FILL)
    _arrow(ax, (right_x + col_w / 2, 8.5), (right_x + col_w / 2, 8.3))

    # Convergence: independent outputs -> Zero Trust Policy Engine.
    _box(ax, 2.9, 3.7, 6.2, 1.6, "Zero Trust Policy Engine $\\pi_\\Theta$",
         "fuses $(r, u, a, c)$ -- computed on disjoint state", POLICY_FILL, fontsize=9)
    _arrow(ax, (left_x + col_w / 2, 6.8), (4.6, 5.3))
    _arrow(ax, (right_x + col_w / 2, 6.8), (7.4, 5.3))
    ax.text(2.6, 6.05, "no shared\nmutable state", fontsize=6.3, ha="center", style="italic", color="#555555")

    # Final action footer.
    _box(ax, 1.6, 1.5, 8.8, 1.3, "Action",
         "Allow / Monitor / Quarantine / Deny Key / Escalate / Isolate",
         "#f2f2f2", fontsize=9)
    _arrow(ax, (6, 3.7), (6, 2.8))

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=300)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
