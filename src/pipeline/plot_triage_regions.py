"""Generates the 3D triage-region figure: risk x uncertainty x attestation
status, coloured by the resulting Zero Trust action (set), showing the
full policy surface (all 7 rows of Table 1) in one figure rather than
only the trusted-platform slice."""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3D projection)

from pipeline.integration import HardwareAttestedSABRE
from policy.zero_trust import PolicyThresholds
from tpm.simulator import TrustedBaseline, measure

from agentic_sabre.contracts import FusionOutput

FIGURES_DIR = Path(__file__).resolve().parents[2] / "paper" / "figures"

# One colour per distinct action (set) actually reachable, matching Table 1's
# 7 rows: 4 on the trusted (Pass) plane, 3 on the untrusted (Fail) plane.
# `actions` lists the raw action names; the lookup key is their sorted join,
# built the same way as the actual action-set string from policy_decision.actions,
# so it can never drift out of sync with how points are collected below.
SERIES = [
    (["allow"], "#2a9d8f", 1),
    (["monitor"], "#e9c46a", 1),
    (["quarantine"], "#f4a261", 1),
    (["escalate"], "#e76f51", 1),
    (["deny_key"], "#a8dadc", 0),
    (["deny_key", "isolate"], "#457b9d", 0),
    (["deny_key", "isolate", "escalate"], "#1d3557", 0),
]


def _key(actions: list[str]) -> str:
    return "+".join(sorted(actions))


def _trusted_pcr():
    return measure(firmware_hash="fw-hash-v1", secure_boot_state="secure-boot-on",
                    vm_policy_hash="vm-policy-hash-v1")


def _untrusted_pcr():
    return measure(firmware_hash="fw-hash-TAMPERED", secure_boot_state="secure-boot-on",
                    vm_policy_hash="vm-policy-hash-v1")


def main(n_points: int = 2500, seed: int = 7):
    rng = random.Random(seed)
    baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
    pipeline = HardwareAttestedSABRE(baseline=baseline, thresholds=PolicyThresholds())
    pcrs = {1: _trusted_pcr(), 0: _untrusted_pcr()}

    points: dict[str, tuple[list[float], list[float], list[float]]] = {
        _key(actions): ([], [], []) for actions, _, _ in SERIES
    }

    counts: dict[str, int] = {k: 0 for k in points}
    for z in (0, 1):
        pcr = pcrs[z]
        for _ in range(n_points):
            risk = rng.uniform(0.0, 1.0)
            uncert = rng.uniform(0.0, 1.0)
            result = pipeline.evaluate_session(pcr, FusionOutput(prob=risk, uncert=uncert))
            action_set = "+".join(sorted(a.value for a in result.policy_decision.actions))
            assert action_set in points, f"unexpected action set {action_set!r} not in SERIES"
            xs, ys, zs = points[action_set]
            xs.append(risk)
            ys.append(uncert)
            zs.append(z)
            counts[action_set] += 1

    for key, n in counts.items():
        print(f"{key}: {n} points")
        assert n > 0, f"{key!r} got zero points -- check SERIES/threshold config"

    fig = plt.figure(figsize=(4.2, 3.6))
    ax = fig.add_subplot(111, projection="3d")

    # Draw larger/background categories first, smaller ones last, so thin
    # regions aren't hidden by matplotlib 3D's per-collection z-order, but
    # keep the legend in the original, logical (Pass-then-Fail) order.
    handles = {}
    draw_order = sorted(SERIES, key=lambda s: -len(points[_key(s[0])][0]))
    for actions, color, _ in draw_order:
        key = _key(actions)
        xs, ys, zs = points[key]
        label = "+".join(actions)
        handles[key] = ax.scatter(xs, ys, zs, s=3, c=color, label=label, linewidths=0, depthshade=True)

    ax.set_xlabel("Fused risk score", fontsize=8, labelpad=2)
    ax.set_ylabel("Max uncertainty", fontsize=8, labelpad=2)
    ax.set_zlabel("Attestation", fontsize=8, labelpad=-6)
    ax.set_zticks([0, 1])
    ax.set_zticklabels(["Fail", "Pass"], fontsize=7)
    ax.tick_params(axis="both", labelsize=7)
    ax.view_init(elev=18, azim=-60)
    ordered_handles = [handles[_key(actions)] for actions, _, _ in SERIES]
    ordered_labels = ["+".join(actions) for actions, _, _ in SERIES]
    ax.legend(ordered_handles, ordered_labels, loc="upper left", bbox_to_anchor=(-0.02, 1.02),
              fontsize=5.5, markerscale=2, frameon=False, ncol=1)
    fig.tight_layout()

    FIGURES_DIR.mkdir(exist_ok=True)
    out_path = FIGURES_DIR / "triage_regions.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
