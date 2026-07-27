"""Generates the triage-region figure (Section 16 'Triage region plot') for the
trusted-platform case: risk vs. uncertainty, coloured by Zero Trust action."""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline.integration import HardwareAttestedSABRE
from policy.zero_trust import PolicyAction, PolicyThresholds
from tpm.simulator import TrustedBaseline, measure

from agentic_sabre.contracts import FusionOutput

FIGURES_DIR = Path(__file__).resolve().parents[2] / "paper" / "figures"

ACTION_COLORS = {
    PolicyAction.ALLOW: "#2a9d8f",
    PolicyAction.MONITOR: "#e9c46a",
    PolicyAction.QUARANTINE: "#f4a261",
    PolicyAction.ESCALATE: "#e76f51",
}


def _trusted_pcr():
    return measure(
        firmware_hash="fw-hash-v1",
        secure_boot_state="secure-boot-on",
        vm_policy_hash="vm-policy-hash-v1",
    )


def main(n_points: int = 4000, seed: int = 7):
    rng = random.Random(seed)
    baseline = TrustedBaseline(pcr_vector=_trusted_pcr())
    pipeline = HardwareAttestedSABRE(baseline=baseline, thresholds=PolicyThresholds())
    pcr = _trusted_pcr()

    points_by_action: dict[PolicyAction, tuple[list[float], list[float]]] = {
        a: ([], []) for a in ACTION_COLORS
    }

    for _ in range(n_points):
        risk = rng.uniform(0.0, 1.0)
        uncert = rng.uniform(0.0, 1.0)
        result = pipeline.evaluate_session(pcr, FusionOutput(prob=risk, uncert=uncert))
        for action in result.policy_decision.actions:
            if action in points_by_action:
                xs, ys = points_by_action[action]
                xs.append(risk)
                ys.append(uncert)

    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    for action, (xs, ys) in points_by_action.items():
        ax.scatter(xs, ys, s=4, c=ACTION_COLORS[action], label=action.value, linewidths=0)

    ax.set_xlabel("Fused risk score")
    ax.set_ylabel("Max epistemic uncertainty")
    ax.legend(loc="upper right", fontsize=6, markerscale=2, frameon=False)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()

    FIGURES_DIR.mkdir(exist_ok=True)
    out_path = FIGURES_DIR / "triage_regions.pdf"
    fig.savefig(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
