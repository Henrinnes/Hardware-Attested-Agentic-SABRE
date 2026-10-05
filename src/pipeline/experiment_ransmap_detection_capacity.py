"""
Detection quality and capacity-constrained triage on the family-holdout split.

Replaces the single weighted-cost comparison, at whose weights the trivial
escalate-all and contain-all policies beat every method (see
ransmap_baselines_fair3way.csv), with two evaluations that do not depend on
cost weights:

1. Threshold-free detection quality of each method's score on the test
   windows: ROC AUC, PR AUC, and the miss rate at fixed false-containment
   rates (1%, 5%, 10% of benign windows contained).

2. Triage under a fixed analyst capacity c (5%, 10%, 20% of test windows).
   Containment thresholds are chosen on validation for a false-containment
   rate of at most 5%; at test time each method escalates at most c of the
   windows, chosen by its own ranking without labels (capacity is enforced
   operationally, so this uses no test labels):
     baselines   escalate their highest-scoring uncontained windows;
     our policy  escalates windows with risk >= tau_high and uncertainty
                 >= kappa (its Escalate rule), highest risk first; kappa is
                 chosen on validation to minimise misses at capacity c.
   Reported: miss rate (ransomware neither contained nor escalated),
   false-containment rate, escalation rate used, escalation precision.

3. Rate-based triage (label-free operating point). Thresholds set on
   validation do not transfer under family shift (a 5% validation
   false-containment target gives 12-40% on test), so methods are also
   compared at identical test-time action rates: contain the top
   CONTAIN_RATE of test windows by each method's own score and escalate the
   next c. Differences then reflect ranking quality only. The policy's
   design question is tested directly at the same rates:
     risk-ranked     contain then escalate by fused risk alone;
     uncertainty-gated (the policy's Escalate rule) contain the highest-risk
                     low-uncertainty windows, escalate the highest-risk
                     high-uncertainty ones (sigma >= kappa, kappa chosen on
                     validation at the same rates).

Writes results/ransmap_detection_quality.csv,
results/ransmap_capacity_triage.csv and results/ransmap_rate_triage.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ransmap_scores  # noqa: E402
import triage_scoring as ts  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT, SEED = "family_holdout", 0
CAPACITIES = (0.05, 0.10, 0.20)
FALSE_CONTAINMENT = (0.01, 0.05, 0.10)
CONTAIN_FPR = 0.05
CONTAIN_RATE = 0.05
def conformal_ambiguous(p, p_cal, y_cal, alpha=0.05):
    """Ambiguous-set indicator of a Mondrian conformal predictor calibrated
    on (p_cal, y_cal), the same fused score it is applied to."""
    q1, q0 = ts.mondrian_quantiles(p_cal, y_cal, alpha)
    return ((p >= 1 - q1) & (p <= q0)).astype(np.float32)


def threshold_at_fpr(score, y, fpr):
    """Smallest threshold whose false-containment rate on (score, y) is <= fpr."""
    return float(np.quantile(score[y == 0], 1 - fpr, method="higher")) + 1e-12


def miss_at_fpr(score, y, fpr):
    return float((score[y == 1] < threshold_at_fpr(score, y, fpr)).mean())


def triage(contain, escalate, y):
    n_r = (y == 1).sum()
    return {
        "miss_rate": float(((y == 1) & ~contain & ~escalate).sum() / n_r),
        "false_containment_rate": float((contain & (y == 0)).sum() / (y == 0).sum()),
        "escalation_rate": float(escalate.mean()),
        "escalation_precision": float(y[escalate].mean()) if escalate.any() else float("nan"),
    }


def baseline_triage(s_val, y_val, s_test, cap):
    tau = threshold_at_fpr(s_val, y_val, CONTAIN_FPR)
    contain = s_test >= tau
    k = int(cap * len(s_test))
    order = np.argsort(-np.where(contain, -np.inf, s_test))  # highest uncontained first
    escalate = np.zeros_like(contain)
    escalate[order[:k]] = True
    escalate &= ~contain
    return contain, escalate


def policy_triage(risk, sig, tau_high, kappa, cap):
    contain, eligible = ts.policy_actions(risk, sig, tau_high, kappa)
    k = int(cap * len(risk))
    order = np.argsort(-np.where(eligible, risk, -np.inf))
    escalate = np.zeros_like(eligible)
    escalate[order[:min(k, int(eligible.sum()))]] = True
    return contain, escalate


def best_policy(sc, cap):
    """tau_high for <= CONTAIN_FPR false containment on validation; kappa minimising validation misses at cap."""
    tau = threshold_at_fpr(sc.risk_val, sc.y_val, CONTAIN_FPR)
    best = (np.inf, None)
    for kappa in np.append(np.quantile(sc.sig_val, np.linspace(0, 1, ts.N_GRID)), np.inf):
        c, e = policy_triage(sc.risk_val, sc.sig_val, tau, kappa, cap)
        r = triage(c, e, sc.y_val)
        if r["false_containment_rate"] <= CONTAIN_FPR and r["miss_rate"] < best[0]:
            best = (r["miss_rate"], kappa)
    return tau, best[1]


def top(score, k, allowed):
    """Mask of the k highest-scoring windows among `allowed`."""
    out = np.zeros(len(score), bool)
    idx = np.argsort(-np.where(allowed, score, -np.inf))[:min(k, int(allowed.sum()))]
    out[idx] = True
    return out


def rate_ranked(score, cap):
    n = len(score)
    contain = top(score, int(CONTAIN_RATE * n), np.ones(n, bool))
    return contain, top(score, int(cap * n), ~contain)


def rate_gated(risk, sig, kappa, cap):
    n = len(risk)
    low, high = sig < kappa, sig >= kappa
    contain = top(risk, int(CONTAIN_RATE * n), low)
    return contain, top(risk, int(cap * n), high & ~contain)


def run():
    sc = ransmap_scores.fused_scores(SPLIT, SEED)
    feats_val, feats_test = np.c_[sc.risk_val, sc.sig_val], np.c_[sc.risk_test, sc.sig_test]
    probs = ts.fit_baselines(ts.make_baselines(SEED), feats_val, sc.y_val, feats_test)
    probs.update(ts.fit_baselines(
        {"learned_monotonic_escalate": HistGradientBoostingClassifier(monotonic_cst=[1, 1, 1], random_state=SEED)},
        np.c_[feats_val, conformal_ambiguous(sc.risk_val, sc.risk_val, sc.y_val)], sc.y_val,
        np.c_[feats_test, conformal_ambiguous(sc.risk_test, sc.risk_val, sc.y_val)]))
    probs["fused_risk (our policy's score)"] = (sc.risk_val, sc.risk_test)

    quality = []
    for name, (_, pt) in probs.items():
        row = {"method": name, "roc_auc": roc_auc_score(sc.y_test, pt),
               "pr_auc": average_precision_score(sc.y_test, pt)}
        for f in FALSE_CONTAINMENT:
            row[f"miss_at_{int(f * 100)}pct_false_containment"] = miss_at_fpr(pt, sc.y_test, f)
        quality.append(row)
    ts.write_csv(RESULTS_DIR / "ransmap_detection_quality.csv", quality)

    triage_rows = []
    for cap in CAPACITIES:
        for name, (pv, pt) in probs.items():
            if name.startswith("fused_risk"):
                continue
            c, e = baseline_triage(pv, sc.y_val, pt, cap)
            triage_rows.append({"capacity": cap, "method": name, **triage(c, e, sc.y_test)})
        tau, kappa = best_policy(sc, cap)
        c, e = policy_triage(sc.risk_test, sc.sig_test, tau, kappa, cap)
        triage_rows.append({"capacity": cap, "method": "our_fused_policy", "tau_high": tau, "kappa": kappa,
                            **triage(c, e, sc.y_test)})
        c = sc.risk_test >= tau
        triage_rows.append({"capacity": cap, "method": "contain_only (no escalation)",
                            **triage(c, np.zeros_like(c), sc.y_test)})
    ts.write_csv(RESULTS_DIR / "ransmap_capacity_triage.csv", triage_rows)

    rate_rows = []
    for cap in CAPACITIES:
        for name, (_, pt) in probs.items():
            c, e = rate_ranked(pt, cap)
            rate_rows.append({"capacity": cap, "method": name + (" [risk-ranked]" if name.startswith("fused") else ""),
                              **triage(c, e, sc.y_test)})
        kappas = np.quantile(sc.sig_val, np.linspace(0.02, 0.98, ts.N_GRID))
        kappa = min(kappas, key=lambda k: triage(*rate_gated(sc.risk_val, sc.sig_val, k, cap), sc.y_val)["miss_rate"])
        c, e = rate_gated(sc.risk_test, sc.sig_test, kappa, cap)
        rate_rows.append({"capacity": cap, "method": "our_fused_policy [uncertainty-gated]", "kappa": float(kappa),
                          **triage(c, e, sc.y_test)})
    ts.write_csv(RESULTS_DIR / "ransmap_rate_triage.csv", rate_rows)

    print("\nDetection quality (test):")
    for r in quality:
        print(f"  {r['method']:34s} ROC {r['roc_auc']:.3f}  PR {r['pr_auc']:.3f}  "
              f"miss@5%FC {r['miss_at_5pct_false_containment']:.3f}")
    print("\nCapacity-constrained triage (test):")
    for r in triage_rows:
        print(f"  cap {r['capacity']:.2f} {r['method']:34s} miss {r['miss_rate']:.3f}  "
              f"false-contain {r['false_containment_rate']:.3f}  esc {r['escalation_rate']:.3f}  "
              f"esc-precision {r['escalation_precision']:.3f}")
    print(f"\nRate-based triage (test; contain top {CONTAIN_RATE:.0%}, escalate next c):")
    for r in rate_rows:
        print(f"  cap {r['capacity']:.2f} {r['method']:40s} miss {r['miss_rate']:.3f}  "
              f"false-contain {r['false_containment_rate']:.3f}  esc-precision {r['escalation_precision']:.3f}")


if __name__ == "__main__":
    run()
