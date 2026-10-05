"""
Shared triage scoring for the RanSMAP baseline, learned-escalate and
cost-sensitivity experiments, so every method is scored the same way.

Outcomes per window (rates over the evaluated windows):
  miss          ransomware window that is neither contained nor escalated
  over_contain  benign window that is contained
  escalate      window sent to human review
Cost = c_fn * miss + c_fp * over_contain + c_esc * escalate.

Escalation is credited identically for every method: an escalated ransomware
window is not a miss (a human reviews it), it costs c_esc instead. The
binary framing (escalate counted as allow) is kept separately for comparison.

The Zero Trust policy is evaluated with a vectorised copy of
ZeroTrustPolicyEngine's attestation-pass branch (checked against the engine
by `assert_policy_matches_engine`), so it can be tuned over the same
two-threshold grid as the baselines: (tau_high, kappa) for the policy,
(tau_low, tau_high) for each baseline.

`budget` constrains a search to operating points whose validation
escalation rate is at most that fraction, modelling a finite analyst
capacity; without it, escalating nearly everything can be the
cost-minimising choice, which is not operationally meaningful.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

C_FN, C_FP, C_ESC = 10.0, 3.0, 1.0
N_GRID = 60
ESCALATION_BUDGETS = (0.05, 0.10)


def cost(miss: float, over: float, esc: float,
         c_fn: float = C_FN, c_fp: float = C_FP, c_esc: float = C_ESC) -> float:
    return c_fn * miss + c_fp * over + c_esc * esc


def _rates(contain: np.ndarray, escalate: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    miss = float(((y == 1) & ~contain & ~escalate).mean())
    over = float(((y == 0) & contain).mean())
    return miss, over, float(escalate.mean())


# -- learned baselines: one score, one or two thresholds ----------------------

def binary_outcomes(probs, y, tau) -> Tuple[float, float, float]:
    contain = probs >= tau
    return _rates(contain, np.zeros_like(contain), y)


def three_way_outcomes(probs, y, tau_low, tau_high) -> Tuple[float, float, float]:
    """allow if probs < tau_low, escalate if tau_low <= probs < tau_high, contain if probs >= tau_high."""
    contain = probs >= tau_high
    escalate = (probs >= tau_low) & ~contain
    return _rates(contain, escalate, y)


def best_threshold(probs_val, y_val, c_fn=C_FN, c_fp=C_FP) -> float:
    best = (float("inf"), 0.5)
    for tau in np.unique(probs_val):
        c = cost(*binary_outcomes(probs_val, y_val, tau), c_fn, c_fp, 0.0)
        if c < best[0]:
            best = (c, float(tau))
    return best[1]


def best_threshold_pair(probs_val, y_val, c_fn=C_FN, c_fp=C_FP, c_esc=C_ESC,
                        budget: Optional[float] = None, n_grid=N_GRID) -> Optional[Tuple[float, float]]:
    """Cost-minimising (tau_low, tau_high) on validation; None if no pair meets `budget`."""
    grid = np.quantile(probs_val, np.linspace(0, 1, n_grid))
    grid = np.append(grid, np.inf)  # tau_high = inf: never contain
    best = (float("inf"), None)
    for tau_low in grid:
        for tau_high in grid:
            if tau_high < tau_low:
                continue
            m, o, e = three_way_outcomes(probs_val, y_val, tau_low, tau_high)
            if budget is not None and e > budget:
                continue
            c = cost(m, o, e, c_fn, c_fp, c_esc)
            if c < best[0]:
                best = (c, (float(tau_low), float(tau_high)))
    return best[1]


# -- the Zero Trust policy (attestation passed) -------------------------------

def policy_actions(risk, sig, tau_high, kappa, tau_med=0.4) -> Tuple[np.ndarray, np.ndarray]:
    """
    (quarantine, escalate) masks of ZeroTrustPolicyEngine.decide(True, ...)
    with the placeholder conformal rule (ConformalResult.from_risk_score),
    under which every High-risk window is single-class. tau_med only
    separates Allow from Monitor, neither of which contains or escalates.
    """
    high = risk >= tau_high
    unc_high = sig >= kappa
    return high & ~unc_high, high & unc_high


def policy_outcomes(risk, sig, y, tau_high, kappa, framing: str = "three_way") -> Tuple[float, float, float]:
    contain, escalate = policy_actions(risk, sig, tau_high, kappa)
    if framing == "binary":
        escalate = np.zeros_like(escalate)
    return _rates(contain, escalate, y)


def best_policy_thresholds(risk_val, sig_val, y_val, c_fn=C_FN, c_fp=C_FP, c_esc=C_ESC,
                           framing: str = "three_way", budget: Optional[float] = None,
                           n_grid=N_GRID) -> Optional[Tuple[float, float]]:
    """Cost-minimising (tau_high, kappa) on validation over the same-size grid as the baselines."""
    taus = np.append(np.quantile(risk_val, np.linspace(0, 1, n_grid)), np.inf)
    kappas = np.append(np.quantile(sig_val, np.linspace(0, 1, n_grid)), np.inf)
    c_esc_eff = 0.0 if framing == "binary" else c_esc
    best = (float("inf"), None)
    for tau_high in taus:
        for kappa in kappas:
            m, o, e = policy_outcomes(risk_val, sig_val, y_val, tau_high, kappa, framing)
            if budget is not None and e > budget:
                continue
            c = cost(m, o, e, c_fn, c_fp, c_esc_eff)
            if c < best[0]:
                best = (c, (float(tau_high), float(kappa)))
    return best[1]


def assert_policy_matches_engine(risk, sig, tau_high, kappa, tau_med=0.4) -> None:
    """Check policy_actions against ZeroTrustPolicyEngine window by window."""
    from policy.conformal import ConformalResult
    from policy.zero_trust import PolicyThresholds, ZeroTrustPolicyEngine
    engine = ZeroTrustPolicyEngine(PolicyThresholds(risk_medium=tau_med, risk_high=tau_high,
                                                    uncertainty_high=kappa))
    contain, escalate = policy_actions(risk, sig, tau_high, kappa, tau_med)
    for i, (r, s) in enumerate(zip(risk, sig)):
        conformal = ConformalResult.from_risk_score(float(r), tau_low=tau_med, tau_high=tau_high)
        acts = {a.value for a in engine.decide(True, float(r), float(s), conformal).actions}
        assert ("quarantine" in acts) == contain[i] and ("escalate" in acts) == escalate[i], (i, r, s, acts)


# -- trivial reference policies ------------------------------------------------

def trivial_outcomes(y) -> Dict[str, Tuple[float, float, float]]:
    n = len(y)
    none, every = np.zeros(n, bool), np.ones(n, bool)
    return {
        "allow_all": _rates(none, none, y),
        "contain_all": _rates(every, none, y),
        "escalate_all": _rates(none, every, y),
    }


# -- one evaluation used by every experiment ----------------------------------

POLICY_DEFAULT = (0.7, 0.15)  # PolicyThresholds defaults (tau_high, kappa)


def evaluate(method_probs: Dict[str, Tuple[np.ndarray, np.ndarray]],
             risk_val, sig_val, y_val, risk_test, sig_test, y_test,
             c_fn=C_FN, c_fp=C_FP, c_esc=C_ESC, budgets=ESCALATION_BUDGETS):
    """
    Score learned baselines (method -> (val probs, test probs)), the Zero Trust
    policy (default and validation-tuned thresholds) and the trivial
    references on the test windows. Returns (binary_rows, three_way_rows,
    budget_rows); thresholds are always chosen on validation only.
    """
    binary, three_way, budgeted = [], [], []

    def row(method, params, m, o, e, cesc=c_esc, **extra):
        return {"method": method, **params, "miss_rate": m, "over_contain_rate": o,
                "escalate_rate": e, "weighted_cost": cost(m, o, e, c_fn, c_fp, cesc), **extra}

    for name, (pv, pt) in method_probs.items():
        tau = best_threshold(pv, y_val, c_fn, c_fp)
        binary.append(row(name, {"tau": tau}, *binary_outcomes(pt, y_test, tau), cesc=0.0))
        lo, hi = best_threshold_pair(pv, y_val, c_fn, c_fp, c_esc)
        three_way.append(row(f"{name}_3way", {"tau_low": lo, "tau_high": hi},
                             *three_way_outcomes(pt, y_test, lo, hi)))
        for b in budgets:
            pair = best_threshold_pair(pv, y_val, c_fn, c_fp, c_esc, budget=b)
            if pair is not None:
                budgeted.append(row(f"{name}_3way", {"tau_low": pair[0], "tau_high": pair[1]},
                                    *three_way_outcomes(pt, y_test, *pair), budget=b))

    th_def, k_def = POLICY_DEFAULT
    binary.append(row("our_fused_policy_default", {"tau": th_def, "kappa": k_def},
                      *policy_outcomes(risk_test, sig_test, y_test, th_def, k_def, "binary"), cesc=0.0))
    th, k = best_policy_thresholds(risk_val, sig_val, y_val, c_fn, c_fp, c_esc, framing="binary")
    binary.append(row("our_fused_policy_tuned", {"tau": th, "kappa": k},
                      *policy_outcomes(risk_test, sig_test, y_test, th, k, "binary"), cesc=0.0))
    three_way.append(row("our_fused_policy_default_3term", {"tau_low": None, "tau_high": th_def, "kappa": k_def},
                         *policy_outcomes(risk_test, sig_test, y_test, th_def, k_def)))
    th, k = best_policy_thresholds(risk_val, sig_val, y_val, c_fn, c_fp, c_esc)
    three_way.append(row("our_fused_policy_tuned_3term", {"tau_low": None, "tau_high": th, "kappa": k},
                         *policy_outcomes(risk_test, sig_test, y_test, th, k)))
    for b in budgets:
        pair = best_policy_thresholds(risk_val, sig_val, y_val, c_fn, c_fp, c_esc, budget=b)
        if pair is not None:
            budgeted.append(row("our_fused_policy_tuned_3term", {"tau_low": None, "tau_high": pair[0], "kappa": pair[1]},
                                *policy_outcomes(risk_test, sig_test, y_test, *pair), budget=b))

    for name, (m, o, e) in trivial_outcomes(y_test).items():
        three_way.append(row(f"trivial_{name}", {"tau_low": None, "tau_high": None}, m, o, e))
        if e == 0:
            for b in budgets:
                budgeted.append(row(f"trivial_{name}", {"tau_low": None, "tau_high": None}, m, o, e, budget=b))
    return binary, three_way, budgeted


def write_csv(path, rows) -> None:
    import csv
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def make_baselines(seed: int):
    """The five learned baselines, with the settings used throughout the paper."""
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.tree import DecisionTreeClassifier
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "decision_tree_depth3": DecisionTreeClassifier(max_depth=3, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
        "mlp": MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=seed),
    }


def fit_baselines(models, feats_val, y_val, feats_test):
    """Fit each model on validation features; return name -> (val probs, test probs)."""
    out = {}
    for name, clf in models.items():
        clf.fit(feats_val, y_val)
        out[name] = (clf.predict_proba(feats_val)[:, 1], clf.predict_proba(feats_test)[:, 1])
    return out


def mondrian_quantiles(p_cal, y_cal, alpha: float = 0.05):
    """(q1, q0) of a class-conditional conformal predictor with nonconformity
    1 - p (ransomware) and p (benign), calibrated on (p_cal, y_cal); the same
    rule as experiment_ransmap_conformal.mondrian_thresholds."""
    import numpy as np
    s1, s0 = 1.0 - p_cal[y_cal == 1], p_cal[y_cal == 0]
    q = lambda s: float(np.quantile(s, min(1.0, np.ceil((len(s) + 1) * (1 - alpha)) / len(s))))
    return q(s1), q(s0)


def conformal_quantiles(alpha: float = 0.05):
    """(q1, q0) of the Mondrian conformal calibration written by experiment_ransmap_conformal.py."""
    import csv
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "results" / "ransmap_conformal_coverage.csv"
    for r in csv.DictReader(open(path)):
        if abs(float(r["alpha"]) - alpha) < 1e-9:
            return float(r["q1"]), float(r["q0"])
    raise KeyError(f"alpha={alpha} not in {path}; run experiment_ransmap_conformal.py first")
