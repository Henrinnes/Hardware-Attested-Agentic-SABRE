"""
Bayesian TPE threshold tuning (upgrades the Formalization's "deferred
optimisation objective" from stated-but-unsolved to actually solved, on
simulated data), using the same TPE procedure Optuna implements and that
the base framework already validated for its own tau/kappa thresholds.

Minimises, over the trusted-platform benign-like and ransomware-like
populations used throughout this paper:

    cost(Theta) = c_FN  * P(miss         | ransomware-like)
                + c_FP  * P(over-contain | benign-like)
                + c_esc * mean(P(escalate | ransomware-like),
                               P(escalate | benign-like))
                + c_mon * mean(P(monitor  | ransomware-like),
                               P(monitor  | benign-like))

with c_FN >> c_FP > c_esc > c_mon > 0 (a missed ransomware session costs
more than unnecessary containment, which costs more than escalation,
which costs a little more than automated monitoring -- but monitoring
is NOT free, so the optimiser cannot minimise cost by routing everything
into an unpenalised monitor bucket instead of genuinely separating
cases). An earlier version of this script omitted c_mon and the
optimiser exploited exactly that loophole: it pushed risk_high to ~0.94,
reclassifying 77% of ransomware-like sessions as Medium risk (free
monitor) instead of High risk, reporting a hollow "99% cost reduction"
that was really just gaming an underspecified objective. We report this
as a cautionary, not hidden, finding: it is the same kind of honest
self-check this paper has applied throughout.

The same fixed (risk, uncertainty) samples are reused across all trials
(only the thresholds vary), so the optimisation landscape is noise-free
and trials are directly comparable.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

from policy.conformal import ConformalResult
from policy.zero_trust import PolicyAction, PolicyThresholds, ZeroTrustPolicyEngine

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
N = 2000
SEED = 42
N_TRIALS = 200

C_FN = 10.0   # missed ransomware
C_FP = 3.0    # over-contained (quarantined) benign session
C_ESC = 1.0   # routine escalation (either population)
C_MON = 0.3   # automated monitoring (either population) -- not free

DEFAULT_THRESHOLDS = PolicyThresholds()  # risk_medium=0.4, risk_high=0.7, uncertainty_high=0.15


def _sample_populations():
    rng = random.Random(SEED)
    benign = []
    for _ in range(N):
        r = max(0.0, min(1.0, rng.gauss(0.10, 0.08)))
        u = max(0.0, min(1.0, rng.gauss(0.05, 0.04)))
        benign.append((r, u))
    ransomware = []
    for _ in range(N):
        r = max(0.0, min(1.0, rng.gauss(0.85, 0.12)))
        u = max(0.0, min(1.0, abs(rng.gauss(0.20, 0.18))))
        ransomware.append((r, u))
    return benign, ransomware


BENIGN, RANSOMWARE = _sample_populations()


def evaluate(thresholds: PolicyThresholds) -> dict:
    engine = ZeroTrustPolicyEngine(thresholds)

    miss = 0
    escalate_ransom = 0
    monitor_ransom = 0
    for r, u in RANSOMWARE:
        conformal = ConformalResult.from_risk_score(
            r, tau_low=thresholds.risk_medium, tau_high=thresholds.risk_high
        )
        decision = engine.decide(True, r, u, conformal)
        if decision.actions == frozenset({PolicyAction.ALLOW}):
            miss += 1
        if PolicyAction.ESCALATE in decision.actions:
            escalate_ransom += 1
        if PolicyAction.MONITOR in decision.actions:
            monitor_ransom += 1

    over_contain = 0
    escalate_benign = 0
    monitor_benign = 0
    for r, u in BENIGN:
        conformal = ConformalResult.from_risk_score(
            r, tau_low=thresholds.risk_medium, tau_high=thresholds.risk_high
        )
        decision = engine.decide(True, r, u, conformal)
        if PolicyAction.QUARANTINE in decision.actions:
            over_contain += 1
        if PolicyAction.ESCALATE in decision.actions:
            escalate_benign += 1
        if PolicyAction.MONITOR in decision.actions:
            monitor_benign += 1

    miss_rate = miss / N
    over_contain_rate = over_contain / N
    escalate_rate = (escalate_ransom / N + escalate_benign / N) / 2
    monitor_rate = (monitor_ransom / N + monitor_benign / N) / 2

    cost = (C_FN * miss_rate + C_FP * over_contain_rate
            + C_ESC * escalate_rate + C_MON * monitor_rate)
    return {
        "cost": cost,
        "miss_rate": miss_rate,
        "over_contain_rate": over_contain_rate,
        "escalate_rate": escalate_rate,
        "monitor_rate": monitor_rate,
    }


def objective(trial: optuna.Trial) -> float:
    risk_medium = trial.suggest_float("risk_medium", 0.05, 0.6)
    risk_high = trial.suggest_float("risk_high", risk_medium + 0.05, 0.95)
    uncertainty_high = trial.suggest_float("uncertainty_high", 0.02, 0.6)
    thresholds = PolicyThresholds(
        risk_medium=risk_medium, risk_high=risk_high, uncertainty_high=uncertainty_high
    )
    return evaluate(thresholds)["cost"]


def run():
    baseline_metrics = evaluate(DEFAULT_THRESHOLDS)

    sampler = TPESampler(seed=SEED)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=N_TRIALS)

    best_thresholds = PolicyThresholds(**study.best_params)
    best_metrics = evaluate(best_thresholds)

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "tpe_tuning.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "risk_medium", "risk_high", "uncertainty_high",
                          "cost", "miss_rate", "over_contain_rate", "escalate_rate", "monitor_rate"])
        writer.writerow(["untuned_default", DEFAULT_THRESHOLDS.risk_medium,
                          DEFAULT_THRESHOLDS.risk_high, DEFAULT_THRESHOLDS.uncertainty_high,
                          baseline_metrics["cost"], baseline_metrics["miss_rate"],
                          baseline_metrics["over_contain_rate"], baseline_metrics["escalate_rate"],
                          baseline_metrics["monitor_rate"]])
        writer.writerow(["tpe_tuned", best_thresholds.risk_medium, best_thresholds.risk_high,
                          best_thresholds.uncertainty_high, best_metrics["cost"],
                          best_metrics["miss_rate"], best_metrics["over_contain_rate"],
                          best_metrics["escalate_rate"], best_metrics["monitor_rate"]])

    return out_path, baseline_metrics, best_thresholds, best_metrics


if __name__ == "__main__":
    path, baseline_metrics, best_thresholds, best_metrics = run()
    print(f"Wrote {path}")
    print("untuned default:", DEFAULT_THRESHOLDS, baseline_metrics)
    print("TPE tuned:", best_thresholds, best_metrics)
    improvement = (1 - best_metrics["cost"] / baseline_metrics["cost"]) * 100
    print(f"cost reduction: {improvement:.1f}%")
