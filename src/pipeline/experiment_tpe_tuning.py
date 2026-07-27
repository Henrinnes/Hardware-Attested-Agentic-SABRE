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

Repeated over ten independent (population, Optuna sampler) seeds --
matching the multi-seed treatment already applied elsewhere -- to report
mean +/- std for both the found thresholds and the resulting cost,
rather than a single optimisation run.
"""

from __future__ import annotations

import csv
import random
import statistics
from pathlib import Path

import optuna
from optuna.samplers import TPESampler

from policy.conformal import ConformalResult
from policy.zero_trust import PolicyAction, PolicyThresholds, ZeroTrustPolicyEngine

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
N = 2000
SEEDS = list(range(10))
N_TRIALS = 200

C_FN = 10.0   # missed ransomware
C_FP = 3.0    # over-contained (quarantined) benign session
C_ESC = 1.0   # routine escalation (either population)
C_MON = 0.3   # automated monitoring (either population) -- not free

DEFAULT_THRESHOLDS = PolicyThresholds()  # risk_medium=0.4, risk_high=0.7, uncertainty_high=0.15


def _sample_populations(seed: int):
    rng = random.Random(seed)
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


def evaluate(thresholds: PolicyThresholds, benign, ransomware) -> dict:
    engine = ZeroTrustPolicyEngine(thresholds)

    miss = 0
    escalate_ransom = 0
    monitor_ransom = 0
    for r, u in ransomware:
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
    for r, u in benign:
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


def _run_once(seed: int):
    benign, ransomware = _sample_populations(seed)
    baseline_metrics = evaluate(DEFAULT_THRESHOLDS, benign, ransomware)

    def objective(trial: optuna.Trial) -> float:
        risk_medium = trial.suggest_float("risk_medium", 0.05, 0.6)
        risk_high = trial.suggest_float("risk_high", risk_medium + 0.05, 0.95)
        uncertainty_high = trial.suggest_float("uncertainty_high", 0.02, 0.6)
        thresholds = PolicyThresholds(
            risk_medium=risk_medium, risk_high=risk_high, uncertainty_high=uncertainty_high
        )
        return evaluate(thresholds, benign, ransomware)["cost"]

    sampler = TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=N_TRIALS)

    best_thresholds = PolicyThresholds(**study.best_params)
    best_metrics = evaluate(best_thresholds, benign, ransomware)
    return baseline_metrics, best_thresholds, best_metrics


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    baseline_costs, tuned_costs = [], []
    tuned_risk_medium, tuned_risk_high, tuned_kappa = [], [], []
    baseline_component_runs, tuned_component_runs = [], []

    for seed in SEEDS:
        baseline_metrics, best_thresholds, best_metrics = _run_once(seed)
        baseline_costs.append(baseline_metrics["cost"])
        tuned_costs.append(best_metrics["cost"])
        tuned_risk_medium.append(best_thresholds.risk_medium)
        tuned_risk_high.append(best_thresholds.risk_high)
        tuned_kappa.append(best_thresholds.uncertainty_high)
        baseline_component_runs.append(baseline_metrics)
        tuned_component_runs.append(best_metrics)

    component_rows = []
    for label, runs in [("untuned_default", baseline_component_runs), ("tpe_tuned", tuned_component_runs)]:
        for component in ["miss_rate", "over_contain_rate", "escalate_rate", "monitor_rate"]:
            values = [r[component] for r in runs]
            component_rows.append({
                "condition": label, "component": component,
                "mean": statistics.fmean(values), "std": statistics.pstdev(values),
            })
    with open(RESULTS_DIR / "tpe_tuning_components.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "component", "mean", "std"])
        writer.writeheader()
        writer.writerows(component_rows)

    rows = [
        {"condition": "untuned_default",
         "risk_medium_mean": DEFAULT_THRESHOLDS.risk_medium, "risk_medium_std": 0.0,
         "risk_high_mean": DEFAULT_THRESHOLDS.risk_high, "risk_high_std": 0.0,
         "uncertainty_high_mean": DEFAULT_THRESHOLDS.uncertainty_high, "uncertainty_high_std": 0.0,
         "cost_mean": statistics.fmean(baseline_costs), "cost_std": statistics.pstdev(baseline_costs),
         "n_seeds": len(SEEDS)},
        {"condition": "tpe_tuned",
         "risk_medium_mean": statistics.fmean(tuned_risk_medium), "risk_medium_std": statistics.pstdev(tuned_risk_medium),
         "risk_high_mean": statistics.fmean(tuned_risk_high), "risk_high_std": statistics.pstdev(tuned_risk_high),
         "uncertainty_high_mean": statistics.fmean(tuned_kappa), "uncertainty_high_std": statistics.pstdev(tuned_kappa),
         "cost_mean": statistics.fmean(tuned_costs), "cost_std": statistics.pstdev(tuned_costs),
         "n_seeds": len(SEEDS)},
    ]

    out_path = RESULTS_DIR / "tpe_tuning.csv"
    fieldnames = ["condition", "risk_medium_mean", "risk_medium_std", "risk_high_mean", "risk_high_std",
                  "uncertainty_high_mean", "uncertainty_high_std", "cost_mean", "cost_std", "n_seeds"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return out_path, rows, baseline_costs, tuned_costs


if __name__ == "__main__":
    path, rows, baseline_costs, tuned_costs = run()
    print(f"Wrote {path}")
    for row in rows:
        print(row)
    mean_reduction = (1 - statistics.fmean(tuned_costs) / statistics.fmean(baseline_costs)) * 100
    print(f"mean cost reduction across {len(baseline_costs)} seeds: {mean_reduction:.1f}%")
