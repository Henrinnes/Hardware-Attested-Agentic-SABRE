import numpy as np
import pytest

from pipeline import triage_scoring as ts


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    risk = rng.random(4000)
    sig = rng.random(4000) * 0.4
    y = (rng.random(4000) < risk).astype(int)
    return risk, sig, y


@pytest.mark.parametrize("tau_high,kappa", [(0.7, 0.15), (0.2, 0.05), (0.95, 0.3), (0.0, 0.0)])
def test_vectorised_policy_matches_engine(data, tau_high, kappa):
    risk, sig, _ = data
    ts.assert_policy_matches_engine(risk, sig, tau_high, kappa)


def test_escalated_ransomware_is_not_a_miss():
    risk = np.array([0.9, 0.9])
    sig = np.array([0.5, 0.5])            # high uncertainty -> escalate
    y = np.array([1, 0])
    miss, over, esc = ts.policy_outcomes(risk, sig, y, tau_high=0.7, kappa=0.15)
    assert (miss, over, esc) == (0.0, 0.0, 1.0)
    miss_b, _, esc_b = ts.policy_outcomes(risk, sig, y, 0.7, 0.15, framing="binary")
    assert miss_b == 0.5 and esc_b == 0.0


def test_baseline_and_policy_credit_escalation_identically():
    probs = np.array([0.5, 0.5])
    y = np.array([1, 0])
    assert ts.three_way_outcomes(probs, y, 0.4, 0.6) == (0.0, 0.0, 1.0)


def test_budget_caps_validation_escalation(data):
    risk, sig, y = data
    for budget in ts.ESCALATION_BUDGETS:
        pair = ts.best_threshold_pair(risk, y, budget=budget)
        assert ts.three_way_outcomes(risk, y, *pair)[2] <= budget
        th, k = ts.best_policy_thresholds(risk, sig, y, budget=budget)
        assert ts.policy_outcomes(risk, sig, y, th, k)[2] <= budget


def test_escalate_all_costs_exactly_c_esc(data):
    _, _, y = data
    m, o, e = ts.trivial_outcomes(y)["escalate_all"]
    assert (m, o, e) == (0.0, 0.0, 1.0)
    assert ts.cost(m, o, e) == ts.C_ESC
