"""
Session-level detection on RanSMAP's family-holdout split.

The policy acts per window, but containment is absorbing: the first window in
the High risk band extends PCR 15 and records the platform, so a session is
flagged iff its maximum window risk reaches tau_high. A session's score is
therefore max_w p_w, and a ransomware session is missed iff no window is
flagged. For each seed of the shared fused-score build (ransmap_scores.py,
as in experiment_ransmap_multiseed_triage.py) this reports

  - session ROC/PR AUC (max aggregation; mean aggregation for reference),
  - the share of ransomware sessions missed when 5% of benign test sessions
    are flagged (threshold set on test, as for the window-level figure),
  - a threshold set on validation sessions for at most 5% flagged benign
    sessions, applied to test (false-flag and miss rates), and
  - the time from session start to the first flagged window, for caught
    ransomware sessions at the test threshold.

Writes results/ransmap_session_level_raw.csv and results/ransmap_session_level.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import ransmap_scores  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
SPLIT = "family_holdout"
SEEDS = (0, 1, 2, 3, 4)
TARGET_FALSE_FLAG = 0.05


def windows(subset: str) -> pd.DataFrame:
    """Session id, window start and label of each window, in the row order
    eval_sabre2.load_beh_split uses (and hence ransmap_scores returns)."""
    base = ransmap_scores.base
    sess = set((base.SPLITS / SPLIT / f"{subset}_sessions.txt").read_text().splitlines())
    df = pd.read_parquet(base.RANSMAP, columns=["session", "window_start", "label"])
    return df[df["session"].isin(sess)].reset_index(drop=True)


def per_session(w: pd.DataFrame, risk: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    assert len(w) == len(risk) and (w["label"].to_numpy() == y).all(), "window order mismatch"
    w = w.assign(risk=risk).sort_values(["session", "window_start"])
    return w.groupby("session").agg(y=("label", "first"), max_risk=("risk", "max"), mean_risk=("risk", "mean"))


def threshold_for(benign_scores: np.ndarray, rate: float) -> float:
    """Smallest threshold flagging at most `rate` of these benign sessions."""
    s = np.sort(benign_scores)[::-1]
    k = int(np.floor(rate * len(s)))
    return np.nextafter(s[k], np.inf) if k < len(s) else -np.inf


def first_flag_seconds(w: pd.DataFrame, risk: np.ndarray, tau: float) -> np.ndarray:
    """Seconds from session start to the first window with risk >= tau, per
    ransomware session that has one."""
    w = w.assign(risk=risk)
    w = w[w["label"] == 1].sort_values(["session", "window_start"])
    out = []
    for _, g in w.groupby("session"):
        hit = g[g["risk"] >= tau]
        if len(hit):
            out.append(hit["window_start"].iloc[0] - g["window_start"].iloc[0])
    return np.asarray(out, dtype=float)


def one_seed(seed: int, w_val: pd.DataFrame, w_test: pd.DataFrame) -> dict:
    sc = ransmap_scores.fused_scores(SPLIT, seed)
    sv, st = per_session(w_val, sc.risk_val, sc.y_val), per_session(w_test, sc.risk_test, sc.y_test)
    yt = st["y"].to_numpy()
    r = {"seed": seed, "n_test_sessions": len(st), "n_ransom_sessions": int(yt.sum()),
         "session_roc_auc_max": roc_auc_score(yt, st["max_risk"]),
         "session_pr_auc_max": average_precision_score(yt, st["max_risk"]),
         "session_roc_auc_mean": roc_auc_score(yt, st["mean_risk"]),
         "window_roc_auc": roc_auc_score(sc.y_test, sc.risk_test)}

    tau_test = threshold_for(st.loc[st.y == 0, "max_risk"].to_numpy(), TARGET_FALSE_FLAG)
    r["test_tau"] = tau_test
    r["miss_at_5pct_false_flag"] = float((st.loc[st.y == 1, "max_risk"] < tau_test).mean())
    delay = first_flag_seconds(w_test, sc.risk_test, tau_test)
    r["first_flag_median_s"] = float(np.median(delay)) if len(delay) else np.nan
    r["first_flag_in_first_window"] = float((delay == 0).mean()) if len(delay) else np.nan

    tau_val = threshold_for(sv.loc[sv.y == 0, "max_risk"].to_numpy(), TARGET_FALSE_FLAG)
    r["val_tau"] = tau_val
    r["val_tau_test_false_flag"] = float((st.loc[st.y == 0, "max_risk"] >= tau_val).mean())
    r["val_tau_test_miss"] = float((st.loc[st.y == 1, "max_risk"] < tau_val).mean())
    return r


def run():
    w_val, w_test = windows("val"), windows("test")
    raw = pd.DataFrame([one_seed(s, w_val, w_test) for s in SEEDS])
    raw.to_csv(RESULTS_DIR / "ransmap_session_level_raw.csv", index=False)
    agg = raw.drop(columns="seed").agg(["mean", "std", "min", "max"]).T.reset_index(names="metric")
    agg.to_csv(RESULTS_DIR / "ransmap_session_level.csv", index=False)
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
