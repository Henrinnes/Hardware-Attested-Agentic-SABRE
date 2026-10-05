"""
Generate numbers.tex, tab_quality.tex and tab_rate.tex for the TDSC paper
from the result files, so every figure in the text comes from the data.

Usage (from the repo root):
    AGENTIC_SABRE_ROOT=... SABRE_DATA_DIR=... python paper_tdsc/make_numbers.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
OUT = Path(__file__).resolve().parent
SABRE = Path(os.environ.get("AGENTIC_SABRE_ROOT", "/home/henry_k/Agentic_SABRE"))
DATA = Path(os.environ.get("SABRE_DATA_DIR", "/home/henry_k/Datasets"))

macros: dict[str, str] = {}


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}\\%"


def num(x, nd=3):
    return f"{x:.{nd}f}"


# -- attestation ---------------------------------------------------------------
ra = dict(pd.read_csv(RES / "real_attestation.csv").values)
macros["nHostTrials"] = str(int(float(ra["replay_n_trials"])))
macros["nReplayAccepted"] = pct(1 - float(ra["replay_detection_rate"]), 0)
macros["nTamperAccepted"] = pct(1 - float(ra["pcr_tamper_detection_rate"]), 0)
macros["nForgedReportAccepted"] = pct(1 - float(ra["forged_pcr_report_detection_rate"]), 0)
macros["nForgeryAccepted"] = pct(float(ra["unrestricted_ak_forgery_accepted_rate"]), 0)
macros["nForgeryRefused"] = pct(float(ra["restricted_ak_forgery_refused_rate"]), 0)
macros["nHostLatencyMs"] = num(float(ra["quote_roundtrip_median_us"]) / 1000, 1)

vm = pd.read_csv(RES / "vm_attestation.csv")
macros["nVmTrials"] = str(int(vm["n_trials"].iloc[0]))
off = vm[(vm.boot == "secure_boot_off") & (vm.scenario == "benign_workload")].iloc[0]
macros["nVmSbOffRelease"] = pct(float(off["remote_key_release_rate"]), 0)
lat = pd.read_csv(RES / "vm_attestation_latency.csv")
macros["nVmQuoteMs"] = num(lat["tpm_quote_median_ms"].median(), 0)
RELEASE_BOOTS = ["secure_boot_on", "secure_boot_on_rebooted", "after_remediation"]
ok = lat[lat.boot.isin(RELEASE_BOOTS)]
macros["nVmReleaseMs"] = num(ok["end_to_end_median_ms"].median(), 0)


def vm_rows(v):
    """Rows of the VM table: quote-and-baseline rate (hardware evidence alone),
    attestation predicate a (which also consults the containment record),
    remote release and local unseal."""
    def quote_ok(r):
        for part in str(r["detail"]).split("; "):
            if part.startswith("quote_matches_baseline_rate="):
                return float(part.split("=")[1])
        return float(r["attestation_pass_rate"])

    def cells(rs, sealed=True, attest=True):
        rate = lambda xs: f"{100 * min(xs):.0f}\\%" if min(xs) == max(xs) else f"{100 * min(xs):.0f}--{100 * max(xs):.0f}\\%"
        return [rate([quote_ok(r) for r in rs]) if attest else "--",
                rate([float(r["attestation_pass_rate"]) for r in rs]) if attest else "--",
                rate([float(r["remote_key_release_rate"]) for r in rs]),
                rate([float(r["sealed_key_unseal_rate"]) for r in rs]) if sealed else "--"]

    sel = lambda boot, sc="benign_workload": [r for _, r in v.iterrows() if r.boot == boot and r.scenario == sc]
    benign = [r for b in RELEASE_BOOTS for r in sel(b)]
    rows = [("Secure Boot on (3 boots)$^\\dagger$", cells(benign)),
            ("Secure Boot off", cells(sel("secure_boot_off"))),
            ("After ransomware verdict", cells(sel("secure_boot_on_rebooted", "post_containment"))),
            ("Verdict, then unremediated reboot", cells(sel("rebooted_after_containment"))),
            ("Replayed or forged report", cells(sel("secure_boot_on_rebooted", "replay_old_quote")
                                                  + sel("secure_boot_on_rebooted", "forged_pcr_report"), sealed=False)),
            ("Blob unwrapped by other TPM", cells(sel("secure_boot_on_rebooted", "impostor_tpm_unwrap"),
                                                    sealed=False, attest=False))]
    return "\n".join(f"{name} & " + " & ".join(c) + "\\\\" for name, c in rows)


tab_vm = vm_rows(vm)
resets = {b: str(vm[vm.boot == b].iloc[0]["detail"]).split("reset_count=")[1] for b in ("secure_boot_on_rebooted", "rebooted_after_containment")}
macros["nResetBefore"], macros["nResetAfter"] = resets["secure_boot_on_rebooted"], resets["rebooted_after_containment"]


def wilson_zero_upper(n, z=1.96):
    """Upper end of the 95% Wilson interval for 0 successes in n trials."""
    return z * z / (n + z * z)


macros["nWilsonHost"] = pct(wilson_zero_upper(int(float(ra["replay_n_trials"]))))
macros["nWilsonVm"] = pct(wilson_zero_upper(int(vm["n_trials"].iloc[0])))

# -- data-pipeline corrections ---------------------------------------------------
audit = json.loads((SABRE / "results" / "audit_semantic_name_leak.json").read_text())
mean_auc = lambda rows: np.mean([r["held_out_mc"]["auroc"] for r in rows])
macros["nSemWithName"] = num(mean_auc(audit["with_name"]), 4)
macros["nSemWithoutName"] = num(mean_auc(audit["without_name"]), 4)

dd = pd.read_csv(RES / "data_defects.csv").set_index(["agent", "split"])  # experiment_data_defects.py
for key, (agent, split) in {"Sem": ("semantic", "rdset_heldout"), "Know": ("knowledge", "ransknow_heldout"),
                            "BehRand": ("behavioural", "random_stratified"),
                            "BehFam": ("behavioural", "family_holdout"), "Fused": ("fused", "family_holdout")}.items():
    nd = 4 if agent == "semantic" else 3
    macros[f"nDef{key}"] = num(dd.loc[(agent, split), "with_defect"], nd)
    macros[f"nCor{key}"] = num(dd.loc[(agent, split), "corrected"], nd)



def semantic_and_knowledge_heldout():
    """Held-out AUROC of the retrained Semantic and Knowledge agents (same splits as training)."""
    import torch
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    sys.path.insert(0, str(SABRE))
    os.chdir(SABRE)
    import joblib
    from eval_sabre2 import CNNKnowledge, CNNSemantic
    from Agentic_SABRE.knowledge_features import KNOWLEDGE_FEATURES, RANSKNOW_CSV, ransomware_context_label

    def mc(model, X, T=10):
        model.train()
        with torch.no_grad():
            x = torch.tensor(X).unsqueeze(1)
            return torch.stack([model(x) for _ in range(T)]).mean(0).numpy()

    torch.manual_seed(0)
    d = pd.read_parquet(DATA / "RDset" / "semantic_dataset_with_embeddings.parquet", columns=["embedding", "label"])
    X, y = np.stack(d.embedding.values).astype(np.float32), d.label.values
    _, te = train_test_split(np.arange(len(y)), stratify=y, test_size=0.2, random_state=42)
    sem = CNNSemantic(X.shape[1]); sem.load_state_dict(torch.load("checkpoints/semantic_cnn.pt", map_location="cpu"))
    sem_auc = roc_auc_score(y[te], mc(sem, X[te]))

    k = pd.read_csv(RANSKNOW_CSV)
    idx = json.loads(Path("checkpoints/knowledge_test_indices.json").read_text())
    idx = idx["test_row_indices"] if isinstance(idx, dict) else idx
    sc = joblib.load("checkpoints/knowledge_scaler.joblib")
    Xk = sc.transform(k[KNOWLEDGE_FEATURES].fillna(0).to_numpy(np.float32)[idx]).astype(np.float32)
    kn = CNNKnowledge(Xk.shape[1])
    with torch.no_grad():
        kn(torch.zeros(1, 1, Xk.shape[1]))
    kn.load_state_dict(torch.load("checkpoints/knowledge_cnn.pt", map_location="cpu"))
    kn_auc = roc_auc_score(ransomware_context_label(k).values[idx], mc(kn, Xk))
    os.chdir(REPO)
    return sem_auc, kn_auc


sem_auc, kn_auc = semantic_and_knowledge_heldout()
macros["nSemNew"] = num(sem_auc, 4)
macros["nKnowNew"] = num(kn_auc, 3)

fh = json.loads((SABRE / "splits" / "family_holdout" / "metadata.json").read_text())
macros["nSessions"] = f"{sum(fh[s]['n_sessions'] for s in ('train', 'val', 'test')):,}".replace(",", "{,}")
macros["nTestWindows"] = f"{fh['test']['n_windows']:,}".replace(",", "{,}")
macros["nTestSessions"] = str(fh["test"]["n_sessions"])

# -- detector ----------------------------------------------------------------------
au = pd.read_csv(RES / "ransmap_three_agent_auroc.csv")
macros["nAurocFused"] = num(au.auroc.mean(), 3)
macros["nAurocFusedStd"] = num(au.auroc.std(), 4)
cf = pd.read_csv(RES / "ransmap_conformal_fused.csv").set_index("metric")  # fused p, mean over seeds
macros["nCovNinetyFive"] = pct(cf.loc["empirical_coverage@0.05", "mean"])
macros["nCovNinetyNine"] = pct(cf.loc["empirical_coverage@0.01", "mean"])
macros["nCovNinety"] = pct(cf.loc["empirical_coverage@0.1", "mean"])
macros["nConformalFlips"] = str(int(cf.loc["n_flips", "max"]))
assert cf.loc["n_high_band_not_singleton", "max"] == 0, "a High-band window got a non-singleton set"
macros["nConfAmbig"] = pct(cf.loc["escalate_rate@0.05", "mean"], 0)
adv = pd.read_csv(RES / "ransmap_adversarial_robustness.csv").set_index("epsilon")
macros["nAdvClean"] = pct(adv.loc[0.0, "orig_caught_rate"])
macros["nAdvEpsSmall"] = pct(adv.loc[0.1, "adv_caught_rate"])
macros["nAdvEpsMed"] = pct(adv.loc[0.25, "adv_caught_rate"])
macros["nAdvUncClean"] = num(adv.loc[0.0, "mean_uncertainty_adv"], 3)
macros["nAdvUncMed"] = num(adv.loc[0.25, "mean_uncertainty_adv"], 3)
dq = pd.read_csv(RES / "ransmap_detection_quality.csv").set_index("method")
macros["nMissAtFive"] = pct(dq.loc["fused_risk (our policy's score)", "miss_at_5pct_false_containment"], 0)

# -- session level (experiment_ransmap_session_level.py) ------------------------------
sl = pd.read_csv(RES / "ransmap_session_level.csv").set_index("metric")
macros["nSessRansom"] = str(int(sl.loc["n_ransom_sessions", "mean"]))
macros["nSessBenign"] = str(int(sl.loc["n_test_sessions", "mean"] - sl.loc["n_ransom_sessions", "mean"]))
macros["nSessAuroc"] = num(sl.loc["session_roc_auc_max", "mean"], 3)
macros["nSessAurocStd"] = num(sl.loc["session_roc_auc_max", "std"], 3)
macros["nSessAurocMean"] = num(sl.loc["session_roc_auc_mean", "mean"], 3)
macros["nSessPrAuc"] = num(sl.loc["session_pr_auc_max", "mean"], 3)
macros["nSessMissAtFive"] = pct(sl.loc["miss_at_5pct_false_flag", "mean"], 0)
macros["nSessMissAtFiveStd"] = pct(sl.loc["miss_at_5pct_false_flag", "std"], 0)
macros["nSessDelay"] = num(sl.loc["first_flag_median_s", "mean"], 0)
macros["nSessValFalseFlag"] = pct(sl.loc["val_tau_test_false_flag", "mean"], 0)
macros["nSessValMiss"] = pct(sl.loc["val_tau_test_miss", "mean"], 0)

# -- triage (multi-seed where available) --------------------------------------------
ms = pd.read_csv(RES / "ransmap_multiseed_triage.csv")
macros["nSeeds"] = str(int(ms["count"].max()))
m = lambda metric, method: ms[(ms.metric == metric) & (ms.method == method)]["mean"].iloc[0]
s = lambda metric, method: ms[(ms.metric == metric) & (ms.method == method)]["std"].iloc[0]
macros["nEscAllCost"] = num(m("fair3way_cost", "trivial_escalate_all"), 2)
macros["nContainAllCost"] = num(m("fair3way_cost", "trivial_contain_all"), 2)
learned = ms[(ms.metric == "fair3way_cost") & ms.method.str.endswith("_3way")]
macros["nBestLearnedCost"] = num(learned["mean"].min(), 2)
macros["nPolicyCost"] = num(m("fair3way_cost", "our_fused_policy_tuned_3term"), 2)

cap = pd.read_csv(RES / "ransmap_capacity_triage.csv")
fc = cap[~cap.method.isin(["our_fused_policy", "contain_only (no escalation)"])]["false_containment_rate"]
macros["nFcTransferMin"], macros["nFcTransferMax"] = pct(fc.min(), 0), pct(fc.max(), 0)
bud = pd.read_csv(RES / "ransmap_baselines_budget.csv")
e5 = bud[(bud.budget == 0.05) & ~bud.method.str.startswith("trivial")]["escalate_rate"]
macros["nEscTransferMin"], macros["nEscTransferMax"] = pct(e5.min(), 0), pct(e5.max(), 0)

G, R = "our_fused_policy [uncertainty-gated]", "fused_risk [risk-ranked]"
macros["nGatedPrecFive"] = pct(m("rate_esc_precision@0.050", G), 0)
macros["nRankedPrecFive"] = pct(m("rate_esc_precision@0.050", R), 0)
macros["nGatedFcFive"] = pct(m("rate_false_containment@0.050", G))
macros["nRankedFcFive"] = pct(m("rate_false_containment@0.050", R))
macros["nMissTwenty"] = pct(min(m("rate_miss@0.200", G), m("rate_miss@0.200", R)), 0)

(OUT / "numbers.tex").write_text(
    "% Generated by make_numbers.py from ../results; do not edit by hand.\n"
    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))

# -- tables ----------------------------------------------------------------------------
pretty = {
    "logistic_regression": "Logistic regression", "decision_tree_depth3": "Decision tree (depth 3)",
    "random_forest": "Random forest", "gradient_boosting": "Gradient boosting", "mlp": "MLP",
    "learned_monotonic_escalate": "Monotonic GBM (+conformal)",
    "fused_risk": "Fused risk $p$ (policy score)", R: "Policy, risk-ranked", G: "Policy, uncertainty-gated",
}
rows = []
for meth in ["fused_risk", "logistic_regression", "decision_tree_depth3", "random_forest",
             "gradient_boosting", "mlp", "learned_monotonic_escalate"]:
    rows.append(f"{pretty[meth]} & {m('roc_auc', meth):.3f} & {m('pr_auc', meth):.3f}\\\\")
tab_quality = "\n".join(rows)
rows = []
for meth in ["logistic_regression", "decision_tree_depth3", "random_forest", "gradient_boosting",
             "mlp", "learned_monotonic_escalate", R, G]:
    cells = []
    for c in ("0.050", "0.100", "0.200"):
        cells += [f"{m(f'rate_miss@{c}', meth):.3f}", f"{m(f'rate_esc_precision@{c}', meth):.3f}",
                  f"{m(f'rate_false_containment@{c}', meth):.3f}"]
    rows.append(f"{pretty[meth]} & " + " & ".join(cells) + "\\\\" + ("\\midrule" if meth == "learned_monotonic_escalate" else ""))
tab_rate = "\n".join(rows)
# Table rows as macros: \input inside a tabular breaks the following booktabs rule.
with open(OUT / "numbers.tex", "a") as f:
    f.write("\\newcommand{\\TabQualityRows}{%\n" + tab_quality + "}\n")
    f.write("\\newcommand{\\TabRateRows}{%\n" + tab_rate + "}\n")
    f.write("\\newcommand{\\TabVmRows}{%\n" + tab_vm + "}\n")
print(f"wrote {len(macros)} macros and 3 table-row macros")
