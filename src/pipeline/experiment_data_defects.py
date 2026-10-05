"""
Effect of each data-pipeline defect, measured in this pipeline.

Each defect is reinstated exactly as it was before its fix in Agentic SABRE
and compared with the corrected input under the same splits, seeds and
training code, so the difference is the defect's effect alone:

  semantic    RDset file name embedded (fix 8b742ce). Measured by the base
              framework's audit, results/audit_semantic_name_leak.json, which
              trains the Semantic CNN with and without the name (5 seeds).
  knowledge   Tactic_Total_Mentions and Tool_Total_Mentions, from which the
              label is built, kept as inputs (fix 98dd314). The Knowledge CNN
              is trained as train_knowledge_agent.py trains it on RansKnow v5,
              with 23 inputs (defect) or 21 (corrected), over SEEDS.
  behavioural RanSMAP logs read without their nanosecond column (fix 6dbdc40):
              the extractor is re-run with the pre-fix schema and window
              function; windows, sessions and splits are unchanged. The
              Behavioural CNN is retrained by retrain_behavioural.py (seed 42)
              on each input, for random_stratified and family_holdout.
  fused       the family-holdout fused risk (ransmap_scores.fused_scores, over
              SEEDS) built on the defective or corrected Behavioural agent;
              Semantic and Knowledge contribute corpus constants on RanSMAP.

Stages (run in order; each reuses the previous one's outputs):
  extract     write the defective RanSMAP features to DEFECT_DIR
  behavioural train Behavioural CNNs on both inputs into DEFECT_DIR
  knowledge   train Knowledge CNNs with and without the label's sources
  fused       fused family-holdout AUROC on both Behavioural agents
  table       write results/data_defects.csv

DEFECT_DIR ($SABRE_DATA_DIR/defect_reproduction) holds the large features
and checkpoints; Agentic SABRE's own checkpoints are never written.

Usage: python experiment_data_defects.py {extract|behavioural|knowledge|fused|table|all}
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AGENTIC_SABRE_ROOT = Path(os.environ.get("AGENTIC_SABRE_ROOT", "/home/henry_k/Agentic_SABRE"))
DATA_DIR = Path(os.environ.get("SABRE_DATA_DIR", "/home/henry_k/Datasets"))
DEFECT_DIR = DATA_DIR / "defect_reproduction"
MISALIGNED = DEFECT_DIR / "ransmap_misaligned"
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
RAW = RESULTS_DIR / "data_defects_raw.json"
SEEDS = (0, 1, 2, 3, 4)
BEH_SPLITS = ("random_stratified", "family_holdout") + tuple(f"cv_fold_{k}" for k in range(5))

sys.path.insert(0, str(AGENTIC_SABRE_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


def _raw() -> dict:
    return json.loads(RAW.read_text()) if RAW.exists() else {}


def _save(key: str, value) -> None:
    raw = _raw()
    raw[key] = value
    RAW.write_text(json.dumps(raw, indent=2))


# -- behavioural: the pre-fix extractor ------------------------------------------------

def _shannon_entropy(s: pd.Series) -> float:
    """Pre-fix 'entropy' over a column (applied to the size field)."""
    if s.empty:
        return 0.0
    arr = s.to_numpy(dtype=float)
    return float(-(arr * np.log2(arr + 1e-10)).mean())


PRE_FIX_SCHEMA = {
    "ata_read.csv":      ["timestamp", "LBA", "size", "entropy", "flag1", "category"],
    "ata_write.csv":     ["timestamp", "LBA", "size", "entropy", "flag1", "category"],
    "mem_exec.csv":      ["timestamp", "GPA", "size", "MMIO_flag", "page_type", "access_type"],
    "mem_read.csv":      ["timestamp", "GPA", "size", "MMIO_flag", "page_type", "access_type"],
    "mem_readwrite.csv": ["timestamp", "GPA", "size", "MMIO_flag", "page_type", "access_type"],
    "mem_write.csv":     ["timestamp", "GPA", "size", "MMIO_flag", "page_type", "access_type"],
}


def stage_extract(workers: int = 8) -> None:
    """Run Agentic SABRE's current extractor with the pre-fix column schema and
    window function (git show 6dbdc40^:data_pipeline/extract_ransmap_full.py)."""
    sys.path.insert(0, str(AGENTIC_SABRE_ROOT / "data_pipeline"))
    import extract_ransmap_full as ex

    def pre_fix_window(fname, win):
        feats = {}
        if fname == "ata_read.csv":
            feats["avg_read_throughput"] = float(win["size"].sum()) / ex.WINDOW_SIZE
            feats["read_LBA_variance"] = ex._safe_var(win["LBA"])
        elif fname == "ata_write.csv":
            feats["avg_write_throughput"] = float(win["size"].sum()) / ex.WINDOW_SIZE
            feats["write_LBA_variance"] = ex._safe_var(win["LBA"])
            feats["write_entropy_mean"] = float(win["entropy"].mean()) if not win.empty else 0.0
        elif fname in ("mem_read.csv", "mem_write.csv", "mem_readwrite.csv", "mem_exec.csv"):
            op = fname.replace("mem_", "").replace(".csv", "")
            prefix = f"mem_{op}"
            feats[f"{prefix}_GPA_variance"] = ex._safe_var(win["GPA"])
            feats[f"{prefix}_count"] = float(len(win))
            if op in ("read", "write", "readwrite"):
                feats[f"{prefix}_entropy_mean"] = _shannon_entropy(win["size"])
        return feats

    ex.CSV_SCHEMA = PRE_FIX_SCHEMA
    ex._extract_window = pre_fix_window  # module global; forked workers inherit it
    MISALIGNED.mkdir(parents=True, exist_ok=True)
    sys.argv = ["extract_ransmap_full.py", "--root", str(DATA_DIR / "RanSMAP" / "dataset"),
                "--output", str(MISALIGNED), "--workers", str(workers)]
    ex.main()


# -- behavioural: training -----------------------------------------------------------

def _ckpt_dir(variant: str) -> Path:
    return DEFECT_DIR / f"behavioural_{variant}"


def _parquet(variant: str) -> Path:
    return (MISALIGNED if variant == "defect" else DATA_DIR / "ransmap_extracted") / "ransmap_train.parquet"


def stage_behavioural() -> None:
    os.chdir(AGENTIC_SABRE_ROOT)  # retrain_behavioural reads splits/ relative to it
    import retrain_behavioural as rb
    out = {}
    for variant in ("defect", "corrected"):
        rb.PARQUET, rb.CKPT_DIR = str(_parquet(variant)), _ckpt_dir(variant)
        for split in BEH_SPLITS:
            rb.main(split)
        meta = json.loads((_ckpt_dir(variant) / "metadata.json").read_text())
        out[variant] = {s: meta[f"behavioral_{s}"]["test_auc"] for s in BEH_SPLITS}
    _save("behavioural", out)


# -- knowledge ------------------------------------------------------------------------

def _train_knowledge(features: list[str], seed: int) -> float:
    """train_knowledge_agent.py's procedure (70/15/15 split stratified on the
    label with seed 42, train-only scaling and SMOTE, CNNKnowledgeAgent, Adam,
    early stopping on validation loss), with the model's initialisation and
    batch order seeded by `seed`; held-out AUROC of the MC-Dropout mean (T=10),
    as make_numbers.py scores the deployed Knowledge agent."""
    import torch
    import torch.nn as nn
    from imblearn.over_sampling import SMOTE
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader, TensorDataset

    from Agentic_SABRE.knowledge_features import RANSKNOW_CSV, ransomware_context_label
    from train_knowledge_agent import CNNKnowledgeAgent

    df = pd.read_csv(RANSKNOW_CSV)
    y = ransomware_context_label(df).astype(int)
    X = df[features].fillna(0)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)
    sc = StandardScaler()
    X_tr, X_va, X_te = (sc.fit_transform(X_tr).astype(np.float32), sc.transform(X_va).astype(np.float32),
                        sc.transform(X_te).astype(np.float32))
    X_tr, y_tr = SMOTE(random_state=42).fit_resample(X_tr, y_tr.values)

    torch.manual_seed(seed)
    np.random.seed(seed)
    t = lambda a: torch.tensor(a).unsqueeze(1)
    loader = DataLoader(TensorDataset(t(X_tr), torch.tensor(y_tr.astype(np.float32))), batch_size=32, shuffle=True)
    model = CNNKnowledgeAgent(input_dim=X_tr.shape[1])
    opt, loss_fn = torch.optim.Adam(model.parameters(), lr=1e-3), nn.BCELoss()
    xv, yv = t(X_va), torch.tensor(y_va.values.astype(np.float32))
    best, best_state, wait = float("inf"), None, 0
    for _ in range(30):
        model.train()
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(xv), yv).item()
        if vl < best:
            best, best_state, wait = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(best_state)
    model.train()  # MC Dropout
    with torch.no_grad():
        p = torch.stack([model(t(X_te)) for _ in range(10)]).mean(0).numpy()
    return float(roc_auc_score(y_te.values, p))


def stage_knowledge() -> None:
    os.chdir(AGENTIC_SABRE_ROOT)
    from Agentic_SABRE.knowledge_features import KNOWLEDGE_FEATURES, LABEL_SOURCE_COLUMNS
    out = {"defect": [_train_knowledge(KNOWLEDGE_FEATURES + LABEL_SOURCE_COLUMNS, s) for s in SEEDS],
           "corrected": [_train_knowledge(KNOWLEDGE_FEATURES, s) for s in SEEDS]}
    _save("knowledge", out)


# -- fused ------------------------------------------------------------------------------

def stage_fused() -> None:
    import joblib
    import torch
    from sklearn.metrics import roc_auc_score

    import ransmap_scores
    base = ransmap_scores.base
    original_parquet = base.RANSMAP

    def loader(variant):
        def load_behavioral(split):
            m = base.CNNBehavioral(base.META["behavioral_input_dim"])
            m.load_state_dict(torch.load(str(_ckpt_dir(variant) / f"behavioral_cnn_{split}.pt"), map_location="cpu"))
            m.eval()
            return m, joblib.load(str(_ckpt_dir(variant) / f"behavioral_scaler_{split}.joblib"))
        return load_behavioral

    out = {}
    for variant in ("defect", "corrected"):
        base.RANSMAP = str(_parquet(variant))
        base.load_behavioral = loader(variant)
        out[variant] = []
        for seed in SEEDS:
            sc = ransmap_scores.fused_scores("family_holdout", seed)
            out[variant].append(float(roc_auc_score(sc.y_test, sc.risk_test)))
    base.RANSMAP = original_parquet
    _save("fused", out)


# -- table ------------------------------------------------------------------------------

def stage_table() -> None:
    raw = _raw()
    audit = json.loads((AGENTIC_SABRE_ROOT / "results" / "audit_semantic_name_leak.json").read_text())
    sem = {v: [r["held_out_mc"]["auroc"] for r in audit[k]] for v, k in (("defect", "with_name"),
                                                                         ("corrected", "without_name"))}
    rows = []

    def add(agent, split, defect, d, c):
        d, c = np.atleast_1d(d), np.atleast_1d(c)
        rows.append({"agent": agent, "split": split, "defect": defect, "n": len(d),
                     "with_defect": d.mean(), "with_defect_std": d.std(ddof=1) if len(d) > 1 else 0.0,
                     "corrected": c.mean(), "corrected_std": c.std(ddof=1) if len(c) > 1 else 0.0})

    add("semantic", "rdset_heldout", "name embedded", sem["defect"], sem["corrected"])
    add("knowledge", "ransknow_heldout", "label sources as inputs", raw["knowledge"]["defect"],
        raw["knowledge"]["corrected"])
    for split in ("random_stratified", "family_holdout"):
        add("behavioural", split, "column shift", raw["behavioural"]["defect"][split],
            raw["behavioural"]["corrected"][split])
    add("fused", "family_holdout", "column shift", raw["fused"]["defect"], raw["fused"]["corrected"])
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "data_defects.csv", index=False)
    print(df.round(4).to_string(index=False))


STAGES = {"extract": stage_extract, "behavioural": stage_behavioural, "knowledge": stage_knowledge,
          "fused": stage_fused, "table": stage_table}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (STAGES if which == "all" else [which]):
        print(f"\n===== {name} =====", flush=True)
        STAGES[name]()
