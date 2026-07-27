# Hardware-Attested Agentic SABRE

**A Zero Trust Framework for Ransomware Detection in Protected Virtual Machines**

**Author:** Henry Kabuye — henrinnes@yahoo.co.uk

This project extends [Agentic SABRE](https://github.com/Henrinnes/Agentic_SABRE)
(published in *Expert Systems with Applications*, 2026) with a hardware-rooted
Zero Trust layer: TPM/vTPM-style platform attestation combined with the
existing uncertainty-aware ransomware risk score to gate key release and
containment decisions for workloads running in Protected Virtual Machines.

Full rationale, research questions, experiment plan, and dissertation
structure: [`docs/Hardware_Attested_Agentic_SABRE_Project_Structure.pdf`](docs/Hardware_Attested_Agentic_SABRE_Project_Structure.pdf).

## Architecture

```
Protected VM / Workload Boundary
  -> Runtime telemetry window: storage + memory features (RanSMAP, 16D)
  -> Agentic SABRE Behavioural Agent (MC Dropout)                [src/agentic_sabre]
  -> Score pool: p_sem, sigma_sem, p_beh, sigma_beh, p_know, sigma_know
  -> Decision MLP + temperature calibration -> risk score + max uncertainty

TPM/vTPM Trust Layer                                             [src/tpm]
  -> Simulated PCR measurement, trusted baseline comparison
  -> Nonce-bound quote, verifier (pass/fail), key-release gate

Zero Trust Policy Engine                                         [src/policy]
  -> Inputs: attestation status, fused risk, max uncertainty, conformal set
  -> Actions: Allow, Monitor, Quarantine, Deny Key, Escalate, Isolate

End-to-end pipeline                                               [src/pipeline]
  -> Wires the three layers together per the Section 10 pseudo-flow
```

## Repository layout

| Path | Purpose |
|---|---|
| `src/agentic_sabre/` | Baseline Behavioural/Decision/Knowledge agents, orchestrators, feedback store — copied from [Agentic_SABRE](https://github.com/Henrinnes/Agentic_SABRE) (WP3 starting point). |
| `src/tpm/` | TPM/vTPM attestation simulator: PCR vectors, trusted baseline, nonce-bound quotes, verifier, key release (WP5). |
| `src/policy/` | Zero Trust policy engine and conformal-result type (WP6/WP8). |
| `src/pipeline/` | End-to-end integration wiring SABRE output + attestation + policy into one decision (Experiment 13). |
| `data/` | RanSMAP / RDset / RansKnow inputs and preprocessed splits (WP2). Not tracked in git. |
| `notebooks/` | Exploratory and reproducibility notebooks. |
| `configs/` | Policy thresholds and experiment configs. |
| `results/`, `figures/` | Experiment outputs and plots (WP7-WP9, Section 16). Not tracked in git. |
| `report/` | Final write-up (Section 15 chapter structure). |
| `docs/` | Source planning documents (PDF/DOCX). |
| `tests/` | Unit and integration tests for `src/tpm`, `src/policy`, `src/pipeline`. |

## Status against the work packages (plan Section 8)

| WP | Name | Status |
|---|---|---|
| WP1 | Scope and literature | Captured in `docs/` plan. |
| WP2 | Dataset pipeline | Not started — needs RanSMAP/RDset/RansKnow access. |
| WP3 | SABRE baseline | Baseline package copied into `src/agentic_sabre/`; reproduction run pending WP2. |
| WP4 | Uncertainty and triage | Not started — depends on WP2/WP3. |
| WP5 | TPM/vTPM trust layer | **Implemented and tested** (`src/tpm/simulator.py`). |
| WP6 | Zero Trust policy | **Implemented and tested** (`src/policy/zero_trust.py`, `src/pipeline/integration.py`). |
| WP7 | Robustness experiments | Not started — depends on WP2/WP3. |
| WP8 | Feedback and safety | Conformal result type stubbed (`src/policy/conformal.py`); full Mondrian conformal predictor pending. |
| WP9 | Optional hardware demo | Not started. |
| WP10 | Final write-up | Not started. |

## Running the tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install pytest
.venv/bin/python -m pytest
```

`pytest.ini` puts `src/` on the path, so `src/tpm`, `src/policy`,
`src/pipeline`, and `src/agentic_sabre` import as top-level packages
(e.g. `from tpm.simulator import TPMSimulator`).

## Requirements

See plan Section 12: 16 GB RAM / 4-core CPU / 50-100 GB disk minimum;
Python 3.10+; Ubuntu 22.04/24.04 recommended for TPM tooling (`swtpm`,
`tpm2-tools`) if the optional hardware/software-TPM demo (WP9) is pursued.
