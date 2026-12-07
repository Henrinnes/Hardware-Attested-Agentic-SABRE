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
| `src/tpm/` | TPM/vTPM trust layer: hash-based simulator (WP5) and a real tpm2-tools backend with separate attester (local swtpm, or a VM's vTPM over SSH) and verifier (WP9). |
| `scripts/vtpm_vm/` | Build, boot and drive the Secure Boot + vTPM QEMU/KVM guest used by `experiment_vm_attestation.py`. |
| `src/policy/` | Zero Trust policy engine and conformal-result type (WP6/WP8). |
| `src/pipeline/` | End-to-end integration wiring SABRE output + attestation + policy into one decision (Experiment 13). |
| `data/` | RanSMAP / RDset / RansKnow inputs and preprocessed splits (WP2). Not tracked in git. |
| `notebooks/` | Exploratory and reproducibility notebooks. |
| `configs/` | Policy thresholds and experiment configs. |
| `results/`, `figures/` | Experiment outputs and plots (WP7-WP9, Section 16). Not tracked in git. |
| `report/` | Final write-up (Section 15 chapter structure). |
| `docs/` | Source planning documents (PDF/DOCX). |
| `tests/` | Unit and integration tests for `src/tpm`, `src/policy`, `src/pipeline`. |
| `paper/` | AAAI-27 submission: `main.tex`, `references.bib`, `figures/`, and the official `aaai27_authorkit/` (style files + sample PDFs), synced to Overleaf via GitHub. |

## Status against the work packages (plan Section 8)

| WP | Name | Status |
|---|---|---|
| WP1 | Scope and literature | **Done.** Plan in `docs/`; related work in the TDSC draft. |
| WP2 | Dataset pipeline | **Done.** RanSMAP, RDset and RansKnow are loaded through Agentic SABRE's pipeline (set `AGENTIC_SABRE_ROOT`). Three data defects were found, fixed, and their effect measured (`experiment_data_defects.py`, `results/data_defects.csv`). |
| WP3 | SABRE baseline | **Done.** Full three-agent replication on held-out RanSMAP (`experiment_ransmap_three_agent.py`). |
| WP4 | Uncertainty and triage | **Done.** MC-Dropout fused scores (`ransmap_scores.py`), triage against five machine-learning baselines and a learned escalation boundary, multi-seed confidence intervals, capacity-constrained and session-level detection, cost and threshold sensitivity. |
| WP5 | TPM/vTPM trust layer | **Done and tested.** Simulator (`src/tpm/simulator.py`) and real tpm2-tools backend (`src/tpm/real_attestation.py`). |
| WP6 | Zero Trust policy | **Done and tested** (`src/policy/zero_trust.py`, `src/pipeline/integration.py`). |
| WP7 | Robustness experiments | **Done.** Replay, partial PCR corruption and evasive score populations against the trust layer and policy (`experiment_robustness.py`); replay, forged PCR report and impostor TPM on the vTPM guest (`experiment_vm_attestation.py`); feature-space adversarial attack on the Behavioural agent (`experiment_ransmap_adversarial.py`). |
| WP8 | Feedback and safety | **Mostly done.** Mondrian conformal calibration on the fused risk score and a conformal-gate ablation run in the experiments (`experiment_ransmap_conformal_fused.py`, `experiment_conformal_ablation.py`). A ransomware verdict extends PCR 15, so the TPM refuses key release until a remediation reboot. Open: `src/policy/conformal.py` still builds its set from fixed thresholds, and analyst feedback (`feedback_store.py`) is not wired into the pipeline. |
| WP9 | Optional hardware demo | **Done on a vTPM guest.** Real TPM 2.0 attestation and key release inside a Secure Boot QEMU/KVM guest (`experiment_vm_attestation.py`). Open: not yet run in an SEV-SNP or TDX confidential VM. |
| WP10 | Final write-up | **In progress.** IEEE TDSC draft written (`paper_tdsc/`), planned for submission. Dissertation report (`report/`) not started. |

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

## Real TPM attestation

`src/tpm/real_attestation.py` splits the trust boundary into a
`Tpm2Attester` (owns the TPM: provisions an EK and a *restricted* AK,
quotes, activates credentials, seals/unseals) and a `Tpm2Verifier` (judges
only signed evidence: enrolls the AK by credential activation, verifies
quotes with `tpm2_checkquote`, compares the *quoted* PCRs with the
baseline, and releases keys wrapped to the attested TPM).

Host swtpm (hand-extended PCRs):

```bash
swtpm socket --tpm2 --tpmstate dir=/tmp/tpmstate \
    --ctrl type=tcp,port=2322 --server type=tcp,port=2321 \
    --flags not-need-init,startup-clear --daemon
.venv/bin/python src/pipeline/experiment_real_attestation.py
```

VM with a measured Secure Boot chain (needs `qemu-system-x86`, `ovmf`,
`swtpm-tools`, `cloud-image-utils` and `/dev/kvm`):

```bash
./scripts/vtpm_vm/create_vm.sh ~/tpm-vm
./scripts/vtpm_vm/run_vm_experiment.sh ~/tpm-vm swtpm:host=localhost,port=2321
```

The VM run enrolls the guest, then reboots it with Secure Boot on, off and
on again, runs replay / forged-PCR-report / impostor-TPM attacks, and has
a SABRE ransomware verdict extend PCR 15 (a non-resettable containment
register) so the guest's TPM refuses key release until a remediation
reboot. Results: `results/vm_attestation.csv` and
`results/vm_attestation_latency.csv`.

## AAAI-27 paper

`paper/main.tex` is an anonymous AAAI-27 submission built on the official
`AuthorKit27` (`aaai2027.sty`/`aaai2027.bst`, downloaded 2026-07-27). It reports:

- The published SABRE baseline (semantic/behavioural/knowledge agent AUROC,
  3-agent triage balanced accuracy), cited anonymously as prior work.
- A new Monte Carlo evaluation of the Zero Trust policy engine across
  simulated benign/ransomware-like score populations under trusted/untrusted
  platform conditions (`src/pipeline/experiment_zero_trust_integration.py`,
  results in `results/zero_trust_integration_results.csv`).
- An end-to-end latency micro-benchmark (`results/latency_benchmark.csv`).
- Two figures: the layered architecture (`paper/figures/architecture.png`,
  source `architecture.drawio`) and the trusted-platform triage regions
  (`paper/figures/triage_regions.pdf`, from `src/pipeline/plot_triage_regions.py`).

This sandboxed environment has no `pdflatex` (only `tectonic`, which cannot
satisfy `aaai2027.sty`'s hard pdfTeX-engine check) — compile in Overleaf
after syncing from GitHub. Structural checks done locally: balanced
braces/environments, every `\cite` key resolves in `references.bib`, both
`\includegraphics` targets exist. AAAI-27 full-paper deadline: **2026-07-28**.

## Requirements

See plan Section 12: 16 GB RAM / 4-core CPU / 50-100 GB disk minimum;
Python 3.10+; Ubuntu 22.04/24.04 recommended for TPM tooling (`swtpm`,
`tpm2-tools`) if the optional hardware/software-TPM demo (WP9) is pursued.
