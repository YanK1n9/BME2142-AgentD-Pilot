# AgentD — BME2142 Pilot Study Code & Reproduction Package

**Author:** Guoyan Wang (Student ID: 2024291046)
**Project:** A Self-Designing, Self-Adjusting LLM Defense Agent for Genomic Beacons (Topic 6)

## Contents
- `src/agentd/`: Core package (data loader, LRT attacks, sandboxed Policy contract & worker, baselines, evaluator harness, LLM design agent, Random/TPE search baselines).
- `configs/`: Frozen zero-leakage split specifications (`protocol_v1.json`, `tune_split_v1.json`, `heldout_split_v1.json`).
- `scripts/`:
  - `check_donor_overlap.py`: Donor alignment & deduplication against 1000 Genomes Phase 3 chr10.
  - `freeze_protocol_v1.py`: Generates frozen disjoint tune vs. sealed held-out Sub-Beacon splits.
  - `run_sanity_checks.py`: Runs the 7 evaluator sanity gates.
  - `run_pilot_curves.py`: Evaluates static baselines (RF, SF, SPG-B, SPG-LD) and Random/TPE search.
  - `run_design_agent.py`: Executes the offline LLM design layer (`feedback_library_reflection`).
  - `overlay_llm_pilot.py`: Generates Figure 1 (`privacy_utility_curve_with_llm.png`).
- `tests/`: Automated sandbox admission tests (`test_sandbox_admission.py`) and privacy-firewall / zero-leakage tests (`test_agent_and_leakage.py`).
- `artifacts/pilot/` & `artifacts/runs/`: Secret-free raw JSONL evaluation logs, summary JSONs, and plots reproducing Table 1 and Figure 1 of the proposal report.

## Dataset Access
Download the public Beacon2023 chr10 benchmark (Venkatesaramani et al., 2023) from:
- https://zenodo.org/records/7510802

1000 Genomes Project Phase 3 (used for chr10 donor audit):
- https://www.internationalgenome.org/data-portal/data-collection/phase-3

## Quick Reproduction
```bash
python -m venv .venv
.venv/Scripts/activate   # or: source .venv/bin/activate
pip install -e .

# 1. Run sandbox admission & zero-leakage unit tests
pytest tests/test_sandbox_admission.py tests/test_agent_and_leakage.py

# 2. Run evaluator sanity gates (requires Zenodo 7510802 data path)
python scripts/run_sanity_checks.py

# 3. Reproduce static & Random/TPE pilot curves (Table 1 & Figure 1)
python scripts/run_pilot_curves.py

# 4. Run live LLM design layer (requires API key in environment; never committed)
python scripts/run_design_agent.py --tau 0.99 --arm feedback_library_reflection --reasoning-effort low
python scripts/overlay_llm_pilot.py
```
