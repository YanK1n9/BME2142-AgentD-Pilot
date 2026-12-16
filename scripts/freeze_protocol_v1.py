"""Freeze AgentD Protocol v1 and disjoint zero-leakage donor splits.

Reads artifacts/donor_overlap_audit.json, verifies zero overlap with GameModel's
177 permanently frozen donors and 926 E70 test donors, and creates:
  - configs/protocol_v1.json       (public protocol parameters and hashes)
  - configs/tune_split_v1.json     (Tune Sub-Beacon: 100 members, 49 def_ref, 60 atk_ref)
  - configs/heldout_split_v1.json  (Held-out Sub-Beacon: 100 members, 49 def_ref, 60 atk_ref;
                                    sealed for scripts/run_heldout_once.py only)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "artifacts" / "donor_overlap_audit.json"
CONFIGS_DIR = ROOT / "configs"

MASTER_SEED = 20261209
N_MEMBERS = 100
N_DEF_REF = 49
N_ATK_REF = 60


def sha256_ints(values: list[int]) -> str:
    arr = np.asarray(values, dtype=np.int64)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def main() -> int:
    if not AUDIT_PATH.exists():
        raise FileNotFoundError(f"Run scripts/check_donor_overlap.py first: missing {AUDIT_PATH}")

    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    clean_in = sorted(int(x) for x in audit["clean_zenodo_row_indices"]["in_pop_excluding_177_and_926"])
    clean_not = sorted(int(x) for x in audit["clean_zenodo_row_indices"]["not_in_pop_excluding_177_and_926"])

    need_in = 2 * N_MEMBERS
    need_not = 2 * (N_DEF_REF + N_ATK_REF)
    if len(clean_in) < need_in or len(clean_not) < need_not:
        raise ValueError(
            f"Insufficient clean donors: have {len(clean_in)}/{need_in} members, "
            f"{len(clean_not)}/{need_not} references"
        )

    ss = np.random.SeedSequence([MASTER_SEED, 1])
    rng_in, rng_not = [np.random.default_rng(child) for child in ss.spawn(2)]

    perm_in = [clean_in[i] for i in rng_in.permutation(len(clean_in))[:need_in]]
    perm_not = [clean_not[i] for i in rng_not.permutation(len(clean_not))[:need_not]]

    tune_members = sorted(perm_in[:N_MEMBERS])
    held_members = sorted(perm_in[N_MEMBERS:2 * N_MEMBERS])

    ref_per_split = N_DEF_REF + N_ATK_REF
    tune_ref_pool = perm_not[:ref_per_split]
    held_ref_pool = perm_not[ref_per_split:2 * ref_per_split]

    tune_def_ref = sorted(tune_ref_pool[:N_DEF_REF])
    tune_atk_ref = sorted(tune_ref_pool[N_DEF_REF:])
    held_def_ref = sorted(held_ref_pool[:N_DEF_REF])
    held_atk_ref = sorted(held_ref_pool[N_DEF_REF:])

    # Strict disjointness assertions
    assert set(tune_members).isdisjoint(held_members)
    assert len(set(tune_def_ref) | set(tune_atk_ref) | set(held_def_ref) | set(held_atk_ref)) == need_not

    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    tune_doc = {
        "schema": "agentd-subbeacon-split/1",
        "split": "tune",
        "master_seed": MASTER_SEED,
        "donor_exclusion": "excludes_gamemodel_reserved_177_and_e70_test_926",
        "counts": {"members": N_MEMBERS, "def_ref": N_DEF_REF, "atk_ref": N_ATK_REF},
        "zenodo_in_pop_member_rows": tune_members,
        "zenodo_not_in_pop_def_ref_rows": tune_def_ref,
        "zenodo_not_in_pop_atk_ref_rows": tune_atk_ref,
        "sha256": {
            "members": sha256_ints(tune_members),
            "def_ref": sha256_ints(tune_def_ref),
            "atk_ref": sha256_ints(tune_atk_ref),
        },
    }

    held_doc = {
        "schema": "agentd-subbeacon-split/1",
        "split": "heldout",
        "sealed_notice": "RESTRICTED: Only scripts/run_heldout_once.py may load this file.",
        "master_seed": MASTER_SEED,
        "donor_exclusion": "excludes_gamemodel_reserved_177_and_e70_test_926",
        "counts": {"members": N_MEMBERS, "def_ref": N_DEF_REF, "atk_ref": N_ATK_REF},
        "zenodo_in_pop_member_rows": held_members,
        "zenodo_not_in_pop_def_ref_rows": held_def_ref,
        "zenodo_not_in_pop_atk_ref_rows": held_atk_ref,
        "sha256": {
            "members": sha256_ints(held_members),
            "def_ref": sha256_ints(held_def_ref),
            "atk_ref": sha256_ints(held_atk_ref),
        },
    }

    protocol_doc = {
        "schema": "agentd-evaluation-protocol/1",
        "version": "1.0.0",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "master_seed": MASTER_SEED,
        "tracks": {
            "track1_main": "Beacon2023 (Venkatesaramani & Wan et al. 2023, Zenodo 7510802, 1,338,843 chr10 SNVs)",
            "track2_extended": "Beacon2025 (ciceklab 2025, native N=40 CEU 4,029,840 SNVs, reported separately)",
        },
        "donor_discipline": {
            "zenodo_total_matched_1000g": 800,
            "excluded_gamemodel_reserved_177_overlap": audit["combined_800_overlap"]["overlap_reserved_177"],
            "excluded_gamemodel_e70_test_926_overlap": audit["combined_800_overlap"]["overlap_e70_test_926"],
            "clean_in_pop_available": len(clean_in),
            "clean_not_in_pop_available": len(clean_not),
            "sub_beacon_sizes": {"members": N_MEMBERS, "def_ref": N_DEF_REF, "atk_ref": N_ATK_REF},
            "tune_split_file": "configs/tune_split_v1.json",
            "tune_split_sha256": tune_doc["sha256"],
            "heldout_split_file": "configs/heldout_split_v1.json",
            "heldout_split_sha256": held_doc["sha256"],
        },
        "utility": {
            "definition": "Mean share of S4 benign stream queries answered truthfully (flip and refuse both count as non-truthful)",
            "s4_profiles": ["user_l0.2", "user_l0.6", "user_l1.0"],
            "sessions_per_profile": 10,
            "queries_per_session": 1000,
            "total_benign_queries": 30000,
            "target_thresholds": [0.99, 0.95],
            "pilot_curve_range": [0.90, 0.999],
        },
        "attacks": {
            "lrt_delta": 1e-6,
            "adaptive_k_percentile": 5.0,
            "fixed_lrt_threshold_n100": -100.0,
            "sequential_query_budget": 2000,
            "adjustment_interval_k": 250,
            "round0_design_attacks": ["lrt_fixed_full", "lrt_adaptive_full", "lrt_sequential_rare"],
            "round1_adversarial_addition": ["correl_ld_visible"],
            "heldout_blind_attacks": ["sybil_multisession_split", "posterior_refusal_ld_hybrid"],
        },
        "privacy_metrics": {
            "primary_risk": "worst-case tpr_at_5fpr across active tuning attacks (with atk_ref n=60 -> exact 3/60 = 5.0% FPR cutoff)",
            "secondary_risk": "worst-case membership_advantage (TPR - FPR at attack threshold and empirical KS sup)",
            "coverage_metric": "worst-case exposed_strict_rate = 1 - privacy_strict",
        },
        "sandbox_and_budget": {
            "isolation": "AST static whitelist + python -I isolated subprocess + wall-clock/memory watchdog",
            "timeout_seconds": 45.0,
            "max_memory_mb": 3072,
            "pilot_eval_budget": 10,
            "pilot_seeds": [0],
            "formal_eval_budget": 20,
            "formal_seeds": [0, 1, 2],
            "rejected_candidates_count_against_budget": True,
            "primary_model": "deepseek-flash",
            "cross_model_extension": "qwen-plus",
        },
    }

    (CONFIGS_DIR / "tune_split_v1.json").write_text(
        json.dumps(tune_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (CONFIGS_DIR / "heldout_split_v1.json").write_text(
        json.dumps(held_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (CONFIGS_DIR / "protocol_v1.json").write_text(
        json.dumps(protocol_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(protocol_doc["donor_discipline"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
