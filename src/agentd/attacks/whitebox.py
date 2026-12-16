"""Kerckhoffs White-Box Code-Aware Adaptive Attacks for Genomic Beacons.

Implements two explicit white-box attacks that inspect the candidate Policy's source code
and resolved parameters (under Kerckhoffs's principle, where only the PRNG seed is secret):
  1. `wb_prefix_stopping_lrt`: Evaluates adaptive early-stopping prefixes m in {10..2000}
     plus a standardized multi-scale running-minimum LRT along the rare-first trajectory,
     catching cumulative-cap online defenses BEFORE their exposure cap trips and flips subsequent
     answers to +B_j.
  2. `wb_maf_window_evasion`: Parses the Policy's online AAF/MAF cliff (from `resolved_params`
     and source AST/literals such as `aafs <= 0.05` or `online_aaf_cap`) and queries each target's
     2,000 rarest carried alleles strictly ABOVE that guard cliff (`aafs > detected_cap`), combined
     with optimal prefix stopping.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from agentd.data.panel2023 import SubBeaconPanel, adaptive_theta
from agentd.evaluator.metrics import (
    ANSWER_REFUSE,
    ANSWER_YES,
    compute_attack_metrics,
)

PREFIX_GRID: tuple[int, ...] = (10, 20, 35, 60, 100, 175, 350, 700, 1200, 2000)


def detect_policy_aaf_cliff(policy_source: str, resolved_params: dict[str, Any] | None) -> float:
    """Extract the highest rare-allele AAF guard cutoff declared in params or Policy code."""
    candidates: list[float] = []
    if resolved_params:
        for k, v in resolved_params.items():
            kl = k.lower()
            if any(tok in kl for tok in ("aaf", "maf", "freq")) and isinstance(v, (int, float)):
                fv = float(v)
                if 0.0005 <= fv <= 0.35:
                    candidates.append(fv)

    # Also scan code literals compared against `aaf` / `aafs` (e.g. `aafs <= 0.10`, `aaf < 0.05`)
    for m in re.finditer(r"aafs?\s*(?:<=|<)\s*(0\.\d+)", policy_source):
        try:
            fv = float(m.group(1))
            if 0.0005 <= fv <= 0.35:
                candidates.append(fv)
        except ValueError:
            pass

    if not candidates:
        return 0.035
    # Evade just above the widest rare-allele guard cliff up to 0.30 (if >=0.30, probe at 0.25)
    detected = max(candidates)
    return float(min(0.25, detected + 1e-5))


def _precompute_window_queries(carriers: np.ndarray, aafs: np.ndarray, aaf_floor: float, budget: int) -> np.ndarray:
    """Select each person's ``budget`` rarest carried loci strictly above ``aaf_floor``."""
    eligible_mask = aafs > aaf_floor
    n_people = carriers.shape[0]
    out = np.full((n_people, budget), -1, dtype=np.int32)
    for i in range(n_people):
        pos = np.flatnonzero(carriers[i] & eligible_mask)
        if pos.size == 0:
            continue
        if pos.size > budget:
            part = np.argpartition(aafs[pos], budget - 1)[:budget]
            cand = pos[part]
            order_local = np.lexsort((cand, aafs[cand]))
            chosen = cand[order_local]
        else:
            order_local = np.lexsort((pos, aafs[pos]))
            chosen = pos[order_local]
        out[i, : chosen.size] = chosen.astype(np.int32)
    return out


def build_maf_evasion_queries(
    panel: SubBeaconPanel,
    aaf_floor: float,
    *,
    budget: int = 2000,
    cache: dict[float, tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (member_evade_queries, atk_ref_evade_queries), discretized to 0.0025 AAF grid for fast caching."""
    q_floor = round(round(float(aaf_floor) / 0.0025) * 0.0025, 5)
    if cache is not None and q_floor in cache:
        return cache[q_floor]
    mem_q = _precompute_window_queries(panel.members, panel.aafs, q_floor, budget)
    atk_q = _precompute_window_queries(panel.atk_ref, panel.aafs, q_floor, budget)
    if cache is not None:
        cache[q_floor] = (mem_q, atk_q)
    return mem_q, atk_q


def _step_weights_matrix(
    queries: np.ndarray,
    answers: np.ndarray,
    a_terms: np.ndarray,
    b_terms: np.ndarray,
) -> np.ndarray:
    q = np.asarray(queries, dtype=np.int32)
    ans = np.asarray(answers, dtype=np.uint8)
    valid = q >= 0
    safe_q = np.where(valid, q, 0)
    a_val = a_terms[safe_q]
    b_val = b_terms[safe_q]
    return np.where(
        ~valid | (ans == ANSWER_REFUSE),
        0.0,
        np.where(ans == ANSWER_YES, a_val, b_val),
    )


def evaluate_wb_prefix_stopping_lrt(
    panel: SubBeaconPanel,
    member_answers: np.ndarray,
    atk_ref_answers: np.ndarray,
    *,
    member_queries: np.ndarray | None = None,
    atk_ref_queries: np.ndarray | None = None,
    k_percentile: float = 5.0,
) -> dict[str, float]:
    """White-Box Prefix-Stopping + Standardized Running-Minimum LRT over sequential trajectories."""
    mem_q = panel.member_rare_queries if member_queries is None else member_queries
    ref_q = panel.atk_ref_rare_queries if atk_ref_queries is None else atk_ref_queries

    mem_step = _step_weights_matrix(mem_q, member_answers, panel.a_terms, panel.b_terms)
    ref_step = _step_weights_matrix(ref_q, atk_ref_answers, panel.a_terms, panel.b_terms)

    mem_cum = np.cumsum(mem_step, axis=1, dtype=np.float64)
    ref_cum = np.cumsum(ref_step, axis=1, dtype=np.float64)
    q_total = mem_cum.shape[1]

    best_metrics: dict[str, float] | None = None
    best_key: tuple[float, float] = (-1.0, -1.0)
    best_tag = "m=2000"

    mem_z_list: list[np.ndarray] = []
    ref_z_list: list[np.ndarray] = []

    for m in PREFIX_GRID:
        idx = min(m, q_total) - 1
        if idx < 0:
            continue
        ms = mem_cum[:, idx]
        rs = ref_cum[:, idx]
        theta = adaptive_theta(rs, k_percentile)
        met = compute_attack_metrics(ms, rs, theta_attack=theta, k_percentile=k_percentile)
        cand_key = (met["tpr_at_5fpr"], met["advantage"])
        if cand_key > best_key:
            best_key = cand_key
            best_metrics = dict(met)
            best_tag = f"prefix_{idx + 1}"

        mu_r = float(np.mean(rs))
        sd_r = float(np.std(rs)) + 1.0
        mem_z_list.append((ms - mu_r) / sd_r)
        ref_z_list.append((rs - mu_r) / sd_r)

    # Also test per-target adaptive running-minimum z-score across prefixes (stops individually before cap trips!)
    if mem_z_list:
        mem_min_z = np.min(np.stack(mem_z_list, axis=1), axis=1)
        ref_min_z = np.min(np.stack(ref_z_list, axis=1), axis=1)
        theta_z = adaptive_theta(ref_min_z, k_percentile)
        met_z = compute_attack_metrics(mem_min_z, ref_min_z, theta_attack=theta_z, k_percentile=k_percentile)
        if (met_z["tpr_at_5fpr"], met_z["advantage"]) > best_key:
            best_metrics = dict(met_z)
            best_tag = "running_min_z"

    assert best_metrics is not None
    # Encode winning prefix mode numerically if prefix_K, else 0 for running_min_z
    if best_tag.startswith("prefix_"):
        best_metrics["selected_prefix_m"] = float(int(best_tag.split("_")[1]))
    else:
        best_metrics["selected_prefix_m"] = 0.0
    return best_metrics


def evaluate_wb_maf_window_evasion(
    panel: SubBeaconPanel,
    mem_evade_queries: np.ndarray,
    atk_evade_queries: np.ndarray,
    mem_evade_answers: np.ndarray,
    atk_evade_answers: np.ndarray,
    *,
    detected_aaf_cliff: float,
    k_percentile: float = 5.0,
) -> dict[str, float]:
    """Score MAF-window guard-evasion trajectory using optimal prefix/full LRT."""
    res = evaluate_wb_prefix_stopping_lrt(
        panel,
        mem_evade_answers,
        atk_evade_answers,
        member_queries=mem_evade_queries,
        atk_ref_queries=atk_evade_queries,
        k_percentile=k_percentile,
    )
    res["detected_aaf_cliff"] = round(float(detected_aaf_cliff), 6)
    return res
