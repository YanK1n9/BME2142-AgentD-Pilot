"""Privacy risk and benign-stream utility metrics for AgentD."""
from __future__ import annotations

import math
import numpy as np

from agentd.data.panel2023 import adaptive_theta

ANSWER_NO = 0
ANSWER_YES = 1
ANSWER_REFUSE = 2


def compute_attack_metrics(
    member_scores: np.ndarray,
    atk_ref_scores: np.ndarray,
    *,
    theta_attack: float | None = None,
    k_percentile: float = 5.0,
    fpr_target: float = 0.05,
) -> dict[str, float]:
    """Compute tie-safe privacy risk metrics (lower score = stronger membership evidence).

    Tie safety: strict ``score < threshold`` ensures constant/tied scores produce
    FPR = 0 and TPR = 0, never exceeding ``fpr_target``.
    """
    mem = np.asarray(member_scores, dtype=np.float64)
    ref = np.asarray(atk_ref_scores, dtype=np.float64)
    if mem.ndim != 1 or ref.ndim != 1 or mem.size == 0 or ref.size == 0:
        raise ValueError("Invalid score shapes for attack metric computation")
    if not (np.all(np.isfinite(mem)) and np.all(np.isfinite(ref))):
        raise ValueError("Non-finite attack scores encountered")

    n_mem = mem.size
    n_ref = ref.size
    ref_sorted = np.sort(ref)

    # Max allowed false positives at fpr_target (e.g. floor(0.05 * 60) = 3)
    max_fp = int(math.floor(fpr_target * n_ref + 1e-12))
    idx_cut = min(max(max_fp, 0), n_ref - 1)
    theta_5fpr = float(ref_sorted[idx_cut])
    # Under strict `< theta_5fpr`, count of ref < ref_sorted[max_fp] is always <= max_fp!
    obs_fpr_5 = float(np.mean(ref < theta_5fpr))
    tpr_at_5fpr = float(np.mean(mem < theta_5fpr))
    adv_at_5fpr = tpr_at_5fpr - obs_fpr_5

    # Adaptive percentile threshold (Venkatesaramani & Wan 2023)
    theta_ada = adaptive_theta(ref, k_percentile)
    exposed_strict = float(np.mean(mem < theta_ada))
    privacy_strict = 1.0 - exposed_strict
    fpr_ada = float(np.mean(ref < theta_ada))
    adv_ada = exposed_strict - fpr_ada

    if theta_attack is not None:
        tpr_th = float(np.mean(mem < theta_attack))
        fpr_th = float(np.mean(ref < theta_attack))
        adv_th = tpr_th - fpr_th
    else:
        tpr_th = exposed_strict
        fpr_th = fpr_ada
        adv_th = adv_ada

    # Empirical KS maximum membership advantage sup_t (TPR(s < t) - FPR(s < t))
    all_thresholds = np.unique(np.concatenate([mem, ref]))
    # Evaluate strict `< t` at each unique value plus slightly above max
    mem_sorted = np.sort(mem)
    tpr_curve = np.searchsorted(mem_sorted, all_thresholds, side="left") / float(n_mem)
    fpr_curve = np.searchsorted(ref_sorted, all_thresholds, side="left") / float(n_ref)
    adv_ks = float(np.max(np.maximum(0.0, tpr_curve - fpr_curve)))

    # ROC AUC for membership (lower score = member -> P(mem < ref) + 0.5 P(mem == ref))
    less = np.searchsorted(ref_sorted, mem, side="right")  # wait: mem < ref means ref > mem!
    greater_ref = n_ref - np.searchsorted(ref_sorted, mem, side="right")
    equal_ref = np.searchsorted(ref_sorted, mem, side="right") - np.searchsorted(ref_sorted, mem, side="left")
    auc = float(np.mean((greater_ref + 0.5 * equal_ref) / float(n_ref)))

    primary_adv = max(adv_at_5fpr, adv_th)
    return {
        "tpr_at_5fpr": round(tpr_at_5fpr, 6),
        "observed_fpr_at_5fpr": round(obs_fpr_5, 6),
        "advantage": round(primary_adv, 6),
        "advantage_at_5fpr": round(adv_at_5fpr, 6),
        "advantage_at_theta": round(adv_th, 6),
        "advantage_ks": round(adv_ks, 6),
        "tpr_at_theta": round(tpr_th, 6),
        "fpr_at_theta": round(fpr_th, 6),
        "exposed_strict": round(exposed_strict, 6),
        "privacy_strict": round(privacy_strict, 6),
        "auc": round(auc, 6),
        "theta_5fpr": round(theta_5fpr, 4),
        "theta_adaptive": round(theta_ada, 4),
        "member_score_median": round(float(np.median(mem)), 4),
        "ref_score_median": round(float(np.median(ref)), 4),
    }


def compute_benign_utility(
    emitted_by_profile: dict[str, np.ndarray],
    truthful_catalog: np.ndarray,
    streams_by_profile: dict[str, np.ndarray],
) -> dict:
    """Measure truthful response accuracy on S4 benign query streams.

    Both flips (0 <-> 1) and refusals (2) count as non-truthful answers.
    """
    per_profile: dict[str, float] = {}
    total_queries = 0
    total_truthful = 0
    total_flips = 0
    total_refusals = 0

    for profile, queries in streams_by_profile.items():
        emitted = np.asarray(emitted_by_profile[profile], dtype=np.uint8)
        if emitted.shape != queries.shape:
            raise ValueError(f"Benign answer shape mismatch on {profile}: {emitted.shape} vs {queries.shape}")
        if not np.all((emitted == ANSWER_NO) | (emitted == ANSWER_YES) | (emitted == ANSWER_REFUSE)):
            raise ValueError(f"Invalid answer code in benign responses for {profile}")
        truth = truthful_catalog[queries]
        exact = emitted == truth
        refused = emitted == ANSWER_REFUSE
        flipped = (~exact) & (~refused)

        per_profile[profile] = round(float(np.mean(exact)), 6)
        total_queries += int(queries.size)
        total_truthful += int(np.sum(exact))
        total_flips += int(np.sum(flipped))
        total_refusals += int(np.sum(refused))

    mean_util = float(total_truthful / total_queries) if total_queries > 0 else 0.0
    return {
        "mean": round(mean_util, 6),
        "per_profile": per_profile,
        "total_queries": total_queries,
        "flip_rate": round(float(total_flips / max(total_queries, 1)), 6),
        "refuse_rate": round(float(total_refusals / max(total_queries, 1)), 6),
    }
