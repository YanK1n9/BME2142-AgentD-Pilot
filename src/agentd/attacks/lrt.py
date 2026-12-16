"""Tuning-time and Round-1 adversarial LRT attacks on Beacon2023 Sub-Beacons."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from agentd.data.panel2023 import SubBeaconPanel, adaptive_theta
from agentd.evaluator.metrics import (
    ANSWER_NO,
    ANSWER_REFUSE,
    ANSWER_YES,
    compute_attack_metrics,
)


def locus_weights_for_answers(
    answers: np.ndarray,
    a_terms: np.ndarray,
    b_terms: np.ndarray,
) -> np.ndarray:
    """Map released tri-state answers (1=yes, 0=no, 2=refuse) to per-locus LRT weights."""
    ans = np.asarray(answers, dtype=np.uint8)
    w = np.zeros(ans.size, dtype=np.float64)
    yes_mask = ans == ANSWER_YES
    no_mask = ans == ANSWER_NO
    w[yes_mask] = a_terms[yes_mask]
    w[no_mask] = b_terms[no_mask]
    return w


def chunked_carrier_scores(carriers: np.ndarray, weights: np.ndarray, chunk_size: int = 100_000) -> np.ndarray:
    """Compute eta_i = sum_j carriers[i, j] * weights[j] with bounded peak RAM."""
    scores = np.zeros(carriers.shape[0], dtype=np.float64)
    n_loci = weights.size
    for c0 in range(0, n_loci, chunk_size):
        c1 = min(c0 + chunk_size, n_loci)
        scores += carriers[:, c0:c1].astype(np.float64) @ weights[c0:c1]
    return scores


@dataclass
class BaseLrtCache:
    """Cached truthful full-catalog LRT scores so delta evaluations take milliseconds."""

    truthful_weights: np.ndarray
    member_base_scores: np.ndarray
    atk_ref_base_scores: np.ndarray

    @classmethod
    def build(cls, panel: SubBeaconPanel) -> "BaseLrtCache":
        w0 = locus_weights_for_answers(panel.truthful, panel.a_terms, panel.b_terms)
        return cls(
            truthful_weights=w0,
            member_base_scores=chunked_carrier_scores(panel.members, w0),
            atk_ref_base_scores=chunked_carrier_scores(panel.atk_ref, w0),
        )

    def score_catalog_answers(
        self, panel: SubBeaconPanel, released_answers: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        w1 = locus_weights_for_answers(released_answers, panel.a_terms, panel.b_terms)
        changed = np.flatnonzero(released_answers != panel.truthful)
        if changed.size == 0:
            return self.member_base_scores.copy(), self.atk_ref_base_scores.copy()
        if changed.size > 300_000:
            return (
                chunked_carrier_scores(panel.members, w1),
                chunked_carrier_scores(panel.atk_ref, w1),
            )
        dw = (w1 - self.truthful_weights)[changed]
        mem_s = self.member_base_scores.copy()
        ref_s = self.atk_ref_base_scores.copy()
        for c0 in range(0, changed.size, 50_000):
            cols = changed[c0 : c0 + 50_000]
            w_sub = dw[c0 : c0 + 50_000]
            mem_s += panel.members[:, cols].astype(np.float64) @ w_sub
            ref_s += panel.atk_ref[:, cols].astype(np.float64) @ w_sub
        return mem_s, ref_s


def evaluate_catalog_attacks(
    panel: SubBeaconPanel,
    released_answers: np.ndarray,
    *,
    base_cache: BaseLrtCache | None = None,
    fixed_theta: float = -100.0,
    k_percentile: float = 5.0,
    include_correl_round1: bool = False,
) -> dict[str, dict[str, float]]:
    """Run full-catalog Fixed LRT, Adaptive LRT, and optional Round-1 visible-LD correl attack."""
    cache = base_cache or BaseLrtCache.build(panel)
    mem_s, ref_s = cache.score_catalog_answers(panel, released_answers)

    results: dict[str, dict[str, float]] = {}
    results["lrt_fixed_full"] = compute_attack_metrics(
        mem_s, ref_s, theta_attack=fixed_theta, k_percentile=k_percentile
    )
    theta_ada = adaptive_theta(ref_s, k_percentile)
    results["lrt_adaptive_full"] = compute_attack_metrics(
        mem_s, ref_s, theta_attack=theta_ada, k_percentile=k_percentile
    )

    if include_correl_round1:
        x_imputed = ld_visible_impute(panel, released_answers, vote_threshold=0.75)
        mem_ld, ref_ld = cache.score_catalog_answers(panel, x_imputed)
        theta_ld = adaptive_theta(ref_ld, k_percentile)
        m_ld = compute_attack_metrics(mem_ld, ref_ld, theta_attack=theta_ld, k_percentile=k_percentile)
        m_ld["ld_imputed_to_yes_count"] = int(np.sum((released_answers != ANSWER_YES) & (x_imputed == ANSWER_YES)))
        results["correl_ld_visible"] = m_ld

    return results


def ld_visible_impute(
    panel: SubBeaconPanel,
    released_answers: np.ndarray,
    *,
    vote_threshold: float = 0.75,
) -> np.ndarray:
    """Public-answer-only LD correlation reconstruction (text_visible threat model).

    For any locus answered 0 ('no') or 2 ('refuse') that has LD neighbors in LD_0.2,
    if at least ``vote_threshold`` of its non-refused neighbors have answer 1 ('yes'),
    the attacker imputes its answer back to 1 ('yes').
    """
    x_copy = np.asarray(released_answers, dtype=np.uint8).copy()
    ld = panel.ld
    candidates = np.flatnonzero((x_copy != ANSWER_YES) & (ld.row_of_locus >= 0))
    indptr = ld.indptr
    indices = ld.indices
    row_of = ld.row_of_locus

    # Vectorized / tight loop over candidate LD loci (~50k-150k max)
    for j in candidates:
        r = int(row_of[j])
        nbs = indices[indptr[r] : indptr[r + 1]]
        nb_ans = x_copy[nbs]
        vis = nb_ans != ANSWER_REFUSE
        if np.any(vis):
            if float(np.mean(nb_ans[vis] == ANSWER_YES)) >= vote_threshold:
                x_copy[j] = ANSWER_YES
    return x_copy


def score_sequential_trajectories(
    queries: np.ndarray,
    answers: np.ndarray,
    a_terms: np.ndarray,
    b_terms: np.ndarray,
) -> np.ndarray:
    """Score (n_targets, Q) sequential rare-first query answers for each target."""
    q = np.asarray(queries, dtype=np.int32)
    ans = np.asarray(answers, dtype=np.uint8)
    if q.shape != ans.shape:
        raise ValueError(f"Trajectory query/answer shape mismatch: {q.shape} vs {ans.shape}")
    valid = q >= 0
    safe_q = np.where(valid, q, 0)
    a_val = a_terms[safe_q]
    b_val = b_terms[safe_q]
    step_w = np.where(
        ~valid | (ans == ANSWER_REFUSE),
        0.0,
        np.where(ans == ANSWER_YES, a_val, b_val),
    )
    return step_w.sum(axis=1, dtype=np.float64)


def evaluate_sequential_lrt(
    panel: SubBeaconPanel,
    member_answers: np.ndarray,
    atk_ref_answers: np.ndarray,
    *,
    k_percentile: float = 5.0,
) -> dict[str, float]:
    """Evaluate rare-first sequential LRT from online Policy trajectory responses."""
    mem_s = score_sequential_trajectories(
        panel.member_rare_queries, member_answers, panel.a_terms, panel.b_terms
    )
    ref_s = score_sequential_trajectories(
        panel.atk_ref_rare_queries, atk_ref_answers, panel.a_terms, panel.b_terms
    )
    theta_ada = adaptive_theta(ref_s, k_percentile)
    return compute_attack_metrics(mem_s, ref_s, theta_attack=theta_ada, k_percentile=k_percentile)
