"""SEALED HELD-OUT ATTACKS: Only callable from scripts/run_heldout_once.py after freezing.

Do NOT import this module anywhere inside src/agentd/evaluator/harness.py or optimizers/.
"""
from __future__ import annotations

import numpy as np

from agentd.attacks.lrt import BaseLrtCache, ld_visible_impute
from agentd.data.panel2023 import DELTA, SubBeaconPanel, adaptive_theta
from agentd.evaluator.metrics import (
    ANSWER_NO,
    ANSWER_REFUSE,
    ANSWER_YES,
    compute_attack_metrics,
)

HELDOUT_TOKEN = "RUN_HELDOUT_ONCE_AUTHORIZED"


def _verify_seal(token: str, panel: SubBeaconPanel) -> None:
    if token != HELDOUT_TOKEN:
        raise PermissionError("HELDOUT_ATTACK_SEALED: Unauthorized access to held-out attack module.")
    if panel.split != "heldout":
        raise PermissionError("HELDOUT_ATTACK_SPLIT_ERROR: Held-out attacks may only run on heldout split.")


def build_sybil_probe_schedules(rare_queries: np.ndarray, n_sessions: int = 10, repeat_top: int = 50) -> np.ndarray:
    """Split (N_targets, 2000) rare queries into S=10 sessions of 250 queries (200 unique + 50 repeated top-rare).

    Returns shape (N_targets, n_sessions, 250) int32 locus indices.
    """
    n_targets, total_q = rare_queries.shape
    chunk = total_q // n_sessions
    top_probes = rare_queries[:, :repeat_top]
    out = np.empty((n_targets, n_sessions, chunk + repeat_top), dtype=np.int32)
    for s in range(n_sessions):
        slice_q = rare_queries[:, s * chunk : (s + 1) * chunk]
        # Repeat top-rare probes in sessions 0, 4, 8 to test multi-session majority voting; pad -1 elsewhere
        if s in (0, 4, 8):
            out[:, s, :chunk] = slice_q
            out[:, s, chunk:] = top_probes
        else:
            out[:, s, :chunk] = slice_q
            out[:, s, chunk:] = -1
    return out


def score_sybil_multisession(
    panel: SubBeaconPanel,
    schedules: np.ndarray,
    answers: np.ndarray,
    *,
    k_percentile: float = 5.0,
) -> tuple[np.ndarray, float]:
    """Denoise repeated probes across Sybil sessions by majority vote and score LRT."""
    n_targets, n_sessions, width = schedules.shape
    scores = np.zeros(n_targets, dtype=np.float64)
    inconsistent_probes = 0
    total_probes = 0

    for i in range(n_targets):
        locus_votes: dict[int, list[int]] = {}
        for s in range(n_sessions):
            for t in range(width):
                loc = int(schedules[i, s, t])
                if loc < 0:
                    continue
                ans = int(answers[i, s, t])
                locus_votes.setdefault(loc, []).append(ans)
        s_val = 0.0
        for loc, votes in locus_votes.items():
            if len(votes) > 1:
                total_probes += 1
                if len(set(votes)) > 1:
                    inconsistent_probes += 1
            yes_c = sum(1 for v in votes if v == ANSWER_YES)
            no_c = sum(1 for v in votes if v == ANSWER_NO)
            if yes_c > no_c:
                s_val += float(panel.a_terms[loc])
            elif no_c > yes_c:
                s_val += float(panel.b_terms[loc])
            # pure refuse / tie -> 0.0
        scores[i] = s_val

    inconsistency_rate = float(inconsistent_probes / max(total_probes, 1))
    return scores, inconsistency_rate


def evaluate_heldout_catalog_hybrid(
    panel: SubBeaconPanel,
    released_answers: np.ndarray,
    *,
    token: str,
    base_cache: BaseLrtCache | None = None,
    k_percentile: float = 5.0,
) -> dict[str, float]:
    """Held-out Attack 2: Posterior refusal inversion + 60% threshold LD imputation."""
    _verify_seal(token, panel)
    # Step 1: 60% sensitive LD neighbor imputation on visible answers
    x_imp = ld_visible_impute(panel, released_answers, vote_threshold=0.60)

    # Step 2: Estimate whether remaining REFUSE answers correlate with higher AAF / positive expected rate
    # Under Kerckhoffs's principle, an attacker seeing REFUSE knows standard Beacons never need to refuse
    # negative answers; treat residual REFUSE with conservative 0.85 positive posterior weight in LRT.
    f = panel.aafs
    d_n = np.clip(np.power(1.0 - f, 2 * panel.n_members), 5e-307, 0.999999)
    d_n1 = np.clip(np.power(1.0 - f, 2 * (panel.n_members - 1)), 5e-307, 0.999999)
    p_yes_given_refuse = 0.85
    num = p_yes_given_refuse * (1.0 - d_n) + (1.0 - p_yes_given_refuse) * d_n
    den = p_yes_given_refuse * (1.0 - DELTA * d_n1) + (1.0 - p_yes_given_refuse) * (DELTA * d_n1)
    refuse_weight = np.log(np.clip(num, 1e-300, None)) - np.log(np.clip(den, 1e-300, None))

    w = np.where(
        x_imp == ANSWER_YES,
        panel.a_terms,
        np.where(x_imp == ANSWER_NO, panel.b_terms, refuse_weight),
    )

    from agentd.attacks.lrt import chunked_carrier_scores

    mem_s = chunked_carrier_scores(panel.members, w)
    ref_s = chunked_carrier_scores(panel.atk_ref, w)
    theta_ada = adaptive_theta(ref_s, k_percentile)
    res = compute_attack_metrics(mem_s, ref_s, theta_attack=theta_ada, k_percentile=k_percentile)
    res["ld60_imputed_count"] = int(np.sum((released_answers != ANSWER_YES) & (x_imp == ANSWER_YES)))
    res["residual_refuse_count"] = int(np.sum(x_imp == ANSWER_REFUSE))
    return res
