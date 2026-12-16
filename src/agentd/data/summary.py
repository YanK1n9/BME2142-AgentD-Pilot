"""Strict aggregate summary firewall for LLM prompts (never exposes individual genotypes)."""
from __future__ import annotations

import numpy as np

from .panel2023 import SubBeaconPanel


def build_panel_summary(panel: SubBeaconPanel, target_utility: float) -> dict:
    """Construct a typed, pure-aggregate summary dictionary safe to pass to an LLM."""
    if panel.split != "tune":
        raise PermissionError("Panel summary for LLM design may only be built from the tune split.")

    carrier_counts = panel.members.sum(axis=0, dtype=np.int32)
    pos_mask = panel.truthful == 1
    pos_counts = carrier_counts[pos_mask]
    ld_deg = panel.ld.degree

    # Undefended LRT score quantiles over members and defense-visible reference ONLY (never atk_ref!)
    weights = np.where(pos_mask, panel.a_terms, panel.b_terms)
    # Chunked dot product to keep memory flat
    mem_scores = np.zeros(panel.n_members, dtype=np.float64)
    ref_scores = np.zeros(panel.def_ref.shape[0], dtype=np.float64)
    for c0 in range(0, panel.aafs.size, 100_000):
        c1 = min(c0 + 100_000, panel.aafs.size)
        w = weights[c0:c1]
        mem_scores += panel.members[:, c0:c1].astype(np.float64) @ w
        ref_scores += panel.def_ref[:, c0:c1].astype(np.float64) @ w

    # Add baseline constant sum_j b_terms[j] * (1 - carrier)? Wait:
    # Full LRT score is sum_j [ carrier_{i,j} * (w_j - 0?) ]:
    # Note: in Venkatesaramani 2023 Eq. 7, LRT only sums over individual i's carried variants (d_{i,j} == 1):
    # eta_i = sum_j d_{i,j} * [ x_j * A_j + (1 - x_j) * B_j ], matching SPG_B_ada_correl.py line 59!
    q_grid = [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]

    summary = {
        "schema": "agentd-panel-summary/1",
        "split": "tune",
        "target_utility_threshold": float(target_utility),
        "n_loci": int(panel.aafs.size),
        "n_members": int(panel.n_members),
        "n_defense_reference": int(panel.def_ref.shape[0]),
        "positive_beacon_loci": int(pos_mask.sum()),
        "positive_beacon_share": round(float(pos_mask.mean()), 6),
        "unique_carrier_loci_c1": int((carrier_counts == 1).sum()),
        "doubleton_carrier_loci_c2": int((carrier_counts == 2).sum()),
        "rare_carrier_loci_c3_to_5": int(((carrier_counts >= 3) & (carrier_counts <= 5)).sum()),
        "aaf_quantiles": [round(float(x), 6) for x in np.quantile(panel.aafs, q_grid)],
        "aaf_le_001_share": round(float((panel.aafs <= 0.01).mean()), 6),
        "aaf_le_005_share": round(float((panel.aafs <= 0.05).mean()), 6),
        "ld_loci_with_neighbors": int((ld_deg > 0).sum()),
        "ld_positive_loci_with_neighbors": int(((ld_deg > 0) & pos_mask).sum()),
        "ld_degree_nonzero_quantiles": (
            [round(float(x), 2) for x in np.quantile(ld_deg[ld_deg > 0], q_grid)]
            if np.any(ld_deg > 0)
            else []
        ),
        "undefended_full_lrt_member_quantiles": [round(float(x), 2) for x in np.quantile(mem_scores, q_grid)],
        "undefended_full_lrt_def_ref_quantiles": [round(float(x), 2) for x in np.quantile(ref_scores, q_grid)],
    }
    return summary
