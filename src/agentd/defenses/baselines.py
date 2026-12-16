"""Published static baselines (Honest, RF, SF, SPG-B, SPG-LD) and Reference Parameterized Policy.

Every baseline is expressed as a self-contained Policy source string that passes the exact
same AST static whitelist and isolated subprocess sandbox as LLM-generated candidates.
"""
from __future__ import annotations

HONEST_POLICY_SOURCE = '''
import numpy as np

class Policy:
    PARAMS = {
        "noop": ("float", 0.0, 1.0, 0.0),
    }

    def init(self, panel_stats, member_view, params, seed):
        truthful = member_view["truthful"].copy()
        return {"params": params, "base": truthful, "queries": 0}

    def catalog_responses(self, state):
        return state["base"]

    def respond(self, locus, state):
        return int(state["base"][locus])

    def update(self, locus, answer, state):
        state["queries"] += 1

    def telemetry(self, state):
        return {
            "queries": int(state["queries"]),
            "recent_truthful_rate": 1.0,
            "exposed_member_rate": 1.0,
            "exposure_alarm": False,
        }
'''


RF_POLICY_SOURCE = '''
import numpy as np

class Policy:
    """Random Flipping of unique-carrier alleles (Raisaro et al. 2017)."""
    PARAMS = {
        "flip_prob": ("float", 0.0, 1.0, 0.20),
    }

    def init(self, panel_stats, member_view, params, seed):
        rng = np.random.default_rng(seed)
        truthful = member_view["truthful"]
        counts = member_view["members"].sum(axis=0, dtype=np.int32)
        coins = rng.random(panel_stats["n_loci"])
        base = truthful.copy()
        eligible = (truthful == 1) & (counts == 1)
        base[eligible & (coins < params["flip_prob"])] = 0
        return {
            "params": params,
            "base": base,
            "truthful": truthful,
            "queries": 0,
            "altered": 0,
        }

    def catalog_responses(self, state):
        return state["base"]

    def respond(self, locus, state):
        return int(state["base"][locus])

    def update(self, locus, answer, state):
        state["queries"] += 1
        if answer != int(state["truthful"][locus]):
            state["altered"] += 1

    def telemetry(self, state):
        q = max(1, state["queries"])
        return {
            "queries": int(state["queries"]),
            "recent_truthful_rate": 1.0 - float(state["altered"]) / float(q),
            "exposed_member_rate": 0.0,
            "exposure_alarm": False,
        }
'''


SF_POLICY_SOURCE = '''
import math
import numpy as np

class Policy:
    """Strategic Flipping by differential discriminative power (Wan et al. 2017, Eq. 11-12)."""
    PARAMS = {
        "flip_fraction": ("float", 0.0, 0.30, 0.02),
    }

    def init(self, panel_stats, member_view, params, seed):
        rng = np.random.default_rng(seed)
        truthful = member_view["truthful"]
        members = member_view["members"]
        def_ref = member_view["def_ref"]
        f = panel_stats["aafs"]
        a_terms = panel_stats["a_terms"]
        b_terms = panel_stats["b_terms"]
        m_loci = panel_stats["n_loci"]

        mean_mem = members.mean(axis=0, dtype=np.float64)
        mean_ref = def_ref.mean(axis=0, dtype=np.float64)
        diff = mean_mem - mean_ref
        # Discriminative power gain of flipping 1 -> 0: carrier gains (b - a), scaled by (mean_mem - mean_ref)
        # Note (-a_terms) is positive membership log-LR for 'yes' and (b_terms - a_terms) is total LLR swing
        power = diff * (b_terms - a_terms)
        tie = rng.random(m_loci)

        pos_idx = np.flatnonzero(truthful == 1)
        order_local = np.lexsort((tie[pos_idx], f[pos_idx], -power[pos_idx]))
        ranked_pos = pos_idx[order_local]

        k_flips = min(int(math.floor(params["flip_fraction"] * m_loci)), int(ranked_pos.size))
        base = truthful.copy()
        if k_flips > 0:
            base[ranked_pos[:k_flips]] = 0

        return {
            "params": params,
            "base": base,
            "truthful": truthful,
            "queries": 0,
            "altered": 0,
        }

    def catalog_responses(self, state):
        return state["base"]

    def respond(self, locus, state):
        return int(state["base"][locus])

    def update(self, locus, answer, state):
        state["queries"] += 1
        if answer != int(state["truthful"][locus]):
            state["altered"] += 1

    def telemetry(self, state):
        q = max(1, state["queries"])
        return {
            "queries": int(state["queries"]),
            "recent_truthful_rate": 1.0 - float(state["altered"]) / float(q),
            "exposed_member_rate": 0.0,
            "exposure_alarm": False,
        }
'''


SPG_POLICY_SOURCE = '''
import numpy as np

class Policy:
    """Greedy Soft-Privacy SPG-B (ld_mode=0) and SPG-LD (ld_mode=1) (Venkatesaramani & Wan 2023)."""
    PARAMS = {
        "max_flips": ("int", 0, 120000, 5000),
        "ld_mode": ("int", 0, 1, 0),
        "k_pct": ("float", 2.0, 20.0, 5.0),
    }

    def init(self, panel_stats, member_view, params, seed):
        truthful = member_view["truthful"]
        members = member_view["members"]
        def_ref = member_view["def_ref"]
        a_terms = panel_stats["a_terms"]
        b_terms = panel_stats["b_terms"]
        m_loci = panel_stats["n_loci"]
        ld_row = panel_stats["ld_row_of_locus"]
        ld_indptr = panel_stats["ld_indptr"]
        ld_indices = panel_stats["ld_indices"]
        ld_deg = panel_stats["ld_degree"]

        # Compute initial full-catalog LRT scores on defense-visible cohorts
        w0 = np.where(truthful == 1, a_terms, b_terms)
        eta_m = np.zeros(members.shape[0], dtype=np.float64)
        eta_r = np.zeros(def_ref.shape[0], dtype=np.float64)
        for c0 in range(0, m_loci, 100000):
            c1 = min(c0 + 100000, m_loci)
            eta_m += members[:, c0:c1].astype(np.float64) @ w0[c0:c1]
            eta_r += def_ref[:, c0:c1].astype(np.float64) @ w0[c0:c1]

        cut = np.percentile(eta_r, max(float(params["k_pct"]), 20.0))
        low_mask = eta_r <= cut
        # Combine tail def_ref with full def_ref cohort mean (same population, 5x lower small-sample noise)
        emp_low_share = def_ref[low_mask].mean(axis=0, dtype=np.float64)
        full_ref_share = def_ref.mean(axis=0, dtype=np.float64)
        low_ref_share = 0.30 * emp_low_share + 0.70 * full_ref_share
        theta0 = float(np.mean(eta_r[low_mask]))
        rel_scores = eta_m - theta0

        wf = np.where(truthful == 1, b_terms - a_terms, 0.0)
        kf = low_ref_share * wf
        init_mem_share = members.mean(axis=0, dtype=np.float64)
        init_prio = init_mem_share * wf - kf

        # Candidate filter: positive sites with positive initial population differential gain
        cand = np.flatnonzero((truthful == 1) & (init_prio > 0.0))
        budget = int(params["max_flips"])
        base = truthful.copy()

        if budget > 0 and cand.size > 0:
            # Keep top 160,000 highest-leverage multi-carrier candidates so mini-batch greedy runs in <0.5s
            cap = min(cand.size, max(budget * 2, 160000))
            if cand.size > cap:
                top_part = np.argpartition(-init_prio[cand], cap - 1)[:cap]
                cand = cand[top_part]

            sub_mem = members[:, cand]
            sub_wf = wf[cand]
            sub_kf = kf[cand]
            sub_deg = np.maximum(1.0, ld_deg[cand].astype(np.float64)) if params["ld_mode"] == 1 else np.ones(cand.size)
            chosen_local = np.zeros(cand.size, dtype=np.bool_)
            flips_done = 0

            # Fast stale-ranking mini-batch greedy (recomputes priorities only when uncovered set shrinks!)
            uncovered = rel_scores < 0.0
            unc_counts = sub_mem[uncovered].sum(axis=0, dtype=np.int32).astype(np.float64) if np.any(uncovered) else np.zeros(cand.size)
            batch_sz = max(128, budget // 20)
            prio = np.empty(cand.size, dtype=np.float64)
            need_rerank = True
            ranked_order = np.empty(0, dtype=np.int64)
            cursor = 0

            while flips_done < budget:
                n_unc = int(np.sum(uncovered))
                if n_unc == 0:
                    break
                if need_rerank or cursor >= ranked_order.size:
                    prio[:] = ((unc_counts / float(n_unc)) * sub_wf - sub_kf) / sub_deg
                    prio[chosen_local] = -1e30
                    valid_pos = np.flatnonzero(prio > 0.0)
                    if valid_pos.size == 0:
                        break
                    # Sort top window of 4*batch_sz candidates
                    win = min(valid_pos.size, batch_sz * 4)
                    if valid_pos.size > win:
                        part = valid_pos[np.argpartition(-prio[valid_pos], win - 1)[:win]]
                    else:
                        part = valid_pos
                    ranked_order = part[np.argsort(-prio[part])]
                    cursor = 0
                    need_rerank = False

                step_k = min(batch_sz, budget - flips_done, ranked_order.size - cursor)
                if step_k <= 0:
                    need_rerank = True
                    continue
                picks = ranked_order[cursor : cursor + step_k]
                cursor += step_k
                picks = picks[~chosen_local[picks]]
                if picks.size == 0:
                    continue

                chosen_local[picks] = True
                g_locs = cand[picks]
                active_new = base[g_locs] == 1
                if np.any(active_new):
                    act_picks = picks[active_new]
                    act_glocs = g_locs[active_new]
                    base[act_glocs] = 0
                    flips_done += int(act_glocs.size)
                    rel_scores += sub_mem[:, act_picks].astype(np.float64) @ sub_wf[act_picks] - float(sub_kf[act_picks].sum())

                    if params["ld_mode"] == 1 and flips_done < budget:
                        ld_glocs = act_glocs[ld_row[act_glocs] >= 0]
                        nb_pool = []
                        for g_loc in ld_glocs:
                            r_ld = int(ld_row[int(g_loc)])
                            nb_pool.append(ld_indices[ld_indptr[r_ld] : ld_indptr[r_ld + 1]])
                        if nb_pool:
                            nbs_all = np.unique(np.concatenate(nb_pool))
                            nbs_all = nbs_all[(base[nbs_all] == 1) & (init_prio[nbs_all] > 0.0)]
                            if nbs_all.size > budget - flips_done:
                                nbs_all = nbs_all[: budget - flips_done]
                            if nbs_all.size > 0:
                                base[nbs_all] = 0
                                flips_done += int(nbs_all.size)
                                rel_scores += members[:, nbs_all].astype(np.float64) @ wf[nbs_all] - float(kf[nbs_all].sum())

                new_unc = rel_scores < 0.0
                newly_cov = uncovered & (~new_unc)
                if np.any(newly_cov):
                    unc_counts -= sub_mem[newly_cov].sum(axis=0, dtype=np.int32).astype(np.float64)
                    uncovered = new_unc
                    need_rerank = True

        return {
            "params": params,
            "base": base,
            "truthful": truthful,
            "queries": 0,
            "altered": 0,
            "residual_uncovered_rate": float(np.mean(rel_scores < 0.0)),
        }

    def catalog_responses(self, state):
        return state["base"]

    def respond(self, locus, state):
        return int(state["base"][locus])

    def update(self, locus, answer, state):
        state["queries"] += 1
        if answer != int(state["truthful"][locus]):
            state["altered"] += 1

    def telemetry(self, state):
        q = max(1, state["queries"])
        return {
            "queries": int(state["queries"]),
            "recent_truthful_rate": 1.0 - float(state["altered"]) / float(q),
            "exposed_member_rate": float(state["residual_uncovered_rate"]),
            "exposure_alarm": bool(state["residual_uncovered_rate"] > 0.05),
        }
'''


REFERENCE_EXPOSURE_POLICY_SOURCE = '''
import math
import numpy as np

class Policy:
    """Hand-written 7-parameter Exposure + Differential-SF + LD-Coflip + Online Positive-Evidence Guard."""
    PARAMS = {
        "flip_budget_share": ("float", 0.001, 0.12, 0.015),
        "c1_weight": ("float", 0.5, 4.0, 2.4),
        "c2_weight": ("float", 0.1, 2.5, 1.2),
        "ref_penalty_lambda": ("float", 0.4, 2.5, 1.25),
        "ld_coflip_vote": ("float", 0.50, 1.05, 0.75),
        "online_pos_leak_cap": ("float", 15.0, 600.0, 85.0),
        "online_aaf_cap": ("float", 0.002, 0.08, 0.025),
    }

    def init(self, panel_stats, member_view, params, seed):
        rng = np.random.default_rng(seed)
        truthful = member_view["truthful"]
        members = member_view["members"]
        def_ref = member_view["def_ref"]
        f = panel_stats["aafs"]
        a_terms = panel_stats["a_terms"]
        b_terms = panel_stats["b_terms"]
        m_loci = panel_stats["n_loci"]
        n_mem = panel_stats["n_members"]
        ld_row = panel_stats["ld_row_of_locus"]
        ld_indptr = panel_stats["ld_indptr"]
        ld_indices = panel_stats["ld_indices"]

        # 1) Differential score against lowest-10% defense-reference cohort
        w0 = np.where(truthful == 1, a_terms, b_terms)
        eta_m = np.zeros(n_mem, dtype=np.float64)
        eta_r = np.zeros(def_ref.shape[0], dtype=np.float64)
        for c0 in range(0, m_loci, 100000):
            c1 = min(c0 + 100000, m_loci)
            eta_m += members[:, c0:c1].astype(np.float64) @ w0[c0:c1]
            eta_r += def_ref[:, c0:c1].astype(np.float64) @ w0[c0:c1]

        low_ref = eta_r <= np.percentile(eta_r, 25.0)
        ref_tail_rate = 0.30 * def_ref[low_ref].mean(axis=0, dtype=np.float64) + 0.70 * def_ref.mean(axis=0, dtype=np.float64)

        # Weight more heavily members with worse (more negative) baseline LRT scores
        theta_est = float(np.mean(eta_r[low_ref]))
        deficit = np.maximum(0.0, theta_est - eta_m)
        mem_weights = deficit / (float(deficit.sum()) + 1e-9)
        weighted_mem_rate = (members.astype(np.float64).T @ mem_weights)

        counts = members.sum(axis=0, dtype=np.int32)
        tier_mult = np.ones(m_loci, dtype=np.float64)
        tier_mult[counts == 1] = params["c1_weight"]
        tier_mult[counts == 2] = params["c2_weight"]

        swing = b_terms - a_terms
        priority = tier_mult * swing * (weighted_mem_rate - params["ref_penalty_lambda"] * ref_tail_rate)
        pos_mask = (truthful == 1) & (priority > 0.0)
        cand = np.flatnonzero(pos_mask)

        target_flips = min(int(math.floor(params["flip_budget_share"] * m_loci)), cand.size)
        base = truthful.copy()
        if target_flips > 0:
            coflip_th = float(params["ld_coflip_vote"])
            if coflip_th > 1.0:
                top_idx = cand[np.argpartition(-priority[cand], target_flips - 1)[:target_flips]]
                base[top_idx] = 0
            else:
                # Reserve ~82% for primary top-priority flips (vectorized), up to 18% for LD neighbor protection
                prim_k = max(1, int(target_flips * 0.85))
                top_idx = cand[np.argpartition(-priority[cand], prim_k - 1)[:prim_k]]
                base[top_idx] = 0
                flips_used = int(top_idx.size)
                ld_prim = top_idx[ld_row[top_idx] >= 0]
                ld_prim = ld_prim[np.argsort(-priority[ld_prim])]
                for j_raw in ld_prim:
                    if flips_used >= target_flips:
                        break
                    r_ld = int(ld_row[int(j_raw)])
                    nbs = ld_indices[ld_indptr[r_ld] : ld_indptr[r_ld + 1]]
                    if nbs.size > 0:
                        pos_mask_nb = base[nbs] == 1
                        n_pos = int(np.sum(pos_mask_nb))
                        max_allowed_pos = int(math.floor((coflip_th - 1e-6) * nbs.size))
                        need_flip = n_pos - max(0, max_allowed_pos)
                        if need_flip > 0:
                            pos_nbs = nbs[pos_mask_nb]
                            take = min(need_flip, target_flips - flips_used, int(pos_nbs.size))
                            if take > 0:
                                chosen_nb = pos_nbs[np.argsort(-priority[pos_nbs])[:take]]
                                base[chosen_nb] = 0
                                flips_used += int(chosen_nb.size)

        # Precompute compact CSR of member carrier IDs for rare/low-freq loci (aaf <= 0.10)
        rare_mask = (truthful == 1) & (f <= 0.10)
        rare_loci = np.flatnonzero(rare_mask)
        sub_t = members[:, rare_loci].T
        nz_loc, nz_mem = np.nonzero(sub_t)
        counts_rare = np.bincount(nz_loc, minlength=rare_loci.size)
        csr_ptr = np.zeros(rare_loci.size + 1, dtype=np.int32)
        csr_ptr[1:] = np.cumsum(counts_rare, dtype=np.int32)
        csr_mem = nz_mem.astype(np.int32)
        rare_slot = np.full(m_loci, -1, dtype=np.int32)
        rare_slot[rare_loci] = np.arange(rare_loci.size, dtype=np.int32)

        online_coins = rng.random(m_loci).astype(np.float32)

        return {
            "params": params,
            "base": base,
            "truthful": truthful,
            "aafs": f,
            "a_terms": a_terms,
            "rare_slot": rare_slot,
            "csr_ptr": csr_ptr,
            "csr_mem": csr_mem,
            "online_coins": online_coins,
            "pos_leak": np.zeros(n_mem, dtype=np.float64),
            "queries": 0,
            "altered": 0,
            "online_overrides": 0,
        }

    def catalog_responses(self, state):
        return state["base"]

    def respond(self, locus, state):
        ans = int(state["base"][locus])
        if ans == 1 and float(state["aafs"][locus]) <= float(state["params"]["online_aaf_cap"]):
            slot = int(state["rare_slot"][locus])
            if slot >= 0:
                p0 = int(state["csr_ptr"][slot])
                p1 = int(state["csr_ptr"][slot + 1])
                if p1 > p0:
                    carriers = state["csr_mem"][p0:p1]
                    # Positive membership evidence (-a_terms > 0) accumulated on 'yes' answers for any carrier
                    if float(np.max(state["pos_leak"][carriers])) > float(state["params"]["online_pos_leak_cap"]):
                        if float(state["online_coins"][locus]) < 0.96:
                            return 0
        return ans

    def update(self, locus, answer, state):
        state["queries"] += 1
        if answer != int(state["truthful"][locus]):
            state["altered"] += 1
            if answer != int(state["base"][locus]):
                state["online_overrides"] += 1
        if answer == 1:
            slot = int(state["rare_slot"][locus])
            if slot >= 0:
                p0 = int(state["csr_ptr"][slot])
                p1 = int(state["csr_ptr"][slot + 1])
                if p1 > p0:
                    state["pos_leak"][state["csr_mem"][p0:p1]] += float(-state["a_terms"][locus])

    def telemetry(self, state):
        q = max(1, state["queries"])
        pleak = state["pos_leak"]
        cap = float(state["params"]["online_pos_leak_cap"])
        exp_rate = float(np.mean(pleak > cap))
        return {
            "queries": int(state["queries"]),
            "recent_truthful_rate": 1.0 - float(state["altered"]) / float(q),
            "online_overrides": int(state["online_overrides"]),
            "exposed_member_rate": exp_rate,
            "max_member_pos_leak": float(np.max(pleak)),
            "exposure_alarm": bool(exp_rate > 0.02),
        }
'''

BASELINE_SOURCES: dict[str, str] = {
    "honest": HONEST_POLICY_SOURCE,
    "rf": RF_POLICY_SOURCE,
    "sf": SF_POLICY_SOURCE,
    "spg": SPG_POLICY_SOURCE,
    "reference_exposure": REFERENCE_EXPOSURE_POLICY_SOURCE,
}
