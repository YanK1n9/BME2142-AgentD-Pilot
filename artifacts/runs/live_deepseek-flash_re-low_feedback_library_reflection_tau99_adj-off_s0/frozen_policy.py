import math
import numpy as np

class Policy:
    PARAMS = {
        "flip_budget_share": ("float", 0.001, 0.02, 0.0088),
        "c1_weight": ("float", 0.5, 4.0, 2.2),
        "c2_weight": ("float", 0.1, 2.5, 1.3),
        "ref_penalty_lambda": ("float", 0.5, 3.0, 1.8),
        "member_weight_power": ("float", 0.5, 3.0, 2.0),
        "low_ref_quantile": ("float", 0.1, 0.5, 0.20),
        "ld_coflip_vote": ("float", 0.6, 1.05, 0.90),
        "ld_budget_share": ("float", 0.0, 0.3, 0.10),
        "online_pos_leak_cap": ("float", 15.0, 600.0, 100.0),
        "online_aaf_cap": ("float", 0.002, 0.08, 0.03),
        "online_override_prob": ("float", 0.0, 1.0, 0.98),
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

        # Baseline LRT scores for members and defense references.
        w0 = np.where(truthful == 1, a_terms, b_terms)
        eta_m = np.zeros(n_mem, dtype=np.float64)
        eta_r = np.zeros(def_ref.shape[0], dtype=np.float64)
        for c0 in range(0, m_loci, 100000):
            c1 = min(c0 + 100000, m_loci)
            eta_m += members[:, c0:c1].astype(np.float64) @ w0[c0:c1]
            eta_r += def_ref[:, c0:c1].astype(np.float64) @ w0[c0:c1]

        # Identify the low-scoring reference tail that sets the attack threshold.
        low_ref_thr = float(np.percentile(eta_r, params["low_ref_quantile"] * 100.0))
        low_ref_mask = eta_r <= low_ref_thr
        if int(np.sum(low_ref_mask)) == 0:
            low_ref_mask = np.ones(eta_r.size, dtype=bool)
        u = low_ref_mask.astype(np.float64)
        u /= float(u.sum())
        ref_low_rate = def_ref.T @ u  # per-locus carrier rate among low refs

        # Weight members by how far below the low-reference median they are.
        theta_target = float(np.median(eta_r[low_ref_mask]))
        deficit = np.maximum(0.0, theta_target - eta_m)
        w_m = deficit ** float(params["member_weight_power"])
        if w_m.sum() <= 0.0:
            w_m = np.ones(n_mem, dtype=np.float64)
        w_m /= float(w_m.sum())
        member_weighted_rate = members.T @ w_m  # per-locus weighted member carrier mass

        counts = members.sum(axis=0, dtype=np.int32)
        tier_mult = np.ones(m_loci, dtype=np.float64)
        tier_mult[counts == 1] = params["c1_weight"]
        tier_mult[counts == 2] = params["c2_weight"]

        swing = b_terms - a_terms
        priority = tier_mult * swing * (member_weighted_rate - params["ref_penalty_lambda"] * ref_low_rate)
        cand = np.flatnonzero((truthful == 1) & (priority > 0.0))

        target_flips = min(int(math.floor(params["flip_budget_share"] * m_loci)), cand.size)
        base = truthful.copy()
        if target_flips > 0:
            coflip_th = float(params["ld_coflip_vote"])
            if coflip_th > 1.0 or params["ld_budget_share"] <= 0.0:
                top_idx = cand[np.argpartition(-priority[cand], target_flips - 1)[:target_flips]]
                base[top_idx] = 0
            else:
                ld_budget = int(target_flips * params["ld_budget_share"])
                prim_budget = max(1, target_flips - ld_budget)
                top_idx = cand[np.argpartition(-priority[cand], prim_budget - 1)[:prim_budget]]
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

        # Compact CSR for rare/low-frequency loci used by the online guard.
        rare_mask = (truthful == 1) & (f <= 0.05)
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
                    if float(np.max(state["pos_leak"][carriers])) > float(state["params"]["online_pos_leak_cap"]):
                        if float(state["online_coins"][locus]) < float(state["params"]["online_override_prob"]):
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